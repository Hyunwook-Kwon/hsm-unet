from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn

import torch
from torch import Tensor, nn
from torch.nn import functional

from hsm_unet_2d.models.hsm_unet_bhi_2d import HSMUNetBHI2D
from hsm_unet_2d.metrics import segmentation_metrics
from hsm_unet_2d.training.postprocess import postprocess_mask

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from torch.optim.optimizer import StateDict
    from hsm_unet_2d.data.native import NativeCase
    from hsm_unet_2d.metrics import SegmentationMetrics

FOUR_D = 4
WEIGHT_DECAY = 1e-5
COSINE_T0 = 10
AUX_WEIGHT = 0.4


class RunnerContractError(RuntimeError):
    pass


def _fail(reason: str) -> NoReturn:
    raise RunnerContractError(reason)


def segmentation_training_loss(
    dataset: str,
    logits: Tensor,
    target: Tensor,
    cross_entropy: nn.CrossEntropyLoss,
) -> Tensor:
    loss = cross_entropy(logits, target)
    probabilities = logits.softmax(dim=1)
    foreground = probabilities[:, 1:]
    one_hot = torch.nn.functional.one_hot(target, num_classes=logits.shape[1])
    permutation = (0, one_hot.ndim - 1, *range(1, one_hot.ndim - 1))
    target_one_hot = one_hot.permute(permutation)[:, 1:].to(dtype=probabilities.dtype)
    reduce_dims = (0, *range(2, foreground.ndim))
    intersection = (foreground * target_one_hot).sum(dim=reduce_dims)
    denominator = foreground.sum(dim=reduce_dims) + target_one_hot.sum(dim=reduce_dims)
    dice = ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    return 0.5 * loss + 0.5 * (1.0 - dice)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    dataset: str
    in_channels: int
    num_classes: int
    base_dim: int = 16
    epochs: int = 1
    learning_rate: float = 1e-3
    batch_size: int = 1
    validation_interval: int = 1
    device: str = "cpu"


@dataclass(frozen=True, slots=True)
class TrainingState:
    optimizer: StateDict
    scheduler: StateDict | None


@dataclass(frozen=True, slots=True)
class TrainResult:
    dataset: str
    epochs: int
    steps: int
    initial_loss: float
    final_loss: float


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    case_id: str
    metrics: SegmentationMetrics


class UnifiedRunner:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.model = HSMUNetBHI2D(
            config.in_channels, config.num_classes, config.base_dim
        ).to(config.device)
        self._optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=WEIGHT_DECAY
        )
        self._scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self._optimizer, T_0=COSINE_T0
        )
        self._cross_entropy = nn.CrossEntropyLoss()

    def train(
        self,
        cases: Iterable[NativeCase],
        *,
        on_epoch: Callable[[int, float], bool | None] | None = None,
        start_epoch: int = 1,
    ) -> TrainResult:
        first_loss: float | None = None
        final_loss = 0.0
        total_steps = 0
        completed_epochs = start_epoch - 1
        for epoch in range(start_epoch, self.config.epochs + 1):
            _ = self.model.train()
            epoch_loss = 0.0
            epoch_steps = 0
            seen_cases = 0
            for case in cases:
                seen_cases += 1
                for model_input, model_target in self._batches(case, include_target=True):
                    self._optimizer.zero_grad()
                    model_input = model_input.to(self.config.device, non_blocking=True)
                    model_target = model_target.to(self.config.device, non_blocking=True)
                    with self._autocast():
                        loss = self._forward_loss(model_input, model_target)
                    _ = loss.backward()
                    loss_value = float(loss.detach().cpu())
                    _ = self._optimizer.step()
                    first_loss = loss_value if first_loss is None else first_loss
                    final_loss = loss_value
                    epoch_loss += loss_value
                    epoch_steps += 1
                    total_steps += 1
                del case
            if seen_cases == 0:
                _fail("at least one training case is required")
            if self._scheduler is not None:
                self._scheduler.step()
            completed_epochs = epoch
            if on_epoch is not None and on_epoch(epoch, epoch_loss / epoch_steps):
                break
        if first_loss is None:
            _fail("training produced no adapted samples")
        return TrainResult(
            self.config.dataset,
            completed_epochs,
            total_steps,
            first_loss,
            final_loss,
        )

    def training_state(self) -> TrainingState:
        return TrainingState(
            self._optimizer.state_dict(),
            None if self._scheduler is None else self._scheduler.state_dict(),
        )

    def load_training_state(self, state: TrainingState) -> None:
        self._optimizer.load_state_dict(state.optimizer)
        if self._scheduler is not None and state.scheduler is not None:
            self._scheduler.load_state_dict(state.scheduler)

    def _autocast(self):
        if self.config.device.startswith("cuda") and torch.cuda.is_available():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return torch.autocast(device_type="cpu", enabled=False)

    def _forward_loss(self, model_input: Tensor, target: Tensor) -> Tensor:
        logits, *aux_logits = self.model(model_input, return_aux=True)
        loss = self._training_loss(logits, target)
        aux_losses = [
            self._training_loss(
                aux,
                functional.interpolate(
                    target.unsqueeze(1).float(), size=aux.shape[-2:], mode="nearest"
                )
                .squeeze(1)
                .long(),
            )
            for aux in aux_logits
        ]
        return loss + AUX_WEIGHT * (sum(aux_losses) / len(aux_losses))

    def _training_loss(self, logits: Tensor, target: Tensor) -> Tensor:
        return segmentation_training_loss(
            self.config.dataset,
            logits,
            target,
            self._cross_entropy,
        )

    @torch.no_grad()
    def predict_case(
        self, case: NativeCase, *, postprocess: bool, ours_lcc: bool,
    ) -> Tensor:
        _ = self.model.eval()
        restored = torch.empty(case.geometry.shape_zyx, dtype=torch.int64)
        for index in range(case.geometry.shape_zyx[0]):
            image = case.image[:, index] if case.image.ndim == FOUR_D else case.image
            with self._autocast():
                logits = self.model(image.unsqueeze(0).to(self.config.device))
            restored[index] = logits.argmax(dim=1).squeeze(0).cpu()
        return postprocess_mask(
            self.config.dataset, restored, enabled=postprocess, ours_lcc=ours_lcc,
        )

    @torch.no_grad()
    def evaluate(self, cases: Iterable[NativeCase]) -> tuple[EvaluationRecord, ...]:
        _ = self.model.eval()
        records: list[EvaluationRecord] = []
        for case in cases:
            if case.target is None:
                _fail("validation cases must all contain targets")
            restored = self.predict_case(case, postprocess=True, ours_lcc=False)
            records.append(EvaluationRecord(
                case.case_id,
                segmentation_metrics(
                    restored, case.target, num_classes=self.config.num_classes,
                    spacing_mm=case.geometry.spacing_zyx_mm,
                ),
            ))
            del case, restored
        return tuple(records)

    def _batches(
        self, case: NativeCase, *, include_target: bool
    ) -> Iterable[tuple[Tensor, Tensor]]:
        if case.target is None and include_target:
            _fail(f"training case {case.case_id} has no target")
        batch_size = self.config.batch_size
        if batch_size <= 0:
            _fail(f"batch_size must be positive, got {batch_size}")
        image = case.image[0] if case.image.ndim == FOUR_D else case.image
        windows = image.unsqueeze(1) if image.ndim == 3 else image
        targets = case.target
        for start in range(0, windows.shape[0], batch_size):
            if targets is not None:
                yield windows[start:start + batch_size], targets[start:start + batch_size]
            elif not include_target:
                yield windows[start:start + batch_size], torch.empty(0)
