import os
import torch
import numpy as np
try:
    if os.environ.get("HSM_SKIP_MEDPY", "0") == "1":
        raise ImportError("HSM_SKIP_MEDPY=1")
    from medpy.metric.binary import hd95 as _hd95_medpy
    def hd95(_pred, _target):
        return float(_hd95_medpy(_pred, _target))
except Exception:  # pragma: no cover
    def hd95(_pred, _target):
        return 100.0

__all__ = [
    "dice_coefficient",
    "iou_score",
    "precision",
    "recall",
    "hausdorff95",
    "compute_metrics",
]


def _to_numpy(tensor):
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor


def dice_coefficient(pred, target, epsilon=1e-6, threshold=0.5):
    pred = (pred > threshold).float()
    target = target.float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + epsilon) / (union + epsilon)
    return dice.mean().item()


def iou_score(pred, target, epsilon=1e-6, threshold=0.5):
    pred = (pred > threshold).float()
    target = target.float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
    iou = (intersection + epsilon) / (union + epsilon)
    return iou.mean().item()


def precision(pred, target, epsilon=1e-6, threshold=0.5):
    pred = (pred > threshold).float()
    target = target.float()
    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    return (tp + epsilon) / (tp + fp + epsilon)


def recall(pred, target, epsilon=1e-6, threshold=0.5):
    pred = (pred > threshold).float()
    target = target.float()
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return (tp + epsilon) / (tp + fn + epsilon)


def hausdorff95(pred, target, threshold=0.5):
    pred_np = _to_numpy(pred > threshold)
    target_np = _to_numpy(target > threshold)

    if not np.any(pred_np) and not np.any(target_np):
        return 0.0

    if not np.any(pred_np) or not np.any(target_np):
        return 100.0

    if pred_np.ndim == 4:
        batch_hd = []
        for b in range(pred_np.shape[0]):
            try:
                if not np.any(pred_np[b]) and not np.any(target_np[b]):
                    batch_hd.append(0.0)
                else:
                    batch_hd.append(hd95(pred_np[b], target_np[b]))
            except Exception:
                batch_hd.append(100.0)
        return np.nanmean(batch_hd)

    else:
        try:
            return hd95(pred_np, target_np)
        except Exception:
            return 100.0


def compute_metrics(pred, target, threshold=0.5):
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu()

    num_classes = 1
    if pred.ndim == target.ndim + 1:
        num_classes = pred.shape[1]

    is_multilabel = (
        isinstance(pred, torch.Tensor)
        and isinstance(target, torch.Tensor)
        and pred.ndim == target.ndim
        and pred.ndim == 5
        and pred.shape == target.shape
        and target.dtype != torch.long
    )
    if is_multilabel:
        pred_prob = torch.sigmoid(pred)
        dices, ious, precs, recs, hds = [], [], [], [], []
        for c in range(pred.shape[1]):
            pred_c = (pred_prob[:, c] > threshold).float()
            target_c = target[:, c].float()
            dices.append(float(dice_coefficient(pred_c, target_c, threshold=threshold)))
            ious.append(float(iou_score(pred_c, target_c, threshold=threshold)))
            precs.append(float(precision(pred_c, target_c, threshold=threshold)))
            recs.append(float(recall(pred_c, target_c, threshold=threshold)))
            hds.append(float(hausdorff95(pred_c, target_c, threshold=threshold)))
        mean_dice = sum(dices) / len(dices)
        mean_iou = sum(ious) / len(ious)
        mean_prec = sum(precs) / len(precs)
        mean_rec = sum(recs) / len(recs)
        hd = sum(hds) / len(hds)
        return {
            "Dice": mean_dice,
            "mIoU": mean_iou,
            "Precision": mean_prec,
            "Recall": mean_rec,
            "HD95": float(hd),
            "Dice_per_class": dices,
            "HD95_per_class": hds,
        }

    if num_classes == 1:
        pred_bin = (torch.sigmoid(pred) > threshold).float()
        dice = dice_coefficient(pred_bin, target, threshold=threshold)
        iou = iou_score(pred_bin, target, threshold=threshold)
        prec = precision(pred_bin, target, threshold=threshold)
        rec = recall(pred_bin, target, threshold=threshold)
        hd = hausdorff95(pred_bin, target, threshold=threshold)
        return {
            "Dice": float(dice),
            "mIoU": float(iou),
            "Precision": float(prec),
            "Recall": float(rec),
            "HD95": float(hd),
        }

    else:
        pred_cls = torch.argmax(torch.softmax(pred, dim=1), dim=1)
        dices, ious, precs, recs = [], [], [], []

        for c in range(num_classes):
            pred_c = (pred_cls == c).float()
            target_c = (target == c).float()

            dices.append(float(dice_coefficient(pred_c, target_c)))
            ious.append(float(iou_score(pred_c, target_c)))
            precs.append(float(precision(pred_c, target_c)))
            recs.append(float(recall(pred_c, target_c)))

        mean_dice = sum(dices) / len(dices)
        mean_iou = sum(ious) / len(ious)
        mean_prec = sum(precs) / len(precs)
        mean_rec = sum(recs) / len(recs)
        hd = hausdorff95(pred_cls, target)

        return {
            "Dice": mean_dice,
            "mIoU": mean_iou,
            "Precision": mean_prec,
            "Recall": mean_rec,
            "HD95": float(hd),
            "Dice_per_class": dices,
        }
