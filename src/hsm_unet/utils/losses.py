import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
distance = None


class BoundaryLoss(nn.Module):
    def __init__(self, n_classes=3):
        super(BoundaryLoss, self).__init__()
        self.n_classes = n_classes

    def forward(self, probs, gt, dist_map=None):
        assert probs.shape == gt.shape

        if dist_map is None:
            with torch.no_grad():
                gt_numpy = gt.cpu().numpy()
                dist_map = np.zeros_like(gt_numpy)
                for b in range(gt_numpy.shape[0]):
                    for c in range(gt_numpy.shape[1]):
                        dist_map[b, c] = self.compute_edts(gt_numpy[b, c])
                dist_map = torch.from_numpy(dist_map).float().to(probs.device)

        multipled = probs * dist_map
        loss = multipled.mean()

        return loss

    def compute_edts(self, segmentation):
        global distance
        if distance is None:
            from scipy.ndimage import distance_transform_edt as _distance
            distance = _distance
        res = np.zeros_like(segmentation)
        posmask = segmentation.astype(bool)
        if posmask.any():
            negmask = ~posmask
            res = (
                np.asarray(distance(negmask)) * negmask
                - (np.asarray(distance(posmask)).astype(float) - 1) * posmask
            )
        return res


def dice_loss_binary(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred)
    target = target.float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return 1 - (2 * inter + eps) / (union + eps)


def dice_loss_multiclass(pred, target, num_classes, eps=1e-6):
    pred = torch.softmax(pred, dim=1)
    target_onehot = F.one_hot(target, num_classes).permute(0, 4, 1, 2, 3)
    inter = (pred * target_onehot).sum(dim=(2, 3, 4))
    union = pred.sum(dim=(2, 3, 4)) + target_onehot.sum(dim=(2, 3, 4))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


def multilabel_bce_dice(pred, target, alpha=0.5, eps=1e-6, channel_weights=None):
    prob = torch.sigmoid(pred)
    if channel_weights is not None:
        w = pred.new_tensor(channel_weights).view(1, -1, 1, 1, 1)
        bce = (F.binary_cross_entropy_with_logits(pred, target, reduction="none") * w).mean()
    else:
        bce = F.binary_cross_entropy_with_logits(pred, target)
    inter = (prob * target).sum(dim=(2, 3, 4))
    union = prob.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
    dice_per_ch = 1 - (2 * inter + eps) / (union + eps)
    if channel_weights is not None:
        w_ch = pred.new_tensor(channel_weights)
        dice = (dice_per_ch * w_ch).sum() / (w_ch.sum() * dice_per_ch.shape[0])
    else:
        dice = dice_per_ch.mean()
    return alpha * dice + (1 - alpha) * bce


def multilabel_focal_dice(
    pred, target, alpha=0.5, gamma=2.0, focal_alpha=0.25, eps=1e-6, channel_weights=None
):
    prob = torch.sigmoid(pred)
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    pt = prob * target + (1.0 - prob) * (1.0 - target)
    focal_weight = (1.0 - pt).pow(gamma)
    alpha_weight = focal_alpha * target + (1.0 - focal_alpha) * (1.0 - target)
    focal_per_voxel = focal_weight * alpha_weight * bce
    if channel_weights is not None:
        w = pred.new_tensor(channel_weights).view(1, -1, 1, 1, 1)
        focal = (focal_per_voxel * w).mean()
    else:
        focal = focal_per_voxel.mean()
    inter = (prob * target).sum(dim=(2, 3, 4))
    union = prob.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
    dice_per_ch = 1 - (2 * inter + eps) / (union + eps)
    if channel_weights is not None:
        w_ch = pred.new_tensor(channel_weights)
        dice = (dice_per_ch * w_ch).sum() / (w_ch.sum() * dice_per_ch.shape[0])
    else:
        dice = dice_per_ch.mean()
    return alpha * dice + (1 - alpha) * focal


def hierarchy_penalty(prob, weight=0.0):
    if weight <= 0 or prob.shape[1] < 3:
        return prob.new_tensor(0.0)
    wt = prob[:, 0]
    tc = prob[:, 1]
    et = prob[:, 2]
    penalty = F.relu(tc - wt).mean() + F.relu(et - tc).mean()
    return weight * penalty


def _resolve_channel_weights(cfg):
    raw = cfg.get("loss", {}).get("channel_weights", None)
    if raw is None:
        return None
    return [float(w) for w in raw]


def build_loss(cfg):
    loss_type = cfg.get("loss", {}).get("type", "auto").lower()
    alpha = cfg.get("loss", {}).get("alpha", 0.5)
    use_focal = bool(cfg.get("loss", {}).get("use_focal", False))
    focal_gamma = float(cfg.get("loss", {}).get("focal_gamma", 2.0))
    focal_alpha = float(cfg.get("loss", {}).get("focal_alpha", 0.25))
    hierarchy_weight = float(cfg.get("loss", {}).get("hierarchy_weight", 0.0))
    boundary_weight = float(cfg.get("loss", {}).get("boundary_weight", 0.0))
    channel_weights = _resolve_channel_weights(cfg)
    out_channels = cfg.get("model", {}).get("out_channels", 1)
    boundary_loss = BoundaryLoss(n_classes=out_channels) if boundary_weight > 0 else None

    def _split_target(target):
        if isinstance(target, (tuple, list)) and len(target) == 2:
            return target[0], target[1]
        return target, None

    def _boundary_term(pred, target, is_multilabel, dist_map=None):
        if boundary_loss is None:
            return 0.0
        if is_multilabel:
            probs = torch.sigmoid(pred)
            gt = target.float()
        else:
            probs = torch.softmax(pred, dim=1)
            if target.ndim == 5 and target.shape[1] == 1:
                target = target.squeeze(1)
            gt = F.one_hot(target.long(), out_channels).permute(0, 4, 1, 2, 3).float()
        return boundary_weight * boundary_loss(probs, gt, dist_map=dist_map)

    def loss_fn(pred, target):
        target, dist_map = _split_target(target)
        if isinstance(target, (tuple, list)):
            target = target[0]
        if out_channels == 1:
            if loss_type in ["bce", "auto"]:
                return F.binary_cross_entropy_with_logits(pred, target.float()) + _boundary_term(
                    pred, target, True, dist_map=dist_map
                )
            elif loss_type == "dice":
                return dice_loss_binary(pred, target) + _boundary_term(
                    pred, target, True, dist_map=dist_map
                )
            elif loss_type in ["mixed", "dice_ce"]:
                base = alpha * dice_loss_binary(pred, target) + (
                    1 - alpha
                ) * F.binary_cross_entropy_with_logits(pred, target.float())
                return base + _boundary_term(pred, target, True, dist_map=dist_map)

        else:
            if target.ndim == 5 and target.dtype != torch.long:
                if loss_type in ["mixed", "dice_ce", "auto"]:
                    if use_focal:
                        base = multilabel_focal_dice(
                            pred,
                            target,
                            alpha=alpha,
                            gamma=focal_gamma,
                            focal_alpha=focal_alpha,
                            channel_weights=channel_weights,
                        )
                    else:
                        base = multilabel_bce_dice(
                            pred, target, alpha=alpha, channel_weights=channel_weights
                        )
                    return (
                        base
                        + _boundary_term(pred, target, True, dist_map=dist_map)
                        + hierarchy_penalty(torch.sigmoid(pred), hierarchy_weight)
                    )
                elif loss_type == "bce":
                    base = F.binary_cross_entropy_with_logits(pred, target)
                    return (
                        base
                        + _boundary_term(pred, target, True, dist_map=dist_map)
                        + hierarchy_penalty(torch.sigmoid(pred), hierarchy_weight)
                    )
                elif loss_type == "dice":
                    base = multilabel_bce_dice(
                        pred, target, alpha=1.0, channel_weights=channel_weights
                    )
                    return (
                        base
                        + _boundary_term(pred, target, True, dist_map=dist_map)
                        + hierarchy_penalty(torch.sigmoid(pred), hierarchy_weight)
                    )

            if target.ndim == 5 and target.shape[1] == 1:
                target = target.squeeze(1)

            if loss_type in ["ce", "auto"]:
                return F.cross_entropy(pred, target.long()) + _boundary_term(
                    pred, target, False, dist_map=dist_map
                )
            elif loss_type == "dice":
                return dice_loss_multiclass(pred, target, out_channels) + _boundary_term(
                    pred, target, False, dist_map=dist_map
                )
            elif loss_type in ["mixed", "dice_ce"]:
                dice = dice_loss_multiclass(pred, target, out_channels)
                ce = F.cross_entropy(pred, target.long())
                base = alpha * dice + (1 - alpha) * ce
                return base + _boundary_term(pred, target, False, dist_map=dist_map)

        raise ValueError(f"Unsupported loss type: {loss_type}")

    return loss_fn


def build_dynamic_loss(cfg, total_epochs):
    loss_cfg = cfg.get("loss", {})
    default_weights = [0.01, 0.33, 0.33, 0.33]
    class_weights = torch.tensor(
        loss_cfg.get("class_weights", default_weights), dtype=torch.float32
    )
    class_weights = class_weights / class_weights.sum()
    alpha = loss_cfg.get("alpha", 0.5)
    focus_ratio = loss_cfg.get("rare_focus_ratio", 0.3)
    focal_gamma = loss_cfg.get("focal_gamma", 2.0)
    focal_alpha = float(loss_cfg.get("focal_alpha", 0.25))
    use_focal = bool(loss_cfg.get("use_focal", False))
    aux_start_epoch = int(loss_cfg.get("aux_start_epoch", 0))
    focal_start_epoch = int(loss_cfg.get("focal_start_epoch", aux_start_epoch))
    focal_ramp_epochs = int(loss_cfg.get("focal_ramp_epochs", 0))
    focal_ramp_start_epoch = int(loss_cfg.get("focal_ramp_start_epoch", focal_start_epoch))
    hierarchy_weight = float(loss_cfg.get("hierarchy_weight", 0.0))
    boundary_weight = float(loss_cfg.get("boundary_weight", 0.0))
    hierarchy_warmup = int(loss_cfg.get("hierarchy_warmup_epochs", 0))
    boundary_warmup = int(loss_cfg.get("boundary_warmup_epochs", 0))
    out_channels = cfg["model"]["out_channels"]
    boundary_loss = BoundaryLoss(n_classes=out_channels) if boundary_weight > 0 else None

    def _warmup_weight(weight: float, epoch: int, warmup_epochs: int) -> float:
        if weight <= 0.0 or warmup_epochs <= 0:
            return weight
        ramp = min(1.0, float(epoch) / float(warmup_epochs))
        return weight * ramp

    def _split_target(target):
        if isinstance(target, (tuple, list)) and len(target) == 2:
            return target[0], target[1]
        return target, None

    def _focal_ramp(epoch: int) -> float:
        if not use_focal:
            return 0.0
        start_epoch = max(focal_start_epoch, focal_ramp_start_epoch)
        if epoch < start_epoch:
            return 0.0
        if focal_ramp_epochs <= 0:
            return 1.0
        return min(1.0, float(epoch - start_epoch) / float(focal_ramp_epochs))

    def _boundary_term(pred, target, is_multilabel, dist_map=None, weight: float = boundary_weight):
        if boundary_loss is None or weight <= 0.0:
            return 0.0
        if is_multilabel:
            probs = torch.sigmoid(pred)
            gt = target.float()
        else:
            probs = torch.softmax(pred, dim=1)
            if target.ndim == 5 and target.shape[1] == 1:
                target = target.squeeze(1)
            gt = F.one_hot(target.long(), out_channels).permute(0, 4, 1, 2, 3).float()
        return weight * boundary_loss(probs, gt, dist_map=dist_map)

    def dice_loss_multiclass_weighted(pred, target, num_classes, class_weights=None, eps=1e-6):
        pred = torch.softmax(pred, dim=1)
        target_onehot = F.one_hot(target, num_classes).permute(0, 4, 1, 2, 3)
        inter = (pred * target_onehot).sum(dim=(2, 3, 4))
        union = pred.sum(dim=(2, 3, 4)) + target_onehot.sum(dim=(2, 3, 4))
        dice = (2 * inter + eps) / (union + eps)
        if class_weights is not None:
            dice = (class_weights.to(pred.device) * dice).sum() / class_weights.sum()
        else:
            dice = dice.mean()
        return 1 - dice

    def loss_fn(pred, target, epoch):
        target, dist_map = _split_target(target)
        if isinstance(target, (tuple, list)):
            target = target[0]
        if epoch < aux_start_epoch:
            boundary_w = 0.0
            hierarchy_w = 0.0
        else:
            active_epoch = epoch - aux_start_epoch
            boundary_w = _warmup_weight(boundary_weight, active_epoch, boundary_warmup)
            hierarchy_w = _warmup_weight(hierarchy_weight, active_epoch, hierarchy_warmup)
        focal_weight = _focal_ramp(epoch)
        channel_weights = _resolve_channel_weights(cfg)
        if target.ndim == 5 and target.dtype != torch.long:
            base_bce = multilabel_bce_dice(
                pred, target, alpha=alpha, channel_weights=channel_weights
            )
            if use_focal and focal_weight > 0.0:
                base_focal = multilabel_focal_dice(
                    pred,
                    target,
                    alpha=alpha,
                    gamma=focal_gamma,
                    focal_alpha=focal_alpha,
                    channel_weights=channel_weights,
                )
                base = (1.0 - focal_weight) * base_bce + focal_weight * base_focal
            else:
                base = base_bce
            return (
                base
                + _boundary_term(pred, target, True, dist_map=dist_map, weight=boundary_w)
                + hierarchy_penalty(torch.sigmoid(pred), hierarchy_w)
            )

        weights = class_weights.to(pred.device)

        if epoch < total_epochs * focus_ratio:
            ce = F.cross_entropy(pred, target, weight=weights)
            dice = dice_loss_multiclass_weighted(pred, target, out_channels, class_weights=weights)
            base_no_focal = alpha * dice + (1 - alpha) * ce
            if use_focal and focal_weight > 0.0:
                pt = torch.softmax(pred, dim=1).gather(1, target.unsqueeze(1)).clamp_min(1e-6)
                focal = ((1 - pt) ** focal_gamma * (-pt.log())).mean()
                base_focal = 0.4 * dice + 0.4 * ce + 0.2 * focal
                base = (1.0 - focal_weight) * base_no_focal + focal_weight * base_focal
            else:
                base = base_no_focal
            return base + _boundary_term(pred, target, False, dist_map=dist_map, weight=boundary_w)

        ce = F.cross_entropy(pred, target, weight=weights)
        dice = dice_loss_multiclass_weighted(pred, target, out_channels, class_weights=weights)
        base_no_focal = alpha * dice + (1 - alpha) * ce
        if use_focal and focal_weight > 0.0:
            pt = torch.softmax(pred, dim=1).gather(1, target.unsqueeze(1)).clamp_min(1e-6)
            focal = ((1 - pt) ** focal_gamma * (-pt.log())).mean()
            base_focal = 0.4 * dice + 0.4 * ce + 0.2 * focal
            base = (1.0 - focal_weight) * base_no_focal + focal_weight * base_focal
        else:
            base = base_no_focal
        return base + _boundary_term(pred, target, False, dist_map=dist_map, weight=boundary_w)

    return loss_fn
