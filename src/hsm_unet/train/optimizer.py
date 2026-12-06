import torch


def build_optimizer(model, cfg):
    name = cfg.get("optimizer", "Adam").lower()
    lr = cfg.get("lr", 1e-3)
    weight_decay = cfg.get("weight_decay", 1e-5)
    params = model.parameters()

    if name == "adam":
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    elif name == "adamw":
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    elif name == "sgd":
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    elif name == "rmsprop":
        optimizer = torch.optim.RMSprop(params, lr=lr, weight_decay=weight_decay, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer: {name}")

    print(f"[Optimizer] Using {name.upper()} (lr={lr}, weight_decay={weight_decay})")
    return optimizer


def build_scheduler(optimizer, cfg):
    name = cfg.get("scheduler", "none").lower()
    epochs = cfg.get("epochs", 100)

    if name == "none":
        return None
    elif name == "step":
        step_size = cfg.get("step_size", 30)
        gamma = cfg.get("gamma", 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    else:
        raise ValueError(f"Unsupported scheduler: {name}")

    print(f"[Scheduler] Using {name.upper()} policy")
    return scheduler
