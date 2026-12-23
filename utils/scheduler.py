from torch.optim.lr_scheduler import OneCycleLR

def CycleLR(
    optimizer,
    total_steps,                 # ← T_max
    warmup_steps=2000,           # ← T_warmup
    warmup_start_factor=0.1,     # ← start_factor
    min_lr=1e-4,                 # ← eta_min
    max_lr=None,                # ← max_lr
    cycle_momentum=False,
):
    if warmup_steps <= 2: # no warmup
        warmup_start_factor=1.0
    div_factor = 1.0 / warmup_start_factor
    final_div_factor = max_lr / (min_lr * div_factor)

    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=total_steps,
        pct_start=warmup_steps / total_steps,
        anneal_strategy='cos',
        div_factor=div_factor,
        final_div_factor=final_div_factor,
        cycle_momentum=cycle_momentum,
    )
    return scheduler
