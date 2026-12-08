import math

import torch

from model.optimizers.lr_scheduler import (
    LRSchedulerConfig,
    WSDScheduler,
    setup_lr_scheduler,
)
from trainer.engine import is_one_cycle


def test_wsd_schedule_phases_and_clamping():
    p1 = torch.nn.Parameter(torch.zeros(4))
    p2 = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([{"params": [p1], "lr": 4e-4}, {"params": [p2], "lr": 1e-4}])
    cfg = LRSchedulerConfig(
        lr_schedule="wsd",
        wsd_decay_pct=0.45,
        one_cycle_steps=100,
        one_cycle_warmup_pct=0.05,
        one_cycle_start_div=25,
        one_cycle_final_div=1e3,
    )
    res = setup_lr_scheduler(opt, cfg)
    assert isinstance(res, dict) and res["interval"] == "step"
    sched = res["scheduler"]
    assert isinstance(sched, WSDScheduler)
    assert is_one_cycle(sched)

    # Step 0 starts at lr / start_div
    assert math.isclose(opt.param_groups[0]["lr"], 4e-4 / 25, rel_tol=1e-6)
    assert math.isclose(opt.param_groups[1]["lr"], 1e-4 / 25, rel_tol=1e-6)

    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(110):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])

    # Stable plateau from step 5 through step 54
    for s in range(5, 55):
        assert math.isclose(lrs[s], 4e-4, rel_tol=1e-6), f"step {s}: {lrs[s]}"

    # Monotone cosine decay from step 55 to step 99
    for s in range(55, 100):
        assert lrs[s] <= lrs[s - 1] + 1e-12

    # Clamps cleanly at final lr past total_steps
    expected_min = 4e-4 / (25 * 1e3)
    for s in range(99, 111):
        assert math.isclose(lrs[s], expected_min, rel_tol=1e-6)


def test_wsd_checkpoint_resume_exact():
    def make():
        p = torch.nn.Parameter(torch.zeros(4))
        opt = torch.optim.AdamW([{"params": [p], "lr": 4e-4}])
        sched = WSDScheduler(
            opt,
            total_steps=200,
            warmup_pct=0.05,
            decay_pct=0.45,
            start_div=25,
            final_div=1e3,
        )
        return opt, sched

    opt_a, sched_a = make()
    opt_b, sched_b = make()
    for _ in range(150):
        opt_a.step()
        sched_a.step()
    sched_b.load_state_dict(sched_a.state_dict())

    for _ in range(55):
        opt_a.step()
        sched_a.step()
        opt_b.step()
        sched_b.step()
        assert math.isclose(
            opt_a.param_groups[0]["lr"], opt_b.param_groups[0]["lr"], rel_tol=1e-12
        )
