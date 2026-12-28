from __future__ import annotations

import logging

import torch

log = logging.getLogger(__name__)

_APPLIED = False


def direct_copies_corrupt(n: int = 1_000_000, trials: int = 3) -> bool:
    k = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if k < 2:
        return False
    for a in range(k):
        for b in range(k):
            if a == b:
                continue
            for _ in range(trials):
                x = torch.randn(n, device=f"cuda:{a}")
                y = x.to(f"cuda:{b}")
                if not torch.equal(x.cpu(), y.cpu()):
                    return True
    return False


def applied() -> bool:
    return _APPLIED


def apply() -> None:
    global _APPLIED
    if _APPLIED:
        return
    import accelerate.hooks as hooks
    from accelerate.utils import operations as ops

    _orig = ops.send_to_device

    def staged(tensor, device, non_blocking=False, skip_keys=None):
        dev = device if isinstance(device, torch.device) else torch.device(device)
        if dev.type != "cuda" or dev.index is None:
            return _orig(tensor, device, non_blocking=non_blocking, skip_keys=skip_keys)

        def _move(t: torch.Tensor) -> torch.Tensor:
            if t.is_cuda and t.device != dev:
                return t.to("cpu").to(dev)
            return t.to(dev, non_blocking=non_blocking)

        return ops.recursively_apply(_move, tensor)

    ops.send_to_device = staged
    hooks.send_to_device = staged
    _APPLIED = True
    log.warning("p2p_guard: cross-GPU copies are staged through host memory "
                "(direct device-to-device copies are corrupted on this host)")


def guard_if_needed(n_devices_used: int | None = None) -> bool:
    if _APPLIED:
        return True
    k = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if k < 2 or (n_devices_used is not None and n_devices_used < 2):
        return False
    if direct_copies_corrupt():
        apply()
    return _APPLIED
