from contextlib import nullcontext
import numpy as np
import torch
import torch.distributed as dist

from .metrics import compute_metrics


@torch.no_grad()
def predict(net, loader, device, use_amp: bool = False):
    """net: the CLIPModel (maps [N,3,H,W] -> [N,1]). Averages predictions over the crops of each image."""
    net.eval()
    preds, targets = [], []
    amp_enabled = use_amp and device.type == 'cuda'
    for x, y in loader:
        b, n = x.shape[:2]
        x_flat = x.flatten(0, 1).to(device, non_blocking=True)
        with torch.autocast(device_type='cuda', dtype=torch.float16) if amp_enabled else nullcontext():
            out = net(x_flat)   # [b*n, 1]
        preds.append(out.view(b, n).float().mean(1).cpu())
        targets.append(y)
    if not preds:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


def evaluate(net, loaders: dict, device, is_ddp: bool = False, rank: int = 0, use_amp: bool = False):
    """{name: metrics} for every loader. Under DDP, rank 0 returns full metrics and other ranks return {}."""
    results = {}
    world_size = dist.get_world_size() if is_ddp else 1
    for name, loader in loaders.items():
        p, t = predict(net, loader, device, use_amp=use_amp)
        if is_ddp:
            gathered = [None] * world_size if rank == 0 else None
            dist.gather_object((p, t), gathered, dst=0)
            if rank != 0:
                continue
            p = np.concatenate([g[0] for g in gathered])
            t = np.concatenate([g[1] for g in gathered])
        results[name] = compute_metrics(p, t)
    return results


def mean_of(results: dict, key: str) -> float:
    return float(np.mean([m[key] for m in results.values()]))
