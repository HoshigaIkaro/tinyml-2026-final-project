"""SmoothQuant channel migration for the groups directly following a norm."""
import torch


def get_smoothing_factor(x, w, migration_strength):
    """Accept observed inputs or their per-channel absolute peaks."""
    peak = x.abs() if x.ndim == 1 else x.abs().amax(dim=0)
    weights = w if isinstance(w, (tuple, list)) else [w]
    w_peak = torch.stack([weight.abs().amax(dim=0) for weight in weights]).amax(dim=0)
    alpha = migration_strength
    return (peak.to(w_peak.device).float().clamp_min(1e-5).pow(alpha) /
            w_peak.float().clamp_min(1e-5).pow(1-alpha)).clamp_min(1e-5)


@torch.inference_mode()
def smoothing_scales(groups, calibration, alpha):
    return {g.name: get_smoothing_factor(calibration[g.name].peak,
                                         [layer.weight for layer in g.linears], alpha).cpu()
            for g in groups if g.norm is not None}
