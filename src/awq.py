"""Lab-style AWQ power search using signed calibration inputs."""
import torch
from torch.nn import functional as F
from utils import pseudo_quantize_tensor


@torch.inference_mode()
def search_scales(group, calibration, weight_group, ratios):
    """Minimize joint projection output MSE; every candidate uses the original weights."""
    device = group.linears[0].weight.device
    magnitude = calibration.mean_abs.to(device).clamp_min(1e-4)
    x = calibration.samples.to(device)
    best_loss, best_scale, best_ratio = float("inf"), None, None
    for ratio in ratios:
        scale = magnitude.pow(ratio)
        scale = scale / (scale.min() * scale.max()).sqrt()
        error = torch.zeros((), device=device)
        for linear in group.linears:
            for rows in linear.weight.split(256):
                scaled_weight = (rows.float() * scale).to(rows.dtype)
                approx = pseudo_quantize_tensor(scaled_weight, 4, weight_group).float() / scale
                # The bias cancels in the difference between projection outputs.
                error += F.linear(x, approx - rows.float()).square().sum()
        loss = error.item()
        if loss < best_loss:
            best_loss, best_scale, best_ratio = loss, scale, ratio
    if best_scale is None:
        raise ValueError("AWQ search found no finite candidate")
    return best_scale.cpu(), best_ratio
