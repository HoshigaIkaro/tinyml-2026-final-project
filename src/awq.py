"""Weight-only AWQ and joint W4A4 scale selection using signed calibration inputs."""
import math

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


@torch.inference_mode()
def select_joint_scale(group, calibration, weight_group, activation_group, awq_scale,
                       smoothquant_scale=None):
    """Select a preset scale by reconstruction error with both operands quantized."""
    layer = group.linears[0]
    device, dtype = layer.weight.device, layer.weight.dtype
    x = calibration.samples.to(device)
    awq_scale = awq_scale.to(device)
    candidates = {"identity": None, "awq": awq_scale}
    if smoothquant_scale is not None:
        smoothquant_scale = smoothquant_scale.to(device)
        candidates["smoothquant"] = smoothquant_scale
        candidates["geometric_mean"] = awq_scale.sqrt() * smoothquant_scale.sqrt()
    else:
        candidates["sqrt_awq"] = awq_scale.sqrt()

    quantized_inputs = {
        name: pseudo_quantize_tensor(
            x.to(dtype) if scale is None else (x / scale).to(dtype),
            4, activation_group).float()
        for name, scale in candidates.items()
    }
    errors = torch.zeros(len(candidates), device=device)
    for linear in group.linears:
        for rows in linear.weight.split(256):
            reference = F.linear(x, rows.float())
            for index, (name, scale) in enumerate(candidates.items()):
                weights = rows if scale is None else (rows.float() * scale).to(rows.dtype)
                quantized_weight = pseudo_quantize_tensor(weights, 4, weight_group).float()
                prediction = F.linear(quantized_inputs[name], quantized_weight)
                errors[index] += (prediction - reference).square().sum()

    losses = errors.tolist()
    best_index = min(range(len(losses)),
                     key=lambda i: losses[i] if math.isfinite(losses[i]) else math.inf)
    if not math.isfinite(losses[best_index]):
        raise ValueError(f"No finite W4A4 reconstruction candidate for {group.name}")
    name = tuple(candidates)[best_index]
    selected = candidates[name]
    return (None if selected is None else selected.cpu()), name
