"""Group-wise fake quantization, decoder layer selection, and scoring."""
from dataclasses import dataclass
from collections.abc import Iterable
import math

import torch
from torch import nn
from torch.nn import functional as F


def pseudo_quantize_tensor(w: torch.Tensor, n_bit: int = 4, q_group_size: int = -1, *,
                           clipping=None):
    """Affine round/dequantize per row group, optionally narrowing its bounds."""
    if not w.is_floating_point() or not 1 <= n_bit <= 8:
        raise ValueError("Expected floating point inputs and a precision from 1 to 8")
    width = w.shape[-1]
    group = width if q_group_size == -1 else q_group_size
    if group < 1 or width % group:
        raise ValueError(f"Group {group} must divide the feature width {width}")
    x = w.reshape(-1, group).float()
    lo = x.amin(dim=1, keepdim=True).clamp(max=0)
    hi = x.amax(dim=1, keepdim=True).clamp(min=0)
    levels = 2**n_bit - 1
    if clipping == "fixed":
        lo, hi = 0.9 * lo, 0.9 * hi
    elif clipping == "gap":
        if group > 1:
            # Test both tails against the original, unclipped quantization step.
            threshold = 2 * ((hi - lo) / levels)
            next_lo = x.topk(2, dim=1, largest=False).values[:, 1:].clamp(max=0)
            next_hi = x.topk(2, dim=1).values[:, 1:].clamp(min=0)
            lo = torch.where(next_lo - lo > threshold, (lo + next_lo) / 2, lo)
            hi = torch.where(hi - next_hi > threshold, (hi + next_hi) / 2, hi)
    elif clipping is not None:
        raise ValueError(f"Unknown clipping rule: {clipping}")
    step = (hi - lo) / levels
    step = torch.where(step == 0, 1., step)
    zero = (-lo / step).round().clamp(0, levels)
    code = ((x / step).round() + zero).clamp(0, levels)
    return ((code - zero) * step).reshape_as(w).to(w.dtype)


@dataclass
class ProjectionGroup:
    """Projections sharing an input; a preceding norm can absorb inverse scales."""
    name: str
    norm: nn.Module | None
    linears: tuple[nn.Linear, ...]


def projection_groups(model):
    groups = []
    arch = model.config.model_type
    if arch == "opt":
        for i, b in enumerate(model.model.decoder.layers):
            if not b.do_layer_norm_before:
                raise ValueError("Expected pre-norm OPT")
            a = b.self_attn
            groups.extend([
                ProjectionGroup(f"{i}.qkv", b.self_attn_layer_norm, (a.q_proj, a.k_proj, a.v_proj)),
                ProjectionGroup(f"{i}.out", None, (a.out_proj,)),
                ProjectionGroup(f"{i}.fc1", b.final_layer_norm, (b.fc1,)),
                ProjectionGroup(f"{i}.fc2", None, (b.fc2,)),
            ])
    elif arch == "llama":
        for i, b in enumerate(model.model.layers):
            a, m = b.self_attn, b.mlp
            groups.extend([
                ProjectionGroup(f"{i}.qkv", b.input_layernorm, (a.q_proj, a.k_proj, a.v_proj)),
                ProjectionGroup(f"{i}.out", None, (a.o_proj,)),
                ProjectionGroup(f"{i}.gate_up", b.post_attention_layernorm, (m.gate_proj, m.up_proj)),
                ProjectionGroup(f"{i}.down", None, (m.down_proj,)),
            ])
    elif arch == "gpt_neox":
        for i, b in enumerate(model.gpt_neox.layers):
            a, m = b.attention, b.mlp
            groups.extend([
                ProjectionGroup(f"{i}.qkv", b.input_layernorm, (a.query_key_value,)),
                ProjectionGroup(f"{i}.out", None, (a.dense,)),
                ProjectionGroup(f"{i}.up", b.post_attention_layernorm, (m.dense_h_to_4h,)),
                ProjectionGroup(f"{i}.down", None, (m.dense_4h_to_h,)),
            ])
    else:
        raise ValueError(f"Unsupported model type {arch}")
    return groups


@dataclass
class Calibration:
    peak: torch.Tensor
    mean_abs: torch.Tensor
    samples: torch.Tensor


@torch.inference_mode()
def collect_calibration(model, groups, blocks, tokens_per_block=16):
    """Keep channel statistics on all calibration tokens and a bounded signed sample."""
    if tokens_per_block < 1:
        raise ValueError("tokens_per_block must be positive")
    stats, handles = {}, []

    def observe(name):
        def hook(module, args):
            x = args[0].detach().reshape(-1, args[0].size(-1)).float()
            magnitude = x.abs()
            indices = torch.linspace(0, len(x)-1, min(len(x), tokens_per_block)).long()
            sample = x.index_select(0, indices.to(x.device)).cpu()
            peak, total = magnitude.amax(0).cpu(), magnitude.sum(0).cpu()
            if name not in stats:
                stats[name] = [peak, total, len(x), [sample]]
            else:
                acc = stats[name]
                acc[0] = torch.maximum(acc[0], peak)
                acc[1] += total
                acc[2] += len(x)
                acc[3].append(sample)
        return hook

    try:
        for g in groups:
            handles.append(g.linears[0].register_forward_pre_hook(observe(g.name)))
        for block in blocks:
            model.base_model(block.to(model.device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return {name: Calibration(peak, total/count, torch.cat(samples))
            for name, (peak, total, count, samples) in stats.items()}


@torch.inference_mode()
def apply_quantization(groups, scales, weight_group, activation_group, *,
                       activation_clipping=None):
    """Modify a fresh model once. None for weight_group disables weight rounding."""
    for group in groups:
        s = scales.get(group.name)
        if s is not None:
            s = s.to(group.linears[0].weight.device)
            if group.norm is not None:
                group.norm.weight.copy_(group.norm.weight.float() / s)
                bias = getattr(group.norm, "bias", None)
                if bias is not None:
                    bias.copy_(bias.float() / s)
        for layer in group.linears:
            for rows in layer.weight.split(256):
                values = rows if s is None else (rows.float() * s).to(rows.dtype)
                if weight_group is not None:
                    values = pseudo_quantize_tensor(values, 4, weight_group)
                rows.copy_(values)
            divisor = s if group.norm is None else None
            if divisor is not None or activation_group is not None:
                def before_linear(module, args, divisor=divisor):
                    x = args[0]
                    if divisor is not None:
                        x = (x.float() / divisor).to(x.dtype)
                    if activation_group is not None:
                        x = pseudo_quantize_tensor(x, 4, activation_group,
                                                   clipping=activation_clipping)
                    return (x, *args[1:])
                layer.register_forward_pre_hook(before_linear)


@torch.inference_mode()
def perplexity(model, blocks: Iterable[torch.Tensor]):
    total_loss, targets = 0., 0
    for ids in blocks:
        if ids.size(1) < 2:
            continue
        ids = ids.to(model.device)
        logits = model(ids, use_cache=False).logits[:, :-1].float()
        labels = ids[:, 1:]
        total_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                      labels.reshape(-1), reduction="sum").item()
        targets += labels.numel()
    if not targets:
        raise ValueError("Need at least one next-token target")
    ppl = math.exp(total_loss / targets)
    if not math.isfinite(ppl):
        raise ValueError("Non-finite perplexity")
    return ppl, targets
