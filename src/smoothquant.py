import tqdm
import torch
from torch import nn
from transformers import PreTrainedTokenizerBase
from datasets import load_dataset
from functools import partial
from transformers.models.opt.modeling_opt import OPTDecoderLayer
import math

from utils import InputFeatures, pseudo_quantize_tensor


@torch.no_grad()
def get_smoothing_factor(
    x: torch.Tensor,
    w: torch.Tensor | list[torch.Tensor],
    migration_strength: float
) -> torch.Tensor:
    """Computes per-channel smoothing factor for a linear layer

    Args:
        x (torch.Tensor): input tensor, shape (number of tokens, input channels)
        w (torch.Tensor | list[torch.Tensor]): weight tensor or a list of weight tensors all with same shape;
            shape (output channels dimension, input channels)
        migration_strength (float): the migration strength

    Returns:
        torch.Tensor: a float32 tensor of per-channel scales; of shape (input channels, )
    """
    assert len(x.shape) == 2

    # input channel j: max(|x[:, j|)^migration_strength
    x_abs_max = x.abs().amax(dim=0)  # shape: (input channels,)

    # input channel j: max(|w[:, j]|)^(1-migration_strength)
    if isinstance(w, list):
        w_abs_max = torch.stack([wi.abs().amax(dim=0) for wi in w]).amax(dim=0)
    else:
        w_abs_max = w.abs().amax(dim=0)  # shape: (input channels, )

    scales = x_abs_max.float().pow(migration_strength) / \
        w_abs_max.float().clamp(min=1e-4).pow(1 - migration_strength)
    return scales.clamp(min=1e-4)  # shape: (input channels, )


@torch.no_grad()
def smooth_ln_fcs(
    ln: nn.LayerNorm,
    fcs: nn.Linear | list[nn.Linear],
    x: torch.Tensor,
    migration_strength: float,
):
    assert len(x.shape) == 2
    if isinstance(fcs, nn.Linear):
        fcs = [fcs]

    s = get_smoothing_factor(
        x, [fc.weight.data for fc in fcs], migration_strength)
    inv_s = (1.0 / s).to(ln.bias.data.dtype)

    # scale input through layer norm
    ln.weight.data = (ln.weight.float() * inv_s).to(ln.weight.data.dtype)
    ln.bias.data = (ln.bias.float() * inv_s).to(ln.bias.data.dtype)

    # scale all weight matrices by same scale
    for fc in fcs:
        fc.weight.data = (fc.weight.data.float() * s).to(fc.weight.data.dtype)


@torch.no_grad()
def smooth_block_opt(
    block: OPTDecoderLayer,
    name: str,
    migration_strength: float,
    input_feat: InputFeatures,
):
    device = block.self_attn.q_proj.weight.device

    # attention in
    x = torch.stack(input_feat[name + ".self_attn.q_proj"], dim=0).to(device)
    smooth_ln_fcs(
        ln=block.self_attn_layer_norm,
        fcs=[
            block.self_attn.q_proj,
            block.self_attn.k_proj,
            block.self_attn.v_proj
        ],
        x=x,
        migration_strength=migration_strength
    )

    # fc1
    x = torch.stack(input_feat[name + ".fc1"], dim=0).to(device)
    smooth_ln_fcs(
        ln=block.final_layer_norm,
        fcs=[block.fc1],
        x=x,
        migration_strength=migration_strength
    )


@torch.no_grad()
def smooth_and_pseudo_quantize(
    model: nn.Module,
    w_bit: int,
    q_group_size: int,
    a_group_size: int,
    migration_strength: float,
    input_feat: InputFeatures
):
    # TODO: FIX PER-TOKEN DYNAMIC QUANTIZATION
    def quantize_activation_hook(module: nn.Module, input: tuple[torch.Tensor]):
        x = input[0]
        x_quant = pseudo_quantize_tensor(x, w_bit, a_group_size)
        return (x_quant,)
    
    for name, module in model.named_modules():
        if isinstance(module, OPTDecoderLayer):
            smooth_block_opt(module, name, migration_strength, input_feat)

    for n, module in model.named_modules():
        if isinstance(module, nn.Linear):
            module.weight.data = pseudo_quantize_tensor(
                module.weight.data, n_bit=w_bit, q_group_size=q_group_size)
            module.register_forward_pre_hook(quantize_activation_hook)
