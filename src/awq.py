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
def pseudo_quantize_model_weight(
    model: nn.Module,
    w_bit: int,
    q_group_size: int
):
    """Pseudo quantizes the module's linear layers' weights in place.

    Args:
        model (nn.Module): the module to quantize
        w_bit (int): the target bitwidth
        q_group_size (int): the quantization group size
    """
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            m.weight.data = pseudo_quantize_tensor(
                m.weight.data, n_bit=w_bit, q_group_size=q_group_size)


@torch.no_grad()
def pseudo_quantize_model_salient_weight_fp16(
    model: nn.Module,
    w_bit: int,
    q_group_size: int,
    input_feat: InputFeatures
):
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            importance = sum(input_feat[n]).float()  # type: ignore

            ############### YOUR CODE STARTS HERE ###############

            # Step 1: Find 1% of the salient weight channels according to importance (hint: use torch.topk())
            _outlier_values, outlier_indices = torch.topk(
                importance, int(importance.shape[0] * 0.01))
            ############### YOUR CODE ENDS HERE #################

            # Back up the values of the salient weight channels
            outlier = m.weight.data[:, outlier_indices].clone()

            m.weight.data = pseudo_quantize_tensor(
                m.weight.data, n_bit=w_bit, q_group_size=q_group_size)

            ############### YOUR CODE STARTS HERE ###############

            # Step 2: Restore the 1% salient weight channels to their original FP16 values
            m.weight.data[:, outlier_indices] = outlier
            ############### YOUR CODE ENDS HERE #################


@torch.no_grad()
def pseudo_quantize_model_random_weight_fp16(
    model: nn.Module,
    w_bit: int,
    q_group_size: int,
    input_feat: InputFeatures
):
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            importance = sum(input_feat[n]).float()  # type: ignore

            ############### YOUR CODE STARTS HERE ###############

            # Step 1: Randomly choose 1% of the weight channels
            num_weight_channels = importance.shape[0]
            outlier_mask = torch.randperm(num_weight_channels)[
                :int(num_weight_channels * 0.01)]
            ############### YOUR CODE ENDS HERE #################

            # Back up the values of the selected weight channels
            outlier = m.weight.data[:, outlier_mask].clone()

            m.weight.data = pseudo_quantize_tensor(
                m.weight.data, n_bit=w_bit, q_group_size=q_group_size)

            ############### YOUR CODE STARTS HERE ###############

            # Step 2: Restore the 1% selected weight channels to their original FP16 values
            m.weight.data[:, outlier_mask] = outlier
            ############### YOUR CODE ENDS HERE #################


@torch.no_grad()
def pseudo_quantize_model_weight_scaleup(
    model: nn.Module,
    w_bit: int,
    q_group_size: int,
    input_feat: InputFeatures,
    scale_factor: torch.Tensor
):
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            importance = sum(input_feat[n]).float()  # type: ignore

            ############### YOUR CODE STARTS HERE ###############

            # Step 1: Find 1% of the salient weight channels
            _, outlier_mask = torch.topk(
                importance, int(importance.shape[0] * 0.01))
            ############### YOUR CODE ENDS HERE #################

            # To simulate applying the scale factor, we can simply multiply it before quantization, and then divide by the scale factor after quantization.
            # Scale up the values of the salient weight channels
            m.weight.data[:, outlier_mask] *= scale_factor

            m.weight.data = pseudo_quantize_tensor(
                m.weight.data, n_bit=w_bit, q_group_size=q_group_size)

            ############### YOUR CODE STARTS HERE ###############

            # Step 2: Scale back down the values of the salient weight channels
            m.weight.data[:, outlier_mask] /= scale_factor

            ############### YOUR CODE ENDS HERE #################


@torch.no_grad()
def scale_ln_fcs(
    ln:  nn.LayerNorm,
    fcs: nn.Linear | list[nn.Linear],
    scales: torch.Tensor
):
    if not isinstance(fcs, list):
        fcs = [fcs]

    scales = scales.to(ln.weight.device)

    ln.weight.div_(scales)
    if hasattr(ln, 'bias') and ln.bias is not None:
        ln.bias.div_(scales)

    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))

    for p in ln.parameters():
        assert torch.isnan(p).sum() == 0
    for fc in fcs:
        for p in fc.parameters():
            assert torch.isnan(p).sum() == 0


@torch.no_grad()
def scale_fc_fc(
    fc1: nn.Linear,
    fc2: nn.Linear,
    scales: torch.Tensor
):
    assert isinstance(fc1, nn.Linear)
    assert isinstance(fc2, nn.Linear)

    scales = scales.to(fc1.weight.device)

    # fc1.weight.div_(scales.view(-1, 1))
    fc1.weight[-scales.size(0):].div_(scales.view(-1, 1))
    if fc1.bias is not None:
        fc1.bias.div_(scales.view(-1))

    fc2.weight.mul_(scales.view(1, -1))

    for p in fc1.parameters():
        assert torch.isnan(p).sum() == 0
    for p in fc2.parameters():
        assert torch.isnan(p).sum() == 0


# find the best scale ratio
def search_module_scale(
    block: nn.Module,
    linears2scale: list,
    x: torch.Tensor,
    w_bit: int,
    q_group_size: int,
    kwargs={}
):
    x = x.to(next(block.parameters()).device)
    with torch.no_grad():
        org_out = block(x, **kwargs)
        if isinstance(org_out, tuple):
            org_out = org_out[0]

    s_x = x.view(-1, x.shape[-1]).abs().mean(0)

    ############### YOUR CODE STARTS HERE ###############

    # Step 1: Initialize the best_error, best_ratio and best_scales
    best_error = math.inf
    best_ratio = -1
    best_scales = torch.zeros(
        s_x.shape, device=s_x.device, dtype=s_x.dtype)
    ############### YOUR CODE ENDS HERE #################

    n_grid = 20
    history = []

    org_sd = {k: v.cpu() for k, v in block.state_dict().items()}
    for ratio in range(n_grid):
        # ratio is the \alpha in the formula
        ratio = ratio * 1 / n_grid

        ############### YOUR CODE STARTS HERE ###############

        # Step 2: Calculate the scales by the formula: scales = s_x^ratio
        scales = torch.pow(s_x, ratio)
        ############### YOUR CODE ENDS HERE #################

        # fc2 takes the output of a ReLU, so a few of its input channels never
        # activate and their mean magnitude is exactly zero. Those would make
        # scales.min() zero and the normalization below divide by zero, so the
        # scales are given a small positive floor first.
        scales = scales.clamp(min=1e-4)
        scales = scales / (scales.max() * scales.min()).sqrt().view(1, -1)

        for fc in linears2scale:

            scales = scales.to(fc.weight.device)

            # Scale up the values of the weight channels
            fc.weight.mul_(scales)

            fc.weight.data = pseudo_quantize_tensor(
                fc.weight.data, w_bit, q_group_size)

            ############### YOUR CODE STARTS HERE ###############

            # Step 3: Scale back down the values of the weight channels
            fc.weight.div_(scales)

            ############### YOUR CODE ENDS HERE #################

        out = block(x, **kwargs)
        if isinstance(out, tuple):
            out = out[0]

        # float prevents overflow
        loss = (org_out - out).float().pow(2).mean().item()
        history.append(loss)
        is_best = loss < best_error
        if is_best:
            best_error = loss
            best_ratio = ratio
            best_scales = scales
        block.load_state_dict(org_sd)

    if best_ratio == -1:
        print(history)
        raise Exception

    best_scales = best_scales.view(-1)

    assert torch.isnan(best_scales).sum() == 0, best_scales
    return best_scales.detach()


@torch.no_grad()
def auto_scale_block_opt(
    module: OPTDecoderLayer,
    name: str,
    w_bit: int,
    q_group_size: int,
    input_feat: InputFeatures
):
    """Pseudo quantizes the decoder layer in place with AWQ.

    Args:
        model (nn.Module): the decoder layer module
        name (str): the module's path
        w_bit (int): the target weight bit width
        q_group_size (int): the quantization group size
        input_feat (InputFeatures): the list of input features in the model
    """

    # attention input
    inp = input_feat[name + '.self_attn.out_proj']
    inp = torch.cat([x.unsqueeze(0) for x in inp], dim=0).unsqueeze(0)
    qkv = [module.self_attn.q_proj,
           module.self_attn.k_proj, module.self_attn.v_proj]
    final_scales = search_module_scale(
        module.self_attn, qkv, inp, w_bit, q_group_size)
    scale_ln_fcs(module.self_attn_layer_norm, qkv, final_scales)

    # attn out
    inp = input_feat[name + '.self_attn.out_proj']
    inp = torch.cat([x.unsqueeze(0) for x in inp], dim=0)
    final_scales = search_module_scale(module.self_attn.out_proj, [
        module.self_attn.out_proj], inp, w_bit, q_group_size)
    scale_fc_fc(module.self_attn.v_proj,
                module.self_attn.out_proj, final_scales)

    # fc1
    inp = input_feat[name + '.fc1']
    inp = torch.cat([x.unsqueeze(0) for x in inp], dim=0)
    final_scales = search_module_scale(
        module.fc1, [module.fc1], inp, w_bit, q_group_size)
    scale_ln_fcs(module.final_layer_norm, module.fc1, final_scales)

    # fc2
    inp = input_feat[name + '.fc2']
    inp = torch.cat([x.unsqueeze(0) for x in inp], dim=0)
    final_scales = search_module_scale(
        module.fc2, [module.fc2], inp, w_bit, q_group_size)
    scale_fc_fc(module.fc1, module.fc2, final_scales)


@torch.no_grad()
def pseudo_quantize_model_weight_auto_scale(
    model: nn.Module,
    w_bit: int,
    q_group_size: int,
    input_feat: InputFeatures
):
    """Pseudo quantizes the model in place with AWQ, using auto scale for the decoder layers.

    Args:
        model (nn.Module): the model
        w_bit (int): the target weight bit width
        q_group_size (int): the quantization group size
        input_feat (InputFeatures): the list of input features in the model
    """
    for name, module in model.named_modules():
        if isinstance(module, OPTDecoderLayer):
            auto_scale_block_opt(module, name, w_bit, q_group_size, input_feat)

    for n, module in model.named_modules():
        if isinstance(module, nn.Linear):
            module.weight.data = pseudo_quantize_tensor(
                module.weight.data, n_bit=w_bit, q_group_size=q_group_size)
