import torch
from torch import nn
import copy
import math
from matplotlib import pyplot as plt
import numpy as np
import tqdm

##############################################
# Linear Quantization Verification functions #
##############################################


def get_quantized_range(bitwidth: int) -> tuple[int, int]:
    """ Returns the quantized range for the given bitwidth, calculated as
    [-pow(2, bitwidth - 1), pow(bitwidth - 1) - 1]
    """
    quantized_max = (1 << (bitwidth - 1)) - 1
    quantized_min = -(1 << (bitwidth - 1))
    return quantized_min, quantized_max


def linear_quantize(
    fp_tensor: torch.Tensor,
    bitwidth: int,
    scale: torch.Tensor | float,
    zero_point: torch.Tensor | int,
    dtype=torch.int8
) -> torch.Tensor:
    """
    linear quantization for single fp_tensor
      from
        fp_tensor = (quantized_tensor - zero_point) * scale
      we have,
        quantized_tensor = int(round(fp_tensor / scale)) + zero_point

    params:
        tensor (torch.Tensor): floating tensor to be quantized
        bitwidth (int): quantization bit width
        scale (torch.Tensor | float): scaling factor
        zero_point (torch.Tensor | int): the desired centroid of tensor values
        dtype (torch.dtype): the desired dtype of the quantized tensor

    return:
        (torch.Tensor) quantized tensor whose values are integers
    """
    assert (fp_tensor.dtype == torch.float)
    assert (isinstance(scale, float) or
            # type: ignore
            # type: ignore
            (scale.dtype == torch.float and scale.dim() == fp_tensor.dim()))
    assert (isinstance(zero_point, int) or
            (zero_point.dtype == dtype and zero_point.dim() == fp_tensor.dim()))

    ############### YOUR CODE STARTS HERE ###############

    # Step 1: scale the fp_tensor
    scaled_tensor = fp_tensor / scale
    # Step 2: round the floating value to integer value
    rounded_tensor = torch.round(scaled_tensor).to(dtype)
    # Step 3: shift the rounded_tensor to make zero_point 0
    shifted_tensor = rounded_tensor + zero_point
    # Step 4: clamp the shifted_tensor to lie in bitwidth-bit range
    clamped_tensor = shifted_tensor.clamp(*get_quantized_range(bitwidth))

    assert clamped_tensor.dtype == dtype
    ############### YOUR CODE ENDS HERE ###############
    return clamped_tensor


def get_quantization_scale_and_zero_point(
    fp_tensor: torch.Tensor,
    bitwidth: int
) -> tuple[float, int]:
    """
    get quantization scale for single tensor

    fp_tensor (torch.Tensor): floating tensor to be quantized
    bitwidth (int): quantization bit width

    return:
        tuple[
            (float): scale,
            (int): zero_point
        ]
    """
    quantized_min, quantized_max = get_quantized_range(bitwidth)
    fp_max = fp_tensor.max().item()
    fp_min = fp_tensor.min().item()

    ############### YOUR CODE STARTS HERE ###############

    # hint: one line of code for calculating scale
    scale = (fp_max - fp_min) / (quantized_max - quantized_min)
    # hint: one line of code for calculating zero_point
    zero_point = int(round(quantized_min - fp_min / scale))
    # clip the zero_point to fall in [quantized_min, quantized_max]
    zero_point = max(quantized_min, min(zero_point, quantized_max))
    ############### YOUR CODE ENDS HERE #################
    return scale, int(zero_point)


def linear_quantize_feature(fp_tensor: torch.Tensor, bitwidth: int):
    """
    linear quantization for feature tensor

    fp_tensor (torch.Tensor): floating feature to be quantized
    bitwidth (int): quantization bit width

    return:
        tuple[
            (torch.Tensor): quantized tensor,
            (float): scale tensor,
            (int): zero point
        ]
    """
    scale, zero_point = get_quantization_scale_and_zero_point(
        fp_tensor, bitwidth)
    quantized_tensor = linear_quantize(fp_tensor, bitwidth, scale, zero_point)
    return quantized_tensor, scale, zero_point


def plot_weight_distribution(model, bitwidth=32, layer_idx=10, sample_ratio=1.0):
    """
    Plots weight distribution for a specific layer in OPT-1.3B.

    Args:
        model: The PyTorch model.
        bitwidth: Quantization bitwidth (controls binning).
        layer_idx: The integer index of the transformer block to visualize (e.g., 0, 10, 20).
                   If None, it tries to plot the whole model (Warning: likely too many plots).
        sample_ratio: Fraction of weights to sample for faster plotting (0.0 to 1.0).
    """

    # 1. Filter parameters for the specific Qwen layer
    # OPT parameter names contain "decoder.layers.{i}." (substring match below works for both)
    prefix = f"layers.{layer_idx}." if layer_idx is not None else ""

    params_to_plot = []
    for name, param in model.named_parameters():
        if prefix in name and param.dim() > 1:
            params_to_plot.append((name, param))

    if not params_to_plot:
        print(
            f"No parameters found for layer index {layer_idx}. Check model structure.")
        return

    # 2. Setup Dynamic Grid
    num_plots = len(params_to_plot)
    cols = 3
    rows = math.ceil(num_plots / cols)

    # Adjust bins based on bitwidth
    if bitwidth <= 8:
        # Assuming get_quantized_range is defined in your scope
        qmin, qmax = get_quantized_range(bitwidth)
        bins = np.arange(qmin, qmax + 2)
        align = 'left'
        edgecolor = 'black' if bitwidth <= 4 else None
    else:
        bins = 256
        align = 'mid'
        edgecolor = None

    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = axes.ravel()  # Flatten to 1D array

    # 3. Plotting Loop
    for i, (name, param) in enumerate(params_to_plot):
        ax = axes[i]

        # Flatten weights
        weights = param.detach().view(-1).float().cpu()

        # Optional: Subsample for speed if model is huge
        if sample_ratio < 1.0:
            indices = torch.randperm(weights.nelement())[
                :int(weights.nelement() * sample_ratio)]
            weights = weights[indices]

        ax.hist(weights.numpy(), bins=bins, density=True,
                align=align, color='blue', alpha=0.5,
                edgecolor=edgecolor)

        if bitwidth <= 4:
            ax.set_xticks(np.arange(start=qmin, stop=qmax+1))  # type: ignore

        clean_name = name.replace(
            f"model.layers.{layer_idx}.", "").replace(".weight", "")
        ax.set_xlabel(clean_name, fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.grid(True, alpha=0.3)

    for j in range(i + 1, len(axes)):  # type: ignore
        axes[j].axis('off')

    title_suffix = f" - Layer {layer_idx}" if layer_idx is not None else " - All Layers"
    fig.suptitle(
        f'Weight Histogram (OPT-1.3B, {bitwidth}-bit){title_suffix}', fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.90 + (0.01 * rows))
    plt.show()


def get_quantization_scale_for_weight(weight: torch.Tensor, bitwidth: int) -> float:
    """
    get quantization scale for single tensor of weight
    weight (torch.Tensor): floating weight to be quantized
    bitwidth (int): quantization bit width
    return:
        (float): scale
    """
    # we just assume values in weight are symmetric
    # we also always make zero_point 0 for weight
    ############### YOUR CODE STARTS HERE ###############
    _q_min, q_max = get_quantized_range(bitwidth)

    r_max = weight.abs().max().item()

    scale = r_max / q_max

    return scale
    ############### YOUR CODE ENDS HERE ###############


def linear_quantize_weight_per_channel(
    tensor: torch.Tensor,
    bitwidth: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """linear quantization for weight tensor
        using different scales and zero_points for different output channels

    Args:
        tensor (torch.Tensor): floating weight to be quantized
        bitwidth (int): quantization bit width

    Returns:
        tuple[torch.Tensor, torch.Tensor, int]: (quantized tensor, scale tensor, zero point (always 0))
    """
    dim_output_channels = 0
    num_output_channels = tensor.shape[dim_output_channels]
    scale = torch.zeros(num_output_channels, device=tensor.device)
    ############### YOUR CODE STARTS HERE ###############
    # Find the scale to perform quantization
    for i in range(num_output_channels):
        # scale for output channel (row) i
        scale[i] = get_quantization_scale_for_weight(tensor[i], bitwidth)
    # reshape into column vector
    scale = scale.reshape((num_output_channels, 1))

    # apply quantization with scale per channel
    quantized_tensor = torch.zeros(
        tensor.shape, device=tensor.device, dtype=torch.int8)
    for i in range(num_output_channels):
        quantized_tensor[i] = torch.round(
            tensor[i] / scale[i]).clamp(*get_quantized_range(bitwidth))

    assert quantized_tensor.shape == tensor.shape
    ############### YOUR CODE ENDS HERE ###############
    return quantized_tensor, scale, 0


@torch.no_grad()
def peek_linear_quantization(original_model: nn.Module, layer_idx=10):
    """
    Quantizes and plots a specific layer of OPT-1.3B to avoid processing the whole model.
    """
    prefix = f"layers.{layer_idx}."

    for bitwidth in [4, 2]:
        print(f"Processing Bitwidth: {bitwidth} | Layer: {layer_idx}")
        model = copy.deepcopy(original_model)

        for name, param in model.named_parameters():
            # Filter: Only quantize the weights in the target layer
            if prefix in name and param.dim() > 1:
                # specific to your quantization function
                quantized_param, scale, zero_point = \
                    linear_quantize_weight_per_channel(param, bitwidth)

                # Overwrite weights for visualization
                param.copy_(quantized_param)

        # Pass the layer_idx to the plotting function we defined previously
        plot_weight_distribution(model, bitwidth, layer_idx=layer_idx)


def quantized_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    feature_bitwidth: int,
    weight_bitwidth: int,
    input_zero_point: int,
    output_zero_point: int,
    input_scale: float,
    weight_scale: torch.Tensor,
    output_scale: float
) -> torch.Tensor:
    """
    quantized fully-connected layer

    input: (torch.Tensor): quantized input (torch.int8)
    weight: (torch.Tensor): quantized weight (torch.int8)
    feature_bitwidth: (int): quantization bit width of input and output
    weight_bitwidth: (int): quantization bit width of weight
    input_zero_point: (int): input zero point
    output_zero_point: (int): output zero point
    input_scale: (float): input feature scale
    weight_scale: (torch.Tensor): weight per-channel scale
    output_scale: (float): output feature scale

    return:
        (torch.Tensor): quantized output feature (torch.int8)
    """
    assert (input.dtype == torch.int8)
    assert (weight.dtype == input.dtype)
    assert (isinstance(input_zero_point, int))
    assert (isinstance(output_zero_point, int))
    assert (isinstance(input_scale, float))
    assert (isinstance(output_scale, float))
    assert (weight_scale.dtype == torch.float)

    # Step 1: integer-based fully-connected (8-bit multiplication with 32-bit accumulation)
    if 'cpu' in input.device.type:
        # use 32-b MAC for simplicity
        output = torch.nn.functional.linear(
            input.to(torch.int32), weight.to(torch.int32), bias=None)
    else:
        # current version pytorch does not yet support integer-based linear() on GPUs
        output = torch.nn.functional.linear(
            input.float(), weight.float(), bias=None)

    ############### YOUR CODE STARTS HERE ###############
    # Step 2: subtract the input zero point, then scale the output
    #         hint: 1. Step 1 computed Linear[q_input, q_weight], but the dequantized input is
    #                  input_scale * (q_input - input_zero_point). What is left over is
    #                  input_zero_point * weight.sum(dim=1), one value per output channel --
    #                  this is the Q_bias term in the formula above. Subtract it.
    #               2. scales are floating numbers, so convert output to float as well
    #               3. weight_scale has shape [oc, 1] while output has shape [batch_size, oc]
    oc = output.shape[1]
    assert weight_scale.shape == (oc, 1)

    # subtract input zero point per the hint
    # L(q_input, q_weight) - Q_offset
    output -= input_zero_point * weight.sum(dim=1)

    # scale the output
    weight_scale_reshaped = weight_scale.reshape(oc)
    output = output.float() * input_scale * weight_scale_reshaped / output_scale

    # Step 3: shift output by output_zero_point
    #         hint: one line of code
    output += output_zero_point
    ############### YOUR CODE ENDS HERE #################

    # Make sure all value lies in the bitwidth-bit range
    output = output.round().clamp(*get_quantized_range(feature_bitwidth)).to(torch.int8)
    return output


@torch.no_grad()
def linear_pseudo_quantize_model(model: nn.Module, bitwidth: int, skip_if_in: tuple[str]):
    """Pseudo quantizes the model in place with linear quantization of the Linear layers.

    Args:
        model (nn.Module): the model to quantize
        bitwidth (int): the target bitwidth
        skip_if_in (tuple[str]): a tuple of named modules to skip
    """
    for name, module in tqdm.tqdm(model.named_modules(), "running linear pseudo quantization"):
        if not isinstance(module, nn.Linear) or name in skip_if_in:
            continue
        weight = module.weight.data
        q_weight, scale, zero_point = linear_quantize_weight_per_channel(
            weight, bitwidth)
        module.weight.data = (
            scale * (q_weight.float() - zero_point)
        ).to(module.weight.dtype)
