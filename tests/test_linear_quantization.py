import torch
import matplotlib
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

from linear_quantization import (
    get_quantized_range,
    linear_quantize,
    linear_quantize_feature,
    linear_quantize_weight_per_channel,
    quantized_linear,
)

##############################################
# Linear Quantization Verification functions #
##############################################


def test_linear_quantize(
        test_tensor=torch.tensor([
            [0.0523,  0.6364, -0.0968, -0.0020,  0.1940],
            [0.7500,  0.5507,  0.6188, -0.1734,  0.4677],
            [-0.0669,  0.3836,  0.4297,  0.6267, -0.0695],
            [0.1536, -0.0038,  0.6075,  0.6817,  0.0601],
            [0.6446, -0.2500,  0.5376, -0.2226,  0.2333]]),
        quantized_test_tensor=torch.tensor([
            [-1,  1, -1, -1,  0],
            [1,  1,  1, -2,  0],
            [-1,  0,  0,  1, -1],
            [-1, -1,  1,  1, -1],
            [1, -2,  1, -2,  0]], dtype=torch.int8),
        real_min=-0.25, real_max=0.75, bitwidth=2, scale=1/3, zero_point=-1, visualize=False):
    def plot_matrix(tensor, ax, title, vmin: float = 0, vmax: float = 1, cmap=ListedColormap(['white'])):
        ax.imshow(tensor.cpu().numpy(), vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(title)
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        for i in range(tensor.shape[0]):
            for j in range(tensor.shape[1]):
                datum = tensor[i, j].item()
                if isinstance(datum, float):
                    text = ax.text(j, i, f'{datum:.2f}',
                                   ha="center", va="center", color="k")
                else:
                    text = ax.text(j, i, f'{datum}',
                                   ha="center", va="center", color="k")
    quantized_min, quantized_max = get_quantized_range(bitwidth)
    if visualize:
        fig, axes = plt.subplots(1, 3, figsize=(10, 32))
        plot_matrix(test_tensor, axes[0],
                    'original tensor', vmin=real_min, vmax=real_max)
    _quantized_test_tensor = linear_quantize(
        test_tensor, bitwidth=bitwidth, scale=scale, zero_point=zero_point)
    _reconstructed_test_tensor = scale * \
        (_quantized_test_tensor.float() - zero_point)
    print('* Test linear_quantize()')
    print(f'    target bitwidth: {bitwidth} bits')
    print(f'        scale: {scale}')
    print(f'        zero point: {zero_point}')
    assert _quantized_test_tensor.equal(quantized_test_tensor)
    print('* Test passed.')
    if visualize:
        plot_matrix(_quantized_test_tensor, axes[1], f'2-bit linear quantized tensor',  # type: ignore
                    vmin=quantized_min, vmax=quantized_max, cmap='tab20c')  # type: ignore
        plot_matrix(_reconstructed_test_tensor, axes[2], f'reconstructed tensor',  # type: ignore
                    vmin=real_min, vmax=real_max, cmap='tab20c')  # type: ignore
        fig.tight_layout()  # type: ignore
        plt.show()


def test_quantized_fc(
    input=torch.tensor([
        [0.6118, 0.7288, 0.8511, 0.2849, 0.8427, 0.7435, 0.4014, 0.2794],
        [0.3676, 0.2426, 0.1612, 0.7684, 0.6038, 0.0400, 0.2240, 0.4237],
        [0.6565, 0.6878, 0.4670, 0.3470, 0.2281, 0.8074, 0.0178, 0.3999],
        [0.1863, 0.3567, 0.6104, 0.0497, 0.0577, 0.2990, 0.6687, 0.8626]]),
    weight=torch.tensor([
        [1.2626e-01, -1.4752e-01,  8.1910e-02,  2.4982e-01, -1.0495e-01,
         -1.9227e-01, -1.8550e-01, -1.5700e-01],
        [2.7624e-01, -4.3835e-01,  5.1010e-02, -1.2020e-01, -2.0344e-01,
         1.0202e-01, -2.0799e-01,  2.4112e-01],
        [-3.8216e-01, -2.8047e-01,  8.5238e-02, -4.2504e-01, -2.0952e-01,
         3.2018e-01, -3.3619e-01,  2.0219e-01],
        [8.9233e-02, -1.0124e-01,  1.1467e-01,  2.0091e-01,  1.1438e-01,
         -4.2427e-01,  1.0178e-01, -3.0941e-04],
        [-1.8837e-02, -2.1256e-01, -4.5285e-01,  2.0949e-01, -3.8684e-01,
         -1.7100e-01, -4.5331e-01, -2.0433e-01],
        [-2.0038e-01, -5.3757e-02,  1.8997e-01, -3.6866e-01,  5.5484e-02,
         1.5643e-01, -2.3538e-01,  2.1103e-01],
        [-2.6875e-01,  2.4984e-01, -2.3514e-01,  2.5527e-01,  2.0322e-01,
         3.7675e-01,  6.1563e-02,  1.7201e-01],
        [3.3541e-01, -3.3555e-01, -4.3349e-01,  4.3043e-01, -2.0498e-01,
         -1.8366e-01, -9.1553e-02, -4.1168e-01]]),

        bitwidth=2, batch_size=4, in_channels=8, out_channels=8, visualize=False):

    def plot_matrix(tensor, ax, title, vmin: float = 0, vmax: float = 1, cmap=ListedColormap(['white'])):
        ax.imshow(tensor.cpu().numpy(), vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(title)
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        for i in range(tensor.shape[0]):
            for j in range(tensor.shape[1]):
                datum = tensor[i, j].item()
                if isinstance(datum, float):
                    text = ax.text(j, i, f'{datum:.2f}',
                                   ha="center", va="center", color="k")
                else:
                    text = ax.text(j, i, f'{datum}',
                                   ha="center", va="center", color="k")

    output = torch.nn.functional.linear(input, weight, bias=None)

    quantized_weight, weight_scale, weight_zero_point = \
        linear_quantize_weight_per_channel(weight, bitwidth)
    quantized_input, input_scale, input_zero_point = \
        linear_quantize_feature(input, bitwidth)
    quantized_output, output_scale, output_zero_point = \
        linear_quantize_feature(output, bitwidth)

    calc_quantized_output = quantized_linear(
        quantized_input, quantized_weight,
        bitwidth, bitwidth,
        input_zero_point, output_zero_point,
        input_scale, weight_scale, output_scale)

    reconstructed_weight = weight_scale * \
        (quantized_weight.float() - weight_zero_point)
    reconstructed_input = input_scale * \
        (quantized_input.float() - input_zero_point)
    reconstructed_calc_output = output_scale * \
        (calc_quantized_output.float() - output_zero_point)

    if visualize:
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        quantized_min, quantized_max = get_quantized_range(bitwidth)
        plot_matrix(weight, axes[0, 0], 'original weight', vmin=-0.5, vmax=0.5)
        plot_matrix(input.t(), axes[1, 0], 'original input', vmin=0, vmax=1)
        plot_matrix(output.t(), axes[2, 0],
                    'original output', vmin=-1.5, vmax=1.5)
        plot_matrix(quantized_weight, axes[0, 1], f'{bitwidth}-bit linear quantized weight',
                    vmin=quantized_min, vmax=quantized_max, cmap='tab20c')  # type: ignore
        plot_matrix(quantized_input.t(), axes[1, 1], f'{bitwidth}-bit linear quantized input',
                    vmin=quantized_min, vmax=quantized_max, cmap='tab20c')  # type: ignore
        plot_matrix(calc_quantized_output.t(), axes[2, 1], f'quantized output from quantized_linear()',
                    vmin=quantized_min, vmax=quantized_max, cmap='tab20c')  # type: ignore
        plot_matrix(reconstructed_weight, axes[0, 2], f'reconstructed weight',
                    vmin=-0.5, vmax=0.5, cmap='tab20c')  # type: ignore
        plot_matrix(reconstructed_input.t(), axes[1, 2], f'reconstructed input',
                    vmin=0, vmax=1, cmap='tab20c')  # type: ignore
        plot_matrix(reconstructed_calc_output.t(), axes[2, 2], f'reconstructed output',
                    vmin=-1.5, vmax=1.5, cmap='tab20c')  # type: ignore

    print('* Test quantized_fc()')
    print(f'    target bitwidth: {bitwidth} bits')
    print(f'      batch size: {batch_size}')
    print(f'      input channels: {in_channels}')
    print(f'      output channels: {out_channels}')
    # --- real correctness check ---------------------------------------------
    # Reference computed from the quantization equation (float-simulated):
    #   q_out = clamp(round((s_in * s_w / s_out) * (q_in - z_in) @ q_w^T) + z_out)
    _ref = (quantized_input.float() -
            input_zero_point) @ quantized_weight.float().t()
    _ref = _ref * (input_scale * weight_scale.flatten() / output_scale)
    _qmin, _qmax = get_quantized_range(bitwidth)
    _ref = (torch.round(_ref) + output_zero_point).clamp(_qmin, _qmax)
    _diff = (calc_quantized_output.float() - _ref).abs().max().item()
    assert _diff <= 1, (
        "quantized_linear() disagrees with the reference by "
        f"{_diff:.0f} quantization steps (max allowed: 1).\n"
        f"got:\n{calc_quantized_output}\nexpected:\n{_ref.to(torch.int8)}")
    print('* Test passed.')
    if visualize:
        fig.tight_layout()  # type: ignore
        plt.show()


if __name__ == "__main__":
    test_linear_quantize(visualize=True)
    test_quantized_fc(visualize=True)
