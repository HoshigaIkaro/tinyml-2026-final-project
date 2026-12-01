import tqdm
import torch
from torch import nn
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from datasets import load_dataset
import time
from functools import partial
from contextlib import contextmanager

type InputFeatures = dict[str, list[torch.Tensor]]


def evaluate(model: nn.Module, tokenizer: PreTrainedTokenizerBase) -> float:
    """Evaluate the model using the provided tokenizer and the WikiText-2 dataset.

    model (nn.Module): the model to evaluate
    tokenizer (PreTrainedTokenizerBase): the tokenizer to use

    returns the perplexity of the model.
    """
    testenc = load_dataset('Salesforce/wikitext',
                           'wikitext-2-raw-v1', split='test')
    testenc = tokenizer("\n\n".join(testenc['text']), return_tensors='pt')

    testenc = testenc.input_ids.to(model.device)
    nsamples = 40
    model = model.eval()

    nlls = []
    for i in tqdm.tqdm(range(nsamples), desc="evaluating..."):
        batch = testenc[:, (i * 2048):((i + 1) * 2048)].to(model.device)
        with torch.no_grad():
            lm_logits = model(batch).logits
        shift_logits = lm_logits[:, :-1, :].contiguous().float()
        shift_labels = testenc[:, (i * 2048):((i + 1) * 2048)][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * 2048
        nlls.append(neg_log_likelihood)

    return torch.exp(torch.stack(nlls).sum() / (nsamples * 2048)).item()


def get_model_perplexity_and_size(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    bitwidth: int,
    group_size: int = -1
) -> tuple[float, float]:
    """Returns the model's perplexity and parameter size in bits

    Args:
        model (nn.Module): the model
        tokenizer (PreTrainedTokenizerBase): the tokenizer to use
        bitwidth (int): the bitwidth of the parameters
        group_size (int, optional): the size of each group. Defaults to -1.
    """
    model_perplexity = evaluate(model, tokenizer)
    model_size = get_model_size(
        model, data_width=bitwidth, group_size=group_size)
    return model_perplexity, model_size


def get_model_size(model: nn.Module, data_width: int = 16, group_size: int = -1) -> float:
    """ returns the model size in terms of bits required for the parameters.

    model (nn.Module): the model to evaluate
    data_width (int): the data width in bits
    group_size (int): the group size in bits
    """
    bits_per_element: float = data_width
    if group_size != -1:
        bits_per_element += (16 + 4) / group_size

    num_elements = 0
    for param in model.parameters():
        num_elements += param.numel()
    return num_elements * bits_per_element


Byte = 8
KiB = 1024 * Byte
MiB = 1024 * KiB
GiB = 1024 * MiB


def check_fast_correct(model_path: str) -> bool:
    """ Returns whether the model's slow and fast tokenizers are the same
    for the wikitext dataset.
    """
    slow = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    fast = AutoTokenizer.from_pretrained(model_path, use_fast=True)

    testenc = load_dataset('Salesforce/wikitext',
                           'wikitext-2-raw-v1', split='test')
    text = "\n\n".join(testenc['text'])
    same = slow(text).input_ids == fast(text).input_ids
    print(same)
    # both should start with 2
    print(slow(text).input_ids[:5], fast(text).input_ids[:5])
    return same


def pseudo_quantize_tensor(
    w: torch.Tensor,
    n_bit: int = 4,
    q_group_size: int = -1
) -> torch.Tensor:
    """Pseudo quantizes the tensor, preserving the original and returning a new tensor.

    Args:
        w (torch.Tensor): the tensor to quantize
        n_bit (int, optional): the target bitwidth. Defaults to 4.
        q_group_size (int, optional): the quantization group size. Defaults to -1.
    """
    org_w_shape = w.shape
    if q_group_size > 0:
        assert org_w_shape[-1] % q_group_size == 0
        w = w.reshape(-1, q_group_size)

    assert w.dim() == 2

    # Calculate the maximum (\alpha) and minimum values (\beta) in the tensor.
    max_val = w.amax(dim=1, keepdim=True)
    assert max_val.dim() == 2 and max_val.size(
        0) == w.size(0) and max_val.size(1) == 1
    min_val = w.amin(dim=1, keepdim=True)
    assert min_val.dim() == 2 and min_val.size(
        0) == w.size(0) and min_val.size(1) == 1

    # Calculate the scale factor and zero point.  (Formula 1 & 2)
    max_int = 2 ** n_bit - 1
    scales = (max_val - min_val).clamp(min=1e-5) / max_int
    assert scales.shape == max_val.shape
    zeros = (-torch.round(min_val / scales)).clamp_(0, max_int)
    assert scales.shape == min_val.shape

    assert torch.isnan(scales).sum() == 0
    assert torch.isnan(w).sum() == 0

    # Quantize W: Map values in the range [\beta, \alpha] to lie within [0, 2^b - 1] (Formula 3)
    w = torch.clamp(torch.round(w / scales) + zeros, 0, max_int)
    assert w.dim() == 2 and w.size(0) == scales.size(0) and w.size(1) == q_group_size

    # Dequantize W (pseudo quantization, the inverse transformation of Formula 3)
    w = (w - zeros) * scales
    assert w.dim() == 2 and w.size(0) == scales.size(0) and w.size(1) == q_group_size

    assert torch.isnan(w).sum() == 0

    w = w.reshape(org_w_shape)
    return w


def get_calib_dataset(
    tokenizer: PreTrainedTokenizerBase,
    n_samples: int = 256,
    block_size: int = 512
) -> list[torch.Tensor]:
    dataset = load_dataset("mit-han-lab/pile-val-backup", split="validation")
    dataset = dataset.shuffle(seed=42)
    samples = []
    n_run = 0
    for data in dataset:
        line = data["text"]  # type: ignore
        line = line.strip()
        line_encoded = tokenizer.encode(line)
        if len(line_encoded) > block_size:
            continue
        sample = torch.tensor([line_encoded])
        if sample.numel() == 0:
            continue
        samples.append(sample)
        n_run += 1
        if n_run == n_samples:
            break

    # now concatenate all samples and split according to block size
    cat_samples = torch.cat(samples, dim=1)
    n_split = cat_samples.shape[1] // block_size
    print(f" * Split into {n_split} blocks")
    return [cat_samples[:, i*block_size:(i+1)*block_size] for i in range(n_split)]


@torch.no_grad()
def get_calib_feat_mean(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase
) -> dict[str, list[torch.Tensor]]:
    input_dict = dict()

    def stat_input_mean_hook(m, x, y, name):
        if isinstance(x, tuple):
            x = x[0]
        x_max = x.view(-1, x.shape[-1]).abs().mean(dim=0).cpu().detach()
        if name not in input_dict:
            input_dict[name] = [x_max]
        else:
            input_dict[name] += [x_max]

    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            hooks.append(
                m.register_forward_hook(
                    partial(stat_input_mean_hook, name=name)))

    print("Collecting activation scales...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = get_calib_dataset(tokenizer)
    pbar = tqdm.tqdm(samples)
    for input_ids in pbar:
        input_ids = input_ids.to(device)
        model(input_ids)

    for hook in hooks:
        hook.remove()
    return input_dict


@torch.no_grad()
def get_calib_feat_max(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase
) -> dict[str, list[torch.Tensor]]:
    input_dict = dict()

    def stat_input_max_hook(m, x, y, name):
        if isinstance(x, tuple):
            x = x[0]
        x_max = x.view(-1, x.shape[-1]).abs().amax(dim=0).cpu().detach()
        if name not in input_dict:
            input_dict[name] = [x_max]
        else:
            input_dict[name] += [x_max]

    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            hooks.append(
                m.register_forward_hook(
                    partial(stat_input_max_hook, name=name)))

    print("Collecting activation scales...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = get_calib_dataset(tokenizer)
    pbar = tqdm.tqdm(samples)
    for input_ids in pbar:
        input_ids = input_ids.to(device)
        model(input_ids)

    for hook in hooks:
        hook.remove()
    return input_dict


@contextmanager
def timer(label):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    mem = torch.cuda.max_memory_allocated() / GiB if torch.cuda.is_available() else 0
    print(f"[time] {label}: {dt:.1f}s  (peak VRAM {mem:.2f} GiB)")
