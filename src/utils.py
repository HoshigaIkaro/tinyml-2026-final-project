import tqdm
import torch
from torch import nn
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from datasets import load_dataset
import time
from contextlib import contextmanager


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
    """Returns the model's perplexity and size in bits

    Args:
        model (nn.Module): the model
        tokenizer (PreTrainedTokenizerBase): the tokenizer to use
        bitwidth (int): the bitwidth of the parameters
        group_size (int, optional): the size of each group. Defaults to -1.
    """
    model_perplexity = evaluate(model, tokenizer)
    model_size = get_model_size(model, data_width=bitwidth, group_size=group_size)
    return model_perplexity, model_size


def get_model_size(model: nn.Module, data_width: int = 16, group_size: int = -1) -> float:
    """ returns the model size in terms of bits.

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