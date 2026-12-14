from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import (GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM,
                          OPTConfig, OPTForCausalLM)

from awq import search_scales, select_joint_scale
from baseline import design
from smoothquant import smoothing_scales
from utils import (Calibration, ProjectionGroup, apply_quantization, collect_calibration,
                   perplexity, projection_groups, pseudo_quantize_tensor)


def test_group_quantization():
    x = torch.tensor([[[0., 15., -30., 0.], [2., 2., 0., 0.]],
                      [[-5., -5., 1., 2.], [0., 0., -1., 14.]]])
    expected = x.clone()
    expected[1, 0, 2] = 7 * (2/15)
    torch.testing.assert_close(pseudo_quantize_tensor(x, 4, 2), expected)
    altered = x.clone()
    altered[0, 0, 0] = -100
    q = pseudo_quantize_tensor(altered, 4, 2)
    torch.testing.assert_close(q[1], expected[1])
    torch.testing.assert_close(q[0, 0, 2:], expected[0, 0, 2:])
    torch.testing.assert_close(pseudo_quantize_tensor(x[0], 4, -1),
                               pseudo_quantize_tensor(x[0], 4, 4))
    with pytest.raises(ValueError):
        pseudo_quantize_tensor(x, 4, 3)


def test_activation_clipping_only_changes_isolated_endpoints():
    x = torch.tensor([[-2., -2., 0., 5., 10.],
                      [-10., -5., 0., 2., 2.],
                      [-2., -2., 0., 10., 10.],
                      [0., 0., 0., 0., 0.]], dtype=torch.float32)
    gap = pseudo_quantize_tensor(x, 4, 5, clipping="gap")
    # The first row's bounds are [-2, 7.5] before aligning the grid to zero.
    step = 9.5 / 15
    torch.testing.assert_close(gap[0], torch.tensor([-3, -3, 0, 8, 12]) * step)
    torch.testing.assert_close(gap[1], -gap[0].flip(0))
    torch.testing.assert_close(gap[2:], pseudo_quantize_tensor(x[2:], 4, 5))
    fixed_input = torch.tensor([[-1., -1., 0., 5., 10.]])
    fixed = pseudo_quantize_tensor(fixed_input, 4, 5, clipping="fixed")
    torch.testing.assert_close(fixed[0], torch.tensor([-1, -1, 0, 8, 14]) * (9.9 / 15))
    torch.testing.assert_close(pseudo_quantize_tensor(x, 4, 1, clipping="gap"),
                               pseudo_quantize_tensor(x, 4, 1))


def test_joint_scale_search_scores_both_quantized_operands():
    layer = nn.Linear(4, 2, bias=False)
    weights = torch.tensor([[1., 1., 1., 1.], [-1., 1., 1., 1.]])
    with torch.no_grad():
        layer.weight.copy_(weights)
    x = torch.tensor([[1., 1., 1., 0.], [100., 1., 1., 0.]])
    stats = Calibration(x.abs().amax(0), x.abs().mean(0), x)
    group = ProjectionGroup("linear", None, (layer,))
    awq = torch.ones(4)
    smoothquant = torch.tensor([4., 1., 1., 1.])
    scale, name = select_joint_scale(group, stats, 4, 4, awq, smoothquant)
    assert name == "smoothquant"
    torch.testing.assert_close(scale, smoothquant)
    torch.testing.assert_close(layer.weight, weights)


def tiny(arch):
    common = dict(vocab_size=60, hidden_size=16, num_hidden_layers=1,
                  num_attention_heads=4, intermediate_size=32, max_position_embeddings=64)
    if arch == "llama":
        return LlamaForCausalLM(LlamaConfig(**common, num_key_value_heads=2, tie_word_embeddings=True))
    if arch == "opt":
        return OPTForCausalLM(OPTConfig(**common, ffn_dim=32, word_embed_proj_dim=16))
    return GPTNeoXForCausalLM(GPTNeoXConfig(**common, rotary_pct=0.5))


@pytest.mark.parametrize("arch", ["llama", "opt", "gpt_neox"])
@pytest.mark.parametrize("method", ["awq", "smoothquant"])
@torch.inference_mode()
def test_decoder_paths(arch, method):
    torch.manual_seed(17)
    model = tiny(arch).eval()
    ids = torch.randint(0, 60, (1, 13))
    groups = projection_groups(model)
    assert len(groups) == 4
    logits = model(ids).logits.clone()
    # Independently record one projection's raw inputs during calibration.
    raw = []
    handle = groups[0].linears[0].register_forward_pre_hook(
        lambda m, a: raw.append(a[0].detach().reshape(-1, 16).clone()))
    calibration = collect_calibration(model, groups, [ids[:, :7], ids[:, 7:]], tokens_per_block=7)
    handle.remove()
    x = torch.cat(raw)
    c = calibration[groups[0].name]
    torch.testing.assert_close(c.peak, x.abs().amax(0))
    torch.testing.assert_close(c.mean_abs, x.abs().mean(0))
    torch.testing.assert_close(c.samples, x)
    if method == "awq":
        scales = {g.name: search_scales(g, calibration[g.name], 4, [.25, .5])[0] for g in groups}
    else:
        scales = smoothing_scales(groups, calibration, .5)
    torch.testing.assert_close(model(ids).logits, logits, rtol=0, atol=0)
    assert len(scales) == (4 if method == "awq" else 2)
    assert any(not torch.allclose(v, torch.ones_like(v)) for v in scales.values())
    apply_quantization(groups, scales, None, None)
    torch.testing.assert_close(model(ids).logits, logits, atol=1e-5, rtol=1e-4)
    head = model.get_output_embeddings().weight.clone()
    inputs = []
    capture = lambda m, a: inputs.append(a[0].clone())
    handle = groups[0].linears[0].register_forward_pre_hook(capture)
    model(ids)
    handle.remove()
    apply_quantization(groups, {}, 4, 4)
    handle = groups[0].linears[0].register_forward_pre_hook(capture)
    out = model(ids).logits
    handle.remove()
    torch.testing.assert_close(inputs[1], pseudo_quantize_tensor(inputs[0], 4, 4))
    assert not torch.equal(inputs[0], inputs[1])
    assert torch.isfinite(out).all() and not torch.allclose(out, logits)
    assert torch.equal(model.get_output_embeddings().weight, head)


def test_perplexity_weights_each_target():
    class Predictor(nn.Module):
        device = "cpu"

        def forward(self, ids, use_cache):
            probabilities = torch.tensor([.25, .75]).log().expand(*ids.shape, 2)
            return SimpleNamespace(logits=probabilities)

    ppl, count = perplexity(Predictor(), [torch.tensor([[0, 1, 1]]), torch.tensor([[1, 0]])])
    assert count == 3
    assert ppl == pytest.approx((.75**2 * .25)**(-1/3))
    with pytest.raises(ValueError):
        perplexity(Predictor(), [])


def test_awq_candidates_keep_original_weights_and_select_lowest_error():
    torch.manual_seed(31)
    layer = nn.Linear(8, 6, bias=False)
    group = ProjectionGroup("test", None, (layer,))
    x = torch.randn(12, 8) * torch.arange(1, 9)
    stats = Calibration(x.abs().amax(0), x.abs().mean(0), x)
    original = layer.weight.detach().clone()
    candidates = [0., .25, .5, .75, 1.]
    s, ratio = search_scales(group, stats, 4, candidates)
    actual = []
    for r in candidates:
        v = stats.mean_abs.pow(r)
        v /= (v.max() * v.min()).sqrt()
        w = pseudo_quantize_tensor(original * v, 4, 4)
        actual.append(((x/v @ w.T) - (x @ original.T)).square().mean().item())
    assert ratio == candidates[actual.index(min(actual))]
    torch.testing.assert_close(layer.weight, original)


def test_sweep_changes_one_group_axis_at_a_time():
    anchor, sweep = design([128, 64, 32], [.5, .25, .75])
    assert anchor[0].method == "fp16"
    assert {(s.weight_group, s.activation_group) for s in sweep
            if s.method == "plain" and s.activation_group} == {
                (128, 128), (128, 64), (128, 32), (64, 128), (32, 128)}


def test_runner_writes_matched_scores_and_resumes(tmp_path, monkeypatch):
    import csv
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    import baseline

    model_dir, data = tmp_path / "tiny-llama", tmp_path / "data"
    tiny("llama").save_pretrained(model_dir)
    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "a": 1, "b": 2, "c": 3}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>").save_pretrained(model_dir)
    data.mkdir()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    for split in ("train", "validation", "test"):
        repeats = 200 if split == "test" else 20
        pq.write_table(pa.table({"text": ["a b c " * repeats]}), data / f"{split}-000.parquet")
    args = SimpleNamespace(groups=[4, 2], alphas=[.5, .25], ratios=[0., .5],
                           length=8, calibration_blocks=1, validation_blocks=1, test_blocks=2,
                           sample_tokens=4, output=tmp_path / "out", resume=True, offline=True,
                           sweep_scaled_groups=True)
    baseline.run_model(str(model_dir), args, "cpu", data)
    folder = args.output / model_dir.name
    result = folder / "results.csv"
    protocol = folder / "protocol.json"
    before = result.read_bytes()
    with result.open() as file:
        rows = list(csv.DictReader(file))
    reference = {r["split"]: float(r["ppl"]) for r in rows if r["method"] == "fp16"}
    assert {r["targets"] for r in rows if r["split"] == "test"} == {"14"}
    assert all(float(r["delta_ppl"]) == pytest.approx(float(r["ppl"]) - reference[r["split"]]) for r in rows)
    meta = json.loads(protocol.read_text())
    assert meta["complete"] and set(meta["validation_selected"]) == {"plain", "awq", "smoothquant"}
    assert set(meta["awq_ratios_by_weight_group"]) == {"4", "2"}
    for name, selected in meta["validation_selected"].items():
        assert any(r["split"] == "test" and r["method"] == name and
                   int(r["activation_group"] or 0) == selected["activation_group"] and
                   int(r["weight_group"] or 0) == selected["weight_group"] and
                   r["alpha"] == (str(selected["alpha"]) if selected["alpha"] is not None else "")
                   for r in rows)
    baseline.run_model(str(model_dir), args, "cpu", data)
    assert result.read_bytes() == before
    # Interrupt after a subset of rows, then reproduce the uninterrupted file.
    protocol.write_text(json.dumps(dict(meta, complete=False)))
    with result.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows[:4])
    baseline.run_model(str(model_dir), args, "cpu", data)
    assert result.read_bytes() == before


    args.follow_up_ablation = True
    args.output = tmp_path / "ablations"
    args.alphas = [.5]
    baseline.run_model(str(model_dir), args, "cpu", data)
    folder = args.output / model_dir.name
    meta = json.loads((folder / "protocol.json").read_text())
    assert meta["experiment"] == "paired_ablation" and meta["test_block_offset"] == 2
    assert meta["blocks"] == {"train": [8], "test": [8, 8]}
    with (folder / "results.csv").open() as file:
        extra = list(csv.DictReader(file))
    assert len(extra) == 9 and {r["split"] for r in extra} == {"test"}
    assert {(r["weight_group"], r["activation_group"]) for r in extra if r["method"] == "plain"} == {
        ("4", ""), ("", "2"), ("4", "2"), ("2", "2")}
    for method in ("awq", "smoothquant"):
        assert {r["weight_group"] for r in extra if r["method"] == method} == {"2", "4"}
    test_ids = baseline.dataset_blocks(PreTrainedTokenizerFast.from_pretrained(model_dir),
                                       data, 8, {"test": 4})["test"]
    reference_model = baseline.AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, attn_implementation="eager").eval()
    expected, count = perplexity(reference_model, test_ids[2:])
    assert float(extra[0]["ppl"]) == pytest.approx(expected)
    assert all(int(r["targets"]) == count for r in extra)

    args.follow_up_ablation = False
    args.activation_clipping_experiment = True
    args.output = tmp_path / "clipping"
    baseline.run_model(str(model_dir), args, "cpu", data)
    folder = args.output / model_dir.name
    meta = json.loads((folder / "protocol.json").read_text())
    assert meta["complete"] and meta["experiment"] == "activation_clipping"
    assert meta["test_block_offset"] == 48
    with (folder / "results.csv").open() as file:
        clipped = list(csv.DictReader(file))
    expected = {(split, method, str(width)) for split in ("validation", "test")
                for method in ("plain", "fixed_clip", "gap_clip", "awq", "smoothquant")
                for width in (2, 4)}
    assert {(r["split"], r["method"], r["activation_group"]) for r in clipped
            if r["method"] != "fp16"} == expected
    assert len(clipped) == 22
    assert {r["weight_group"] for r in clipped if r["method"] != "fp16"} == {"4"}
    test_ids = baseline.dataset_blocks(PreTrainedTokenizerFast.from_pretrained(model_dir),
                                       data, 8, {"test": 50})["test"]
    expected_ppl, count = perplexity(reference_model, test_ids[48:])
    assert float(clipped[1]["ppl"]) == pytest.approx(expected_ppl)
    assert all(int(r["targets"]) == count for r in clipped if r["split"] == "test")

    args.activation_clipping_experiment = False
    args.joint_scale_experiment = True
    args.output = tmp_path / "joint"
    baseline.run_model(str(model_dir), args, "cpu", data)
    folder = args.output / model_dir.name
    joint = json.loads((folder / "protocol.json").read_text())
    assert joint["complete"] and joint["experiment"] == "joint_scale"
    assert joint["test_block_offset"] == 64
    assert set(joint["joint_scale_choices"]) == {"2", "4"}
    assert all(len(choices) == 4 for choices in joint["joint_scale_choices"].values())
    with (folder / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 18
    assert {r["activation_group"] for r in rows if r["method"] == "joint_scale"} == {"2", "4"}
    assert {r["targets"] for r in rows if r["split"] == "test"} == {"14"}


def test_colab_sweeps_all_methods_at_matched_sizes():
    _, sweep = design([128, 64, 32], [.5, .25, .75], sweep_scaled_groups=True)
    expected = {(128, 128), (128, 64), (128, 32), (64, 128), (32, 128)}
    for method in ("plain", "awq", "smoothquant"):
        assert {(s.weight_group, s.activation_group) for s in sweep
                if s.method == method and s.activation_group} == expected
