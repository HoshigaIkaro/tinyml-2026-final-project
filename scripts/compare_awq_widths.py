"""Cross AWQ scale selection with weight rounding width on WikiText-2 windows 33–48.

Run from the project root with the pinned HF snapshots already in .cache/hub.
"""
import argparse
import csv
import gc
import json
import math
from pathlib import Path
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baseline import dataset_blocks
from smoothquant import smoothing_scales
from utils import apply_quantization, collect_calibration, perplexity, projection_groups


@torch.inference_mode()
def run(model_id, experiment):
    name = model_id.split("/")[-1]
    main = json.loads((ROOT / "results/full" / name / "protocol.json").read_text())
    hub = ROOT / ".cache/hub"
    path = hub / ("models--" + model_id.replace("/", "--")) / "snapshots" / main["revision"]
    data = hub / "datasets--Salesforce--wikitext/snapshots" / main["dataset_revision"] / "wikitext-2-raw-v1"
    tokenizer = AutoTokenizer.from_pretrained(path)
    blocks = dataset_blocks(tokenizer, data, 1024, {"train": 4, "validation": 4, "test": 48})
    test = blocks["test"][32:]
    assert len(test) == 16 and all(ids.shape == (1, 1024) for ids in test)

    def fresh():
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16,
                                                    attn_implementation="eager").to("mps").eval()

    model = fresh()
    calibration = collect_calibration(model, projection_groups(model), blocks["train"], 16)
    rows = []
    def measure(scales, width, act, split, **setting):
        candidate = fresh()
        if width:
            apply_quantization(projection_groups(candidate), scales, width, act)
        indices = enumerate(test, 33) if split == "test" else enumerate(blocks["validation"], 1)
        losses = []
        for index, block in indices:
            ppl, targets = perplexity(candidate, [block])
            losses.append(math.log(ppl))
            rows.append(dict(model=model_id, **setting, weight_group=width,
                             activation_group=act, window=index, targets=targets, nll_per_token=losses[-1]))
            if experiment == "smoothquant":
                rows[-1]["split"] = split
        result = math.exp(sum(losses) / len(losses))
        print(name, split, setting, width, act, round(result, 4), flush=True)
        del candidate
        gc.collect()
        return result

    if experiment == "smoothquant":
        scales = {a: smoothing_scales(projection_groups(model), calibration, a) for a in (.25, .5, .75)}
        del model, calibration
        for width in (128, 32):
            validation = {a: measure(s, width, 32, "validation", alpha=a) for a, s in scales.items()}
            best = min(validation, key=validation.get)
            for a in dict.fromkeys((.5, best)):
                measure(scales[a], width, 32, "test", alpha=a)
        folder = ROOT / "results/smoothquant_widths" / name
    else:
        del model
        scales = {}
        for width in (128, 32):
            # Replay the original L4 search decisions with the M4 calibration magnitudes.
            ratios = main["awq_ratios_by_weight_group"][str(width)]
            assert ratios.keys() == calibration.keys()
            scales[width] = {}
            for group, ratio in ratios.items():
                s = calibration[group].mean_abs.clamp_min(1e-4).pow(ratio)
                scales[width][group] = s / (s.min() * s.max()).sqrt()
        del calibration
        settings = [(None, None, None)] + [(None, w, 32) for w in (128, 32)]
        settings += [(s, w, a) for s in (128, 32) for w in (128, 32) for a in (None, 32)]
        for source, width, act in settings:
            measure(scales.get(source, {}), width, act, "test", scale_search_width=source)
        folder = ROOT / "results/awq_widths" / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "windows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    protocol = dict(model=model_id, revision=main["revision"], dataset_revision=main["dataset_revision"],
                    device=torch.backends.mps.get_name(), torch=torch.__version__, transformers=transformers.__version__,
                    dtype="float16", attention="eager", train_windows=[1, 4], test_windows=[33, 48],
                    context=1024, calibration_samples_per_window=16, search_exponents="results/full/" + name + "/protocol.json")
    if experiment == "smoothquant":
        del protocol["search_exponents"]
        protocol.update(validation_windows=[1, 4], alphas=[.25, .5, .75], fixed_alpha=.5)
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["awq", "smoothquant"], default="awq")
    args = parser.parse_args()
    for model_id in ("facebook/opt-1.3b", "meta-llama/Llama-3.2-1B"):
        run(model_id, args.experiment)
