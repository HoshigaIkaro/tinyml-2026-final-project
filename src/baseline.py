"""Run the matched FP16, W4A16, and W4A4 WikiText-2 experiment."""
import argparse
import csv
import gc
import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import transformers
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download

from awq import search_scales, select_joint_scale
from smoothquant import smoothing_scales
from utils import apply_quantization, collect_calibration, perplexity, projection_groups

MODELS = ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B", "facebook/opt-1.3b",
          "facebook/opt-2.7b"]
CLIPPING_MODES = {"fixed_clip": "fixed", "gap_clip": "gap"}


@dataclass(frozen=True)
class Setting:
    method: str
    weight_group: int | None = None
    activation_group: int | None = None
    alpha: float | None = None


def design(groups, alphas, sweep_scaled_groups=False):
    ref = groups[0]
    anchor = [Setting("fp16"), Setting("plain", -1), Setting("plain", ref),
              Setting("awq", ref)]
    for name in ("plain", "awq", "smoothquant"):
        anchor.append(Setting(name, ref, ref, alphas[0] if name == "smoothquant" else None))
    sweep = list(anchor)
    for group in groups[1:]:
        sweep.extend([Setting("plain", group), Setting("plain", group, ref),
                      Setting("plain", ref, group)])
        if sweep_scaled_groups:
            for method in ("awq", "smoothquant"):
                strength = alphas[0] if method == "smoothquant" else None
                sweep.extend([Setting(method, group, ref, strength),
                              Setting(method, ref, group, strength)])
    sweep.extend(Setting("smoothquant", ref, ref, a) for a in alphas[1:])
    return anchor, list(dict.fromkeys(sweep))


def ablation_settings(wide, narrow, alpha):
    # The first four settings form a 2x2 comparison of weight and activation rounding.
    settings = [Setting("fp16"), Setting("plain", wide), Setting("plain", None, narrow)]
    for method in ("plain", "awq", "smoothquant"):
        strength = alpha if method == "smoothquant" else None
        for width in (wide, narrow):
            settings.append(Setting(method, width, narrow, strength))
    return settings


def matched_w4a4_settings(weight_width, activation_widths, alpha, methods):
    settings = [Setting("fp16")]
    for width in activation_widths:
        for method in methods:
            settings.append(Setting(method, weight_width, width,
                                    alpha if method == "smoothquant" else None))
    return settings


def dataset_blocks(tokenizer, dataset_path, length, limits):
    blocks = {}
    for split, limit in limits.items():
        shards = sorted(dataset_path.glob(f"{split}-*.parquet"))
        dataset = load_dataset("parquet", data_files={split: [str(p) for p in shards]}, split=split)
        # Grow a text prefix until it covers the requested tokens. Include a buffer
        # beyond the last used token so a truncated final word cannot change it.
        wanted = limit * length
        records = min(256, len(dataset))
        while True:
            text = "\n\n".join(dataset[:records]["text"])
            ids = tokenizer(text, return_tensors="pt", verbose=False).input_ids
            if ids.size(1) >= wanted + length or records == len(dataset):
                break
            records = min(2 * records, len(dataset))
        ids = ids[:, :wanted]
        blocks[split] = [b for b in ids.split(length, dim=1) if b.shape[1] >= 2]
    return blocks


@torch.inference_mode()
def run_model(name, args, device, dataset_path):
    ablation = getattr(args, "follow_up_ablation", False)
    clipping = getattr(args, "activation_clipping_experiment", False)
    joint = getattr(args, "joint_scale_experiment", False)
    if Path(name).is_dir():
        path = Path(name).resolve()
    else:
        # OPT is published in PyTorch bin format; the other checkpoints have safetensors.
        patterns = ["*.json", "*.txt", "*.safetensors"]
        if name.startswith("facebook/opt-"):
            patterns.append("pytorch_model.bin")
        path = Path(snapshot_download(name, revision=getattr(args, "revision", None),
                                      allow_patterns=patterns, local_files_only=args.offline))
    tokenizer = AutoTokenizer.from_pretrained(path)
    limits = {"train": args.calibration_blocks, "test": args.test_blocks}
    offset = 64 if joint else 48 if clipping else args.test_blocks if ablation else 0
    limits["test"] += offset
    if not ablation:
        limits["validation"] = args.validation_blocks
    blocks = dataset_blocks(tokenizer, dataset_path, args.length, limits)
    if offset:
        blocks["test"] = blocks["test"][offset:]
        if len(blocks["test"]) != args.test_blocks or any(b.size(1) != args.length for b in blocks["test"]):
            raise ValueError("Not enough tokens for the requested test windows")
    if (clipping or joint) and (len(blocks["validation"]) != args.validation_blocks
                     or any(b.size(1) != args.length for b in blocks["validation"])):
        raise ValueError("Not enough tokens for the requested validation windows")

    def load_model():
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16,
                                                    attn_implementation="eager").to(device).eval()

    anchor, sweep = design(args.groups, args.alphas, getattr(args, "sweep_scaled_groups", False))
    if ablation:
        sweep = ablation_settings(args.groups[0], args.groups[-1], args.alphas[0])
    if clipping:
        sweep = matched_w4a4_settings(args.groups[0], args.groups, args.alphas[0],
                                      ("plain", *CLIPPING_MODES, "awq", "smoothquant"))
    if joint:
        sweep = matched_w4a4_settings(args.groups[0], args.groups, args.alphas[0],
                                      ("plain", "awq", "smoothquant", "joint_scale"))
    directory = args.output / name.split("/")[-1]
    directory.mkdir(parents=True, exist_ok=True)
    csv_path, protocol_path = directory / "results.csv", directory / "protocol.json"
    options = {k: v for k, v in vars(args).items()
               if k not in ("output", "models", "offline", "resume", "device")}
    if not options.get("sweep_scaled_groups"):
        options.pop("sweep_scaled_groups", None)
    for key in ("follow_up_ablation", "activation_clipping_experiment", "joint_scale_experiment",
                "revision", "dataset_revision"):
        if not options.get(key):
            options.pop(key, None)
    gpu = torch.cuda.get_device_name() if str(device).startswith("cuda") else None
    protocol = dict(model=name, revision=path.name, dtype="float16", device=str(device), gpu=gpu,
                    platform=platform.platform(), torch=torch.__version__, transformers=transformers.__version__,
                    options=options, dataset="Salesforce/wikitext/wikitext-2-raw-v1",
                    dataset_revision=dataset_path.parent.name,
                    blocks={s: [b.shape[1] for b in bs] for s, bs in blocks.items()})
    if ablation:
        protocol.update(experiment="paired_ablation", test_block_offset=args.test_blocks)
    if clipping:
        protocol.update(experiment="activation_clipping", test_block_offset=offset,
                        activation_clipping=dict(fixed_ratio=0.9, gap_steps=2, gap_fraction=0.5))
    if joint:
        protocol.update(experiment="joint_scale", test_block_offset=offset)
    rows, scores, baseline = [], {}, {}
    if args.resume and protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
        if any(previous.get(k) != v for k, v in protocol.items()):
            raise ValueError(f"Protocol differs from {protocol_path}; use a different output directory")
        if previous.get("complete") and csv_path.exists():
            print(f"{name}: completed results already in {directory}", flush=True)
            return
        if csv_path.exists():
            with csv_path.open() as file:
                rows = list(csv.DictReader(file))
            for row in rows:
                setting = Setting(row["method"], int(row["weight_group"]) if row["weight_group"] else None,
                                  int(row["activation_group"]) if row["activation_group"] else None,
                                  float(row["alpha"]) if row["alpha"] else None)
                scores[setting, row["split"]] = float(row["ppl"])
                if setting.method == "fp16":
                    baseline[row["split"]] = float(row["ppl"])

    def save_rows():
        tmp = csv_path.with_suffix(".tmp")
        with tmp.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, csv_path)

    def save_protocol(**updates):
        protocol.update(updates)
        tmp = protocol_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(protocol, indent=2) + "\n")
        os.replace(tmp, protocol_path)

    # Clear a previous run's rows before publishing the new protocol.
    if not rows and csv_path.exists():
        csv_path.unlink()
    save_protocol(complete=False)
    model = load_model()
    groups = projection_groups(model)
    calibration = collect_calibration(model, groups, blocks["train"], args.sample_tokens)
    print(f"{name}: calibrated {len(groups)} projection groups", flush=True)
    scales, ratios_by_width = {}, {}
    for width in dict.fromkeys(s.weight_group for s in sweep if s.method == "awq"):
        awq, ratios = {}, {}
        for group in groups:
            awq[group.name], ratios[group.name] = search_scales(
                group, calibration[group.name], width, args.ratios)
        scales["awq", width] = awq
        ratios_by_width[width] = ratios
    for alpha in args.alphas:
        scales["smoothquant", alpha] = smoothing_scales(groups, calibration, alpha)
    if joint:
        weight_group = args.groups[0]
        awq = scales["awq", weight_group]
        smoothquant = scales["smoothquant", args.alphas[0]]
        choices = {}
        for width in args.groups:
            selected = {}
            choices[width] = {}
            for group in groups:
                scale, choice = select_joint_scale(group, calibration[group.name],
                                                   weight_group, width, awq[group.name],
                                                   smoothquant.get(group.name))
                if scale is not None:
                    selected[group.name] = scale
                choices[width][group.name] = choice
            scales["joint_scale", width] = selected
        save_protocol(joint_scale_choices=choices)
    del groups, model, calibration
    # The loop variable still references the final projection group.
    del group
    save_protocol(awq_ratios=ratios_by_width[args.groups[0]])
    if len(ratios_by_width) > 1:
        save_protocol(awq_ratios_by_weight_group=ratios_by_width)

    def measure(setting, splits):
        splits = [split for split in splits if (setting, split) not in scores]
        if not splits:
            return
        model = load_model()
        scale_keys = {"smoothquant": setting.alpha, "joint_scale": setting.activation_group}
        key = (setting.method, scale_keys.get(setting.method, setting.weight_group))
        if setting.method != "fp16":
            selected_scales = {} if setting.method in ("plain", *CLIPPING_MODES) else scales[key]
            apply_quantization(projection_groups(model), selected_scales,
                               setting.weight_group, setting.activation_group,
                               activation_clipping=CLIPPING_MODES.get(setting.method))
        for split in splits:
            ppl, targets = perplexity(model, blocks[split])
            if setting.method == "fp16":
                baseline[split] = ppl
            scores[setting, split] = ppl
            row = dict(model=name, revision=path.name, split=split, **asdict(setting),
                       ppl=ppl, delta_ppl=ppl-baseline[split], targets=targets)
            print(f"{name} {split} {setting}: {ppl:.4f}", flush=True)
            rows.append(row)
            save_rows()
        del model
        gc.collect()

    if ablation:
        for setting in sweep:
            measure(setting, ("test",))
        save_protocol(complete=True)
        return

    if clipping or joint:
        for setting in sweep:
            measure(setting, ("validation", "test"))
        save_protocol(complete=True)
        return

    for setting in sweep:
        measure(setting, ("validation", "test") if setting in anchor else ("validation",))
    selected = {}
    for method in ("plain", "awq", "smoothquant"):
        candidates = [s for s in sweep if s.method == method and s.activation_group is not None]
        best = min(candidates, key=lambda s: scores[s, "validation"])
        selected[method] = asdict(best)
        if (best, "test") not in scores:
            measure(best, ("test",))
    save_protocol(validation_selected=selected, complete=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--groups", type=int, nargs="+", default=[128, 64, 32],
                        help="First size is the reference; vary one axis at a time")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.25, 0.75])
    parser.add_argument("--ratios", type=float, nargs="+", default=[0., 0.5, 1.])
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--calibration-blocks", type=int, default=4)
    parser.add_argument("--sample-tokens", type=int, default=16)
    parser.add_argument("--validation-blocks", type=int, default=4)
    parser.add_argument("--test-blocks", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--sweep-scaled-groups", action="store_true",
                        help="Also vary each group width for AWQ and SmoothQuant")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--follow-up-ablation", action="store_true",
                        help="Score fixed operand and width controls on the next set of test windows")
    experiment.add_argument("--activation-clipping-experiment", action="store_true",
                            help="Compare clipping and rescaling controls starting at test window 49")
    experiment.add_argument("--joint-scale-experiment", action="store_true",
                            help="Compare joint scale selection and scaling controls starting at test window 65")
    parser.add_argument("--revision", help="Checkpoint revision")
    parser.add_argument("--dataset-revision", help="WikiText-2 revision")
    parser.add_argument("--resume", action="store_true", help="Reuse matching rows from an interrupted run")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if (args.length < 2 or min(args.calibration_blocks, args.validation_blocks,
                               args.test_blocks, args.sample_tokens, *args.groups) < 1 or
            any(not 0 <= a <= 1 for a in args.alphas + args.ratios)):
        parser.error("Invalid window, group, or scale parameter")
    if args.follow_up_ablation and (len(args.groups) != 2 or args.groups[0] <= args.groups[1] or len(args.alphas) != 1):
        parser.error("Follow-up expects two decreasing widths and one fixed alpha")
    torch.manual_seed(42)
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    data = Path(snapshot_download("Salesforce/wikitext", repo_type="dataset", revision=args.dataset_revision,
                                  allow_patterns=["wikitext-2-raw-v1/*.parquet"],
                                  local_files_only=args.offline)) / "wikitext-2-raw-v1"
    for model in args.models:
        run_model(model, args, device, data)


if __name__ == "__main__":
    main()
