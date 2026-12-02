"""Render matched PPLs, validation ablations, selected settings, and a gap figure."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_runs(root):
    runs = []
    for meta_path in sorted(root.glob("*/protocol.json")):
        meta = json.loads(meta_path.read_text())
        if not meta["complete"]:
            continue
        with meta_path.with_name("results.csv").open() as file:
            rows = list(csv.DictReader(file))
        runs.append((meta, rows))
    if not runs:
        raise ValueError(f"No completed runs in {root}")
    settings = runs[0][0]["options"]
    if any(meta["options"] != settings for meta, _ in runs):
        raise ValueError("Report tables require matching protocols")
    return runs, settings


def get_row(rows, split, method, w=None, a=None, alpha=None):
    fields = ["split", "method", "weight_group", "activation_group", "alpha"]
    values = ["" if v is None else str(v) for v in (split, method, w, a, alpha)]
    matches = [r for r in rows if [r[k] for k in fields] == values]
    if len(matches) != 1:
        raise ValueError(f"Expected a single result for {values}")
    return matches[0]


def table(headers, rows, caption, label=None):
    lines = [r"\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4pt}", r"\caption{" + caption + "}" + (r"\label{" + label + "}" if label else ""),
             r"\begin{tabular}{l" + "r" * (len(headers)-1) + "}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, help="Output directory for LaTeX tables and figures")
    parser.add_argument("--prefix", default="pilot")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("report") if args.prefix == "full" else Path("report/supplementary")
    if args.prefix == "paired_ablation":
        # Checkpoint revisions vary by model. Keep this fixed-window table independent of the sweep.
        records = []
        names = []
        for path in sorted(args.results.glob("*/protocol.json")):
            meta = json.loads(path.read_text())
            if meta.get("experiment") != "paired_ablation" or not meta["complete"] or meta["test_block_offset"] != 16:
                raise ValueError(f"Unexpected ablation protocol in {path}")
            names.append(meta["model"].split("/")[-1].replace("opt-1.3b", "OPT-1.3B"))
            with path.with_name("results.csv").open() as f:
                records.append(list(csv.DictReader(f)))
        if not records:
            raise ValueError("No paired ablation results")
        configs = [("FP16", ("fp16",)), ("Plain W4A16, weight group 128", ("plain", 128)),
                   ("Plain W16A4, activation group 32", ("plain", None, 32))]
        for method, label in [("plain", "Plain"), ("awq", "AWQ"), ("smoothquant", "SmoothQuant")]:
            for width in (128, 32):
                configs.append((f"{label} W4A4, {width}/32",
                                (method, width, 32, .5 if method == "smoothquant" else None)))
        rows = [[label, *(f"{float(get_row(r, 'test', *spec)['ppl']):.2f}" for r in records)]
                for label, spec in configs]
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "paired_ablation_tables.tex").write_text(table(
            ["Setting", *names], rows, "Test perplexity on windows 17--32. Each column covers 16,368 targets. "
            "Widths are given in weight/activation order. SmoothQuant uses $\\alpha=0.5$.", "tab:operands") + "\n")
        return
    runs, settings = load_runs(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    wg = settings["groups"][0]
    alpha = settings["alphas"][0]
    names = [meta["model"].split("/")[-1].replace("Llama-3.2-", "Llama ").replace("opt-1.3b", "OPT 1.3B").replace("opt-2.7b", "OPT 2.7B").replace("pythia-", "Pythia ")
             for meta, _ in runs]
    configs = [
        ("FP16", ("fp16",)), ("Plain W4A16, full row", ("plain", -1)),
        (f"Plain W4A16, group {wg}", ("plain", wg)), (f"AWQ W4A16, group {wg}", ("awq", wg)),
        ("Plain W4A4", ("plain", wg, wg)), ("AWQ W4A4", ("awq", wg, wg)),
        ("SmoothQuant W4A4", ("smoothquant", wg, wg, alpha))]
    matched = []
    for label, spec in configs:
        ppls = [float(get_row(rows, "test", *spec)["ppl"]) for _, rows in runs]
        matched.append([label, *(f"{p:.2f}" for p in ppls)])
    sections = [table(["Setting", *names], matched,
                      f"Matched test perplexity. W4A4 uses $G_w=G_a={wg}$ and SmoothQuant uses "
                      f"$\\alpha={alpha}$. The full-row control uses one group per output channel.", "tab:matched")]
    ablations = [(wg, wg)]
    for g in settings["groups"][1:]:
        ablations.extend([(g, wg), (wg, g)])
    validation = []
    methods = ["plain", "awq", "smoothquant"] if settings.get("sweep_scaled_groups") else ["plain"]
    for method in methods:
        label = {"plain": "Plain", "awq": "AWQ", "smoothquant": "SmoothQuant"}[method]
        for w, a in ablations:
            strength = alpha if method == "smoothquant" else None
            val = [float(get_row(rows, "validation", method, w, a, strength)["ppl"]) for _, rows in runs]
            validation.append([f"{label}, ({w}, {a})", *(f"{v:.2f}" for v in val)])
    for strength in settings["alphas"]:
        if "smoothquant" in methods and strength == alpha:
            continue
        val = [float(get_row(rows, "validation", "smoothquant", wg, wg, strength)["ppl"])
               for _, rows in runs]
        validation.append([f"SmoothQuant, $\\alpha={strength}$", *(f"{v:.2f}" for v in val)])
    sections.append(table(["Setting", *names], validation,
                          r"Validation perplexity for group-size and smoothing-strength selection. "
                          f"Ordered pairs denote $(G_w,G_a)$. The width sweep uses $\\alpha={alpha}$ for SmoothQuant. "
                          f"The strength sweep fixes both widths at {wg}.", "tab:grid"))
    winners = []
    for model_name, (meta, rows) in zip(names, runs):
        for method, best in meta["validation_selected"].items():
            w, a, strength = best["weight_group"], best["activation_group"], best["alpha"]
            row = get_row(rows, "test", method, w, a, strength)
            label = {"plain": "Plain", "awq": "AWQ", "smoothquant": "SmoothQuant"}[method]
            winners.append([model_name, label, str(w), str(a), str(strength) if strength is not None else "---",
                            f"{float(row['ppl']):.2f}", f"{float(row['delta_ppl']):+.2f}"])
    sections.append(table(["Model", "Method", "$G_w$", "$G_a$", r"$\alpha$", "Test PPL", r"$\Delta$PPL"],
                          winners, "Held-out test perplexity at the validation-selected setting for each W4A4 method. "
                          r"$\Delta$PPL is the increase over the FP16 score on the same text.", "tab:selected"))
    if args.prefix == "full":
        (args.output / "full_validation.tex").write_text(sections.pop(1) + "\n")
    (args.output / f"{args.prefix}_tables.tex").write_text("\n\n".join(sections) + "\n")

    fig, ax = plt.subplots(figsize=(6.2, 2.5), layout="constrained")
    palette = ["#53565a", "#276784", "#af5729"]
    for index, (label, spec) in enumerate(configs[-3:]):
        positions = [i + (index-1)*.24 for i in range(len(names))]
        gaps = [float(get_row(rows, "test", *spec)["delta_ppl"]) for _, rows in runs]
        ax.bar(positions, gaps, .23, color=palette[index], label=label.removesuffix(" W4A4"))
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Test perplexity gap to FP16")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="black", linewidth=.6)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1))
    fig.savefig(args.output / f"{args.prefix}_gaps.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
