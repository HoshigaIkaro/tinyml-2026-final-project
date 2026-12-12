"""Generate the M4 width/scale tables from paired per-window losses."""
import csv
import math
from pathlib import Path
from statistics import mean

from report_results import table
from matplotlib import pyplot as plt


def grouped_scores(path, fields):
    result = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in fields)
            window = int(row["window"])
            scores = result.setdefault(key, {})
            if window in scores or int(row["targets"]) != 1023:
                raise ValueError(f"Unexpected window in {path}")
            scores[window] = float(row["nll_per_token"])
    for key, scores in result.items():
        expected = range(1, 5) if "validation" in key else range(33, 49)
        if set(scores) != set(expected):
            raise ValueError(f"Incomplete windows for {key}")
    return result


def ppl(windows):
    return math.exp(mean(windows.values()))


def main():
    base = Path("results")
    output = Path("report/supplementary")
    output.mkdir(parents=True, exist_ok=True)
    names = ["Llama-3.2-1B", "opt-1.3b"]
    awq = [grouped_scores(base / "awq_widths" / n / "windows.csv",
                          ("scale_search_width", "weight_group", "activation_group")) for n in names]
    rows = []
    for label, source, width in [("FP16", "", ""), ("Plain", "", "128"), ("Plain", "", "32"),
                                 ("AWQ", "128", "128"), ("AWQ", "128", "32"),
                                 ("AWQ", "32", "128"), ("AWQ", "32", "32")]:
        values = []
        for scores in awq:
            for act in ("", "32"):
                values.append(f"{ppl(scores[source,width,act]):.2f}" if (source,width,act) in scores else "---")
        rows.append([label, source or "---", width or "---", *values])
    sections = [table(["Method", "Search", "$G_w$", "Llama A16", "Llama A4", "OPT A16", "OPT A4"],
                      rows, "Test perplexity on windows 33--48. Search is the weight width used to choose "
                      "AWQ exponents. $G_w$ is the width actually used to round weights. A4 uses groups of 32. The checkpoints are Llama-3.2-1B and OPT-1.3B. Dashes mark inapplicable settings or scores outside this comparison.", "tab:crossed")]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.2, 2.4), layout="constrained")
    for ax, name, scores in zip(axes, ["Llama-3.2-1B", "OPT-1.3B"], awq):
        for act, label, color, symbol in [("", "A16", "#375c76", "o"), ("32", "A4", "#ae572d", "s")]:
            before, after = scores["128","32",act], scores["32","32",act]
            xs = sorted(before)
            diffs = [after[i] - before[i] for i in xs]
            ax.plot(xs, diffs, marker=symbol, color=color, label=label, lw=.9, ms=3)
        ax.axhline(0, color="0.4", lw=.7)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Test window")
        ax.set_xticks([33, 38, 43, 48])
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Change in NLL (nats/token)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(output / "m4_awq_windows.pdf")
    plt.close(fig)
    rows = []
    for name in names:
        scores = grouped_scores(base / "smoothquant_widths" / name / "windows.csv",
                                ("split", "weight_group", "alpha"))
        for width in ("128", "32"):
            val = {a: ppl(scores["validation", width, a]) for a in ("0.25", "0.5", "0.75")}
            best = min(val, key=val.get)
            rows.append([name.replace("opt-1.3b", "OPT-1.3B"), width, *(f"{v:.2f}" for v in val.values()), best,
                         f"{ppl(scores['test',width,'0.5']):.2f}", f"{ppl(scores['test',width,best]):.2f}"])
    sections.append(table(["Model", "$G_w$", ".25", ".50", ".75", r"Chosen $\alpha$", "Test .50", "Test chosen"],
                          rows, "SmoothQuant validation perplexity at three scaling strengths with $G_a=32$. "
                          "Test columns use windows 33--48 and compare the fixed strength with the validation choice.", "tab:alpha"))
    (output / "m4_tables.tex").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
