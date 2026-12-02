"""Recover the result records embedded by w4a4_colab.ipynb without running notebook code."""
import argparse
import csv
import json
from pathlib import Path

MODELS = {"meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B", "facebook/opt-1.3b",
          "facebook/opt-2.7b", "EleutherAI/pythia-1.4b"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/full"))
    args = parser.parse_args()
    recovered = set()
    recovered_ablations = set()
    for cell in json.loads(args.notebook.read_text())["cells"]:
        stream = "".join("".join(o.get("text", "")) for o in cell.get("outputs", [])
                         if o.get("output_type") == "stream")
        for line in stream.splitlines():
            if not line.startswith("W4A4_RESULT "):
                continue
            data = json.loads(line.removeprefix("W4A4_RESULT "))
            meta, rows = data["protocol"], data["rows"]
            model = meta["model"]
            if (model not in MODELS or not meta["complete"] or not rows or
                    any(r["model"] != model or r["revision"] != meta["revision"] for r in rows)):
                raise ValueError("Inconsistent result record")
            ablation = meta.get("experiment") == "paired_ablation"
            output = args.output.parent / "paired_ablation" if ablation else args.output
            folder = output / model.split("/")[-1]
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "results.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (folder / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")
            (recovered_ablations if ablation else recovered).add(model)
    if not (recovered or recovered_ablations):
        parser.error("No saved W4A4_RESULT output found. Return an executed notebook with outputs.")
    if recovered:
        print("Recovered main sweeps:", ", ".join(sorted(recovered)))
    if recovered_ablations:
        print("Recovered paired ablations:", ", ".join(sorted(recovered_ablations)))


if __name__ == "__main__":
    main()
