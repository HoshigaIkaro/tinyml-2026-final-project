"""Rebuild the self-contained Colab notebook after changing the experiment code."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--follow-up", "--pythia-only", action="store_true", help="Build the Pythia and ablation notebook")
follow_up = parser.parse_args().follow_up
cells = []


def add(kind, text):
    cell = dict(cell_type=kind, metadata={}, source=text.strip().splitlines(keepends=True))
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add("markdown", """
# WikiText-2 follow-up experiments
Select an **L4 GPU**, allow this notebook to read the Colab secret `HF_TOKEN` for Llama-3.2-1B,
then choose **Run all**. The public OPT and Pythia cells can run without that secret.
One GPU runs the three cells sequentially. Each cell saves its own results and log.
Download the executed notebook **with outputs** after the run summary.

The Pythia cell retries the fifth checkpoint attempted in the original run. The two additional cells compare
nine fixed settings on Llama-3.2-1B and OPT-1.3B. They use the original calibration data
and test windows 17–32, a fresh 16,368-target slice per checkpoint.
""" if follow_up else """
# Group-wise W4A4 on WikiText-2
Select **Runtime → Change runtime type → GPU** and **Run all**. Add a Colab secret named
`HF_TOKEN` with read access to the approved Llama 3.2 repositories, or enter your token in the hidden prompt.
A fresh GPU runtime with PyTorch 2.6 or newer is required. The notebook includes the experiment source.
Each checkpoint has its own run cell. A completed cell embeds its results and protocol in this notebook.
Afterwards choose **File → Download → Download .ipynb** and return the executed file with outputs saved.

The four-model evaluation uses 1,024-token windows. The first four training windows calibrate
the models, four validation windows select settings, and sixteen test windows measure held-out
perplexity (16,368 next-token targets per model and setting). Run cells individually if splitting
the work across Colab sessions. Download the notebook before releasing a runtime.
""")
setup = """
import os
import subprocess
import sys
from pathlib import Path
from getpass import getpass
from google.colab import userdata
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Select a Colab GPU runtime, reconnect, and rerun this cell.")
version = tuple(map(int, torch.__version__.split("+")[0].split(".")[:2]))
if version < (2, 6):
    raise RuntimeError("Choose a Colab runtime with PyTorch 2.6 or newer for the OPT checkpoints.")
print(torch.cuda.get_device_name(), torch.__version__)
try:
    token = userdata.get("HF_TOKEN")
except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
    token = None
os.environ["HF_TOKEN"] = token or getpass("Hugging Face read token (hidden): ")
del token
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6",
                "datasets>=3,<5"], check=True)
"""
if follow_up:
    setup = setup.replace('os.environ["HF_TOKEN"] = token or getpass("Hugging Face read token (hidden): ")',
                          'if token:\n    os.environ["HF_TOKEN"] = token')
add("code", setup)
add("markdown", """## Experiment implementation
These cells write the same modules used by the command-line runner into the Colab working directory.""")
for name in ["utils", "awq", "smoothquant", "baseline"]:
    add("code", f"%%writefile {name}.py\n" + (ROOT / "src" / f"{name}.py").read_text())

add("markdown", """## Pretrained model runs
The first group size and smoothing strength are the matched reference settings.
The runner saves a CSV row after each scored split. Rerun an interrupted cell in the same
runtime to reuse completed rows. Each successful cell prints a JSON copy of both files
so the downloaded notebook retains the measurements. A new runtime has a fresh local disk.""")
add("code", """
import csv
import json
import pandas as pd
from IPython.display import display

def run_model(model_id, revision=None, dataset_revision=None):
    command = [sys.executable, "-u", "baseline.py", "--models", model_id,
               "--device", "cuda", "--resume", "--sweep-scaled-groups", "--output", "results/full"]
    output = Path("results/full")
    if revision is not None:
        output = Path("results/paired_ablation")
        command = [sys.executable, "-u", "baseline.py", "--models", model_id,
                   "--device", "cuda", "--resume", "--output", str(output),
                   "--follow-up-ablation", "--groups", "128", "32", "--alphas", "0.5",
                   "--revision", revision, "--dataset-revision", dataset_revision]
    # Pipe the child log through the kernel so Colab saves errors with the cell.
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise RuntimeError(f"{model_id} failed. See the experiment traceback above.")
    folder = output / model_id.split("/")[-1]
    with (folder / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    protocol = json.loads((folder / "protocol.json").read_text())
    display(pd.DataFrame(rows).query("split == 'test'")[
        ["method", "weight_group", "activation_group", "alpha", "ppl", "delta_ppl", "targets"]
    ])
    print("W4A4_RESULT " + json.dumps({"protocol": protocol, "rows": rows}, separators=(",", ":")))
""")
models = ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B", "facebook/opt-1.3b",
          "facebook/opt-2.7b"]
if follow_up:
    add("code", """
status = {}
def run_cell(model_id, **kwargs):
    try:
        run_model(model_id, **kwargs)
    except RuntimeError as error:
        status[model_id] = str(error)
        print(error, flush=True)
    else:
        status[model_id] = "complete"
""")
    add("markdown", """## Pythia-1.4B
Repeat the original calibration, validation sweep, and held-out evaluation. If the child
process fails, its traceback stays in this cell and Run all continues.""")
    add("code", 'run_cell("EleutherAI/pythia-1.4b")')
    add("markdown", """## Operand and group-size comparisons
1. Compare FP16, W4A16, W16A4, and plain W4A4 at weight width 128 and activation width 32
where rounding is enabled. This isolates each operand's contribution. Empty width means FP16.
2. Hold activation width at 32 and reduce weight width from 128 to 32 for plain, AWQ and
SmoothQuant. Recalibrate AWQ for each weight width and fix SmoothQuant alpha at 0.5.
All settings are specified before scoring the second test slice. The 128/32 rows also allow
a comparison with the same fixed settings on the previously scored first sixteen windows.""")
    for model in ["facebook/opt-1.3b", "meta-llama/Llama-3.2-1B"]:
        protocol = json.loads((ROOT / "results/full" / model.split("/")[-1] / "protocol.json").read_text())
        add("code", f'run_cell("{model}", revision="{protocol["revision"]}", '
                    f'dataset_revision="{protocol["dataset_revision"]}")')
    add("code", """for model_id, outcome in status.items():
    print(model_id, outcome)
if len(status) != 3 or any(outcome != "complete" for outcome in status.values()):
    print("Some runs are incomplete. Return the saved notebook with the successful outputs and failure logs.")""")
else:
    for model in models:
        add("code", f'run_model("{model}")')
add("markdown", """## Save the run
Download the executed notebook with cell outputs. The table and the `W4A4_RESULT` line
under each model cell contain everything needed to populate the report.
The CSVs and JSON files are also available in the Colab Files panel under `results/`.""")
nb = dict(nbformat=4, nbformat_minor=4, cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"}, "accelerator": "GPU",
    "colab": {"provenance": []}})
filename = "follow_up.ipynb" if follow_up else "w4a4_colab.ipynb"
(ROOT / "notebooks" / filename).write_text(json.dumps(nb, indent=1) + "\n")
