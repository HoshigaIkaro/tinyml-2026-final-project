"""Rebuild the self-contained Colab notebook after changing the experiment code."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--follow-up", "--pythia-only", action="store_true", help="Build the Pythia and ablation notebook")
mode.add_argument("--activation-clipping", action="store_true", help="Build the activation clipping notebook")
mode.add_argument("--joint-scale", action="store_true", help="Build the joint W4A4 scale selection notebook")
args = parser.parse_args()
follow_up = args.follow_up
clipping = args.activation_clipping
joint = args.joint_scale
cells = []


def add(kind, text):
    cell = dict(cell_type=kind, metadata={}, source=text.strip().splitlines(keepends=True))
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add("markdown", """
# Joint scale selection for group-wise W4A4

Select a **Colab GPU runtime** (an L4 is suitable) and choose **Run all**.
OPT is public. Llama needs an approved Hugging Face account and a Colab secret named
`HF_TOKEN` or a token entered at the hidden prompt.

This experiment compares plain rounding, AWQ, SmoothQuant and joint scale selection
on OPT-1.3B and Llama-3.2-1B. We fix weight groups at 128 and test activation groups
of 32 and 128. All methods use the same four-bit affine quantizer. SmoothQuant uses
alpha 0.5 and the AWQ baseline uses the original weight-only search.

Joint selection scores the output reconstruction error using both quantized weights
and quantized activations. For each group of projections sharing an input, the candidate
scales are identity, AWQ and, where available, SmoothQuant and the geometric mean of AWQ
and SmoothQuant. For groups without SmoothQuant, the square root of the AWQ scale
provides a milder candidate. This offline search uses the original training calibration
samples and keeps the selected scales fixed at evaluation time. The notebook logs
how often each candidate is chosen and stores every group’s choice in the protocol.
The reconstruction idea is related to [OmniQuant](https://proceedings.iclr.cc/paper_files/paper/2024/hash/c6483c8a68083af3383f91ee0dc6db95-Abstract-Conference.html);
this experiment uses a small preset candidate set instead of learning a transformation.

All preset settings are scored on the original validation windows and on fresh
test windows 65–80 (16,368 next-token targets per model). Compare methods at the same
width against each other and against the FP16 reference measured on those same windows.
""" if joint else """
# Group-wise W4A4 with activation clipping

Open this notebook in Colab, select a **GPU runtime** (an L4 is suitable), and choose **Run all**.
OPT is public. Llama needs an approved Hugging Face account and a Colab secret named
`HF_TOKEN` or a token entered at the hidden prompt.

On OPT-1.3B and Llama-3.2-1B, compare plain rounding, fixed 0.9 activation clipping,
gap-gated activation clipping, AWQ and SmoothQuant. All use weight groups of 128 and
activation groups of either 32 or 128. The clipping methods use the same rounded weights
as plain W4A4. SmoothQuant uses alpha 0.5 and AWQ retains its original calibration search.
For gap-gated clipping, move an isolated endpoint halfway toward its neighbor if
their gap exceeds two steps of the original four-bit quantizer. Both conditions
are evaluated independently and the range always includes zero.

The notebook uses the original model and dataset revisions and calibration and validation
windows. It reports every preset condition and a fresh FP16 reference on previously unused
test windows 49–64 (16,368 next-token targets per checkpoint), as well as on validation.
Compare each clipping result with plain W4A4 at the same width.

The fixed-ratio control follows the clipping idea in
[QuaRot](https://github.com/spcl/QuaRot/blob/main/fake_quant/quant_utils.py#L123-L141).
The gap trigger is the experimental change in this notebook.
""" if clipping else """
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
if follow_up or clipping or joint:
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

def run_model(model_id, revision=None, dataset_revision=None, experiment="paired_ablation"):
    command = [sys.executable, "-u", "baseline.py", "--models", model_id,
               "--device", "cuda", "--resume", "--sweep-scaled-groups", "--output", "results/full"]
    output = Path("results/full")
    if revision is not None:
        output = Path("results") / experiment
        flag = {"paired_ablation": "--follow-up-ablation",
                "activation_clipping": "--activation-clipping-experiment",
                "joint_scale": "--joint-scale-experiment"}[experiment]
        command = [sys.executable, "-u", "baseline.py", "--models", model_id,
                   "--device", "cuda", "--resume", "--output", str(output),
                   flag, "--groups", "128", "32", "--alphas", "0.5",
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
    df = pd.DataFrame(rows)
    if protocol.get("experiment") in ("activation_clipping", "joint_scale"):
        table = df.pivot(index=["activation_group", "method"], columns="split",
                         values=["ppl", "delta_ppl"]).astype(float)
        display(table.round(4))
        if protocol["experiment"] == "joint_scale":
            from collections import Counter
            for width, choices in protocol["joint_scale_choices"].items():
                print(f"Activation width {width} scale choices: {dict(Counter(choices.values()))}")
    else:
        display(df.query("split == 'test'")[
            ["method", "weight_group", "activation_group", "alpha", "ppl", "delta_ppl", "targets"]
        ])
    print("W4A4_RESULT " + json.dumps({"protocol": protocol, "rows": rows}, separators=(",", ":")))
""")
models = ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B", "facebook/opt-1.3b",
          "facebook/opt-2.7b", "bigscience/bloom-1b7", "bigscience/bloom-3b", "deepseek-ai/deepseek-coder-1.3b-instruct"]
if clipping or joint:
    experiment_name = "joint_scale" if joint else "activation_clipping"
    for model in ["facebook/opt-1.3b", "meta-llama/Llama-3.2-1B", "bigscience/bloom-1b7"]:
        protocol = json.loads((ROOT / "results/full" / model.split("/")[-1] / "protocol.json").read_text())
        add("markdown", f"## {model.split('/')[-1]}")
        token_prompt = "" if model.startswith("facebook/") else """
if not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = getpass("Hugging Face read token (hidden): ")
"""
        add("code", token_prompt + f'run_model("{model}", revision="{protocol["revision"]}", '
                    f'dataset_revision="{protocol["dataset_revision"]}", experiment="{experiment_name}")')
elif follow_up:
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
filename = ("joint_scale.ipynb" if joint else "activation_clipping.ipynb" if clipping
            else "follow_up.ipynb" if follow_up else "w4a4_colab.ipynb")
(ROOT / "notebooks" / filename).write_text(json.dumps(nb, indent=1) + "\n")
