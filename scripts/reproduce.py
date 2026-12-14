"""Run the report experiments and render their tables into a separate directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {"full": "full", "joint_scale": "joint"}
JOINT_MODELS = ("opt-1.3b", "Llama-3.2-1B", "bloom-1b7")
OPTIONS = ("groups", "alphas", "ratios", "length", "calibration_blocks",
           "sample_tokens", "validation_blocks", "test_blocks",
           "sweep_scaled_groups", "joint_scale_experiment")


def model_arguments(protocol, output, device):
    command = [
        sys.executable, "-u", str(ROOT / "src/baseline.py"),
        "--models", protocol["model"], "--revision", protocol["revision"],
        "--dataset-revision", protocol["dataset_revision"],
        "--device", device, "--output", str(output), "--resume",
    ]
    for name in OPTIONS:
        value = protocol["options"].get(name)
        flag = "--" + name.replace("_", "-")
        if value is True:
            command.append(flag)
        elif isinstance(value, list):
            command.extend([flag, *map(str, value)])
        elif value is not None and value is not False:
            command.extend([flag, str(value)])
    return command


def experiment_protocols(primary_results, experiment):
    protocols = [json.loads(path.read_text())
                 for path in sorted(primary_results.glob("*/protocol.json"))]
    if not protocols:
        raise FileNotFoundError(f"No recorded protocols under {primary_results}")
    if experiment == "full":
        return protocols
    joint = []
    for protocol in protocols:
        if protocol["model"].split("/")[-1] in JOINT_MODELS:
            options = dict(protocol["options"], groups=[128, 32], alphas=[0.5],
                           joint_scale_experiment=True)
            options.pop("sweep_scaled_groups", None)
            joint.append(dict(protocol, options=options))
    if len(joint) != len(JOINT_MODELS):
        raise ValueError("The main protocols do not identify both JSS checkpoints")
    return joint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", action="store_true", help="Render the included measurements without a model run")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, help="Output directory (default: runs/reproduction or runs/saved)")
    args = parser.parse_args()
    output = (args.output or ROOT / "runs" / ("saved" if args.saved else "reproduction")).resolve()
    archived = ROOT / "results"
    if output == archived or archived in output.parents:
        parser.error("--output must be outside the archived results directory")
    tables = output / "tables"
    for experiment, prefix in EXPERIMENTS.items():
        recorded = archived / experiment
        measurements = recorded if args.saved else output / experiment
        if args.saved:
            if experiment != "full" and not recorded.exists():
                print(f"No saved {experiment} measurements. Omit --saved to run this experiment.")
                continue
        else:
            for protocol in experiment_protocols(archived / "full", experiment):
                subprocess.run(model_arguments(protocol, measurements, args.device), cwd=ROOT, check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/report_results.py"),
                        str(measurements), "--prefix", prefix, "--output", str(tables)],
                       cwd=ROOT, check=True)
    print(f"Report tables and figure: {tables}")


if __name__ == "__main__":
    main()
