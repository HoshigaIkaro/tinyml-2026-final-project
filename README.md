# Group-wise W4A4 quantization on WikiText-2

How closely do four-bit weights and activations preserve FP16 perplexity? This MIT 6.5940 final project extends Lab 4's weight-only OPT experiment to the inputs of decoder linear layers. It compares plain group-wise rounding, AWQ channel scaling and SmoothQuant scaling on two Llama and two OPT checkpoints.

[Final report (PDF)](report/report.pdf) · [Poster (PDF)](poster/TinyML%20Poster%20Presentation.pdf) · [Editable poster](poster/TinyML%20Poster%20Presentation.pptx) · [Executed experiment notebook](notebooks/executed/w4a4_l4.ipynb)

## Results

Test perplexity on 16,368 WikiText-2 next-token targets per checkpoint. Each W4A4 column uses the group sizes selected for that method on validation text. Lower perplexity is better.

| Model | FP16 | Plain W4A4 | AWQ W4A4 | SmoothQuant W4A4 | Smallest gap to FP16 |
|---|---:|---:|---:|---:|---:|
| Llama-3.2-1B | 10.36 | 13.88 | **12.80** | 13.72 | +2.44 |
| Llama-3.2-3B | 8.20 | 9.38 | **9.15** | 9.53 | +0.95 |
| OPT-1.3B | 17.15 | 21.01 | 18.86 | **18.46** | +1.31 |
| OPT-2.7B | 14.63 | 15.58 | 15.30 | **15.17** | +0.53 |

With 128 weights per group, reducing the activation group from 128 to 32 improved validation perplexity in all 12 model–method comparisons. The saved CSVs contain the full 132 validation and test records. Each accompanying protocol records the checkpoint and dataset revisions, hardware, software versions, calibration settings and validation selections. [Measurements](results/full/)

## Run in Colab

1. Upload the [self-contained notebook](notebooks/w4a4_colab.ipynb) to Colab and select a GPU runtime. The reported experiments used an NVIDIA L4.
2. Make the Colab secret `HF_TOKEN` available to the notebook, or use its hidden token prompt. The account needs access to the Meta Llama checkpoints.
3. Select **Run all**. Each model has a separate cell. A rerun in the same runtime reuses completed rows for matching settings. Download the executed notebook with its outputs before releasing the runtime.

To extract the embedded CSVs and protocols from a downloaded notebook into a fresh run directory:

```sh
python3 scripts/import_colab.py /path/to/executed.ipynb --output runs/full
```

## Run from the command line

From the repository root, install the project with Python 3.10 or newer and a PyTorch build compatible with the selected device. The runner reads the existing Hugging Face login or `HF_TOKEN`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest -q
./run_experiments.sh --device cuda --sweep-scaled-groups --output runs/full --resume
```

The command processes the four report checkpoints sequentially. Use `--models facebook/opt-1.3b` for a single model. Use `--revision` and `--dataset-revision` with the values in the saved model protocol to pin a rerun of that checkpoint. Model and dataset downloads are cached under `.cache/`.

Each checkpoint uses four 1,024-token training windows for calibration, four validation windows for setting selection and sixteen test windows. The sweep varies weight and activation group widths independently. All three methods use the same affine quantizer. The simulation restores rounded values to floating point for multiplication and measures prediction quality.

## Rebuild the report

The report can be built from the saved tables with Tectonic. To also regenerate the tables from the recorded measurements, run both commands below from the repository root:

```sh
.venv/bin/python scripts/report_results.py results/full --prefix full
(cd report && tectonic report.tex)
```

After editing the experiment modules, run `python3 scripts/build_notebook.py` to refresh the self-contained main notebook.

## Repository layout

| Directory | Contents |
|---|---|
| [src](src/) and [tests](tests/) | Quantization, calibration, experiment runner and tests |
| [scripts](scripts/) | Notebook generation, result import and report rendering |
| [notebooks](notebooks/) | Runnable Colab notebooks and original executed records in [executed](notebooks/executed/) |
| [results](results/) | Main measurements in [full](results/full/), plus pilot and follow-up records |
| [report](report/) and [poster](poster/) | Final PDFs and editable sources |
| [materials](materials/) | Original [proposal](materials/main.tex), [Lab 4 notebook](materials/lab4_quantization.ipynb) and [report guidelines](materials/projectguidelines.txt) |

The [follow-up notebook](notebooks/executed/follow_up_t4.ipynb) retains two completed comparisons on a second test slice and the unsuccessful Pythia retry. Additional pilot and M4 analyses are archived separately from the final report in [supplementary materials](report/supplementary/).
