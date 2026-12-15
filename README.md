# Beyond FLOPs: Time–Space–Energy–Performance Analysis of Deep Image Classifiers on CIFAR-10

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11%20%2B%20CUDA%2012.8-ee4c2c)
![Runs](https://img.shields.io/badge/runs-100-informational)

Do parameter counts and FLOPs predict what a deep learning model really costs? We train five image
classifiers on CIFAR-10 under one shared recipe and measure, for every run, **performance**
(accuracy, precision, recall, F1), **time** (training, inference, latency), **space** (RAM, VRAM) and
**energy** (GPU hardware counter), across 4 training-set sizes × 5 seeds = **100 runs** on one laptop GPU.

> 📄 **Paper:** [Beyond FLOPs: An Experimental Time–Space–Energy–Performance Analysis of Deep Image Classifiers on CIFAR-10](paper/main.pdf)
> (6 pages, IEEE conference format, LaTeX source in [`paper/`](paper/)). Course project for *CSE303 Algorithm Analysis*.

## Figures

<p align="center">
  <a href="figures/fig1_accuracy_vs_energy.png"><img src="figures/fig1_accuracy_vs_energy.png" alt="Accuracy vs. energy: accuracy vs. training energy with the Pareto front" width="520"></a><br>
  <sub><b>Accuracy vs. energy.</b> MediumCNN forms most of the Pareto front; full-data ResNet-18 extends it at the top (paper Fig. 3).</sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <a href="figures/fig2_scaling.png"><img src="figures/fig2_scaling.png" alt="Scaling analysis: training time, energy, peak VRAM and accuracy vs. training-set size" width="100%"></a><br>
      <sub><b>Scaling analysis.</b> Time and energy grow about linearly with n, GPU memory stays nearly constant, accuracy shows diminishing returns (Fig. 1).</sub>
    </td>
    <td align="center" width="50%">
      <a href="figures/fig3_theory_vs_measured.png"><img src="figures/fig3_theory_vs_measured.png" alt="Theoretical vs. measured: FLOPs vs. inference time, and estimated training TFLOP/s" width="100%"></a><br>
      <sub><b>Theoretical vs. measured.</b> Time is not proportional to FLOPs: the estimated throughput differs 27× between models (Fig. 2).</sub>
    </td>
  </tr>
</table>

<p align="center"><sub>Click a figure to open it at full size.</sub></p>

## Key findings

- **Within a model, results agree with theory:** training time and energy grow about linearly with data size
  (k = 0.96–1.01), and peak GPU memory stays nearly constant.
- **Across models, FLOPs alone do not explain the cost:** MobileNetV2 needs 6.3× fewer FLOPs than ResNet-18 but trains
  1.4× slower and uses 1.47× more energy and 2.6× more training VRAM.
- **Parameter count is a weak proxy:** its rank correlation with time, energy and VRAM is only
  ρ = 0.6 (FLOPs: 0.9).
- **Diminishing returns:** MediumCNN reaches 89.4% with 7.8× less energy than ResNet-18 (92.9%).

## Experimental setup

| Model | Params | MFLOPs / image | Description |
|---|---:|---:|---|
| MLP | 1.71 M | 3.4 | 3072–512–256–10, batch norm, dropout 0.3 |
| SmallCNN | 0.02 M | 11.2 | 2 conv–BN–ReLU layers (32/64), max-pooling, global average pooling |
| MediumCNN | 0.29 M | 77.3 | VGG-style, 3 blocks of 2 conv layers (32/64/128) |
| MobileNetV2 | 2.24 M | 176.0 | inverted residuals, expansion 6, CIFAR stride variant |
| ResNet-18 | 11.17 M | 1110.8 | CIFAR variant (3×3 stem, no initial max-pool) |

- **Data:** CIFAR-10, nested stratified training subsets of 5k / 12.5k / 25k / 50k images; all
  metrics on the full 10k test set.
- **Design:** 5 models × 4 data sizes × 5 seeds = 100 runs, one shared recipe (30 epochs, batch 128,
  SGD + Nesterov, cosine schedule, bfloat16 mixed precision), not tuned per model.
- **Measurements:** training and inference time, peak RAM and VRAM, GPU energy from the NVML
  hardware counter (compared with 10 Hz power sampling and CodeCarbon).

## Results

**Full training set (50k images), mean ± std over 5 seeds.** Energy is GPU energy from the hardware
counter; throughput and inference energy at batch 512, latency (median) at batch 1. Memory is in binary
units (1 MB = 2<sup>20</sup> bytes).

| Model | Accuracy (%) | Train time (s) | Train energy (kJ) | Peak VRAM train / infer (MB) | Throughput (img/s) | Infer energy (mJ/img) | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 57.18 ± 0.32 | 35.4 ± 0.8 | 1.22 ± 0.04 | 58 / 43 | 515,762 | 0.08 | 0.42 |
| SmallCNN | 69.03 ± 0.33 | 35.8 ± 1.0 | 2.16 ± 0.04 | 63 / 95 | 203,230 | 0.39 | 0.51 |
| MediumCNN | 89.43 ± 0.08 | 62.7 ± 3.0 | 4.66 ± 0.12 | 104 / 154 | 90,687 | 0.96 | 1.15 |
| MobileNetV2 | 91.76 ± 0.15 | 606.2 ± 1.6 | 53.75 ± 0.09 | 1227 / 354 | 8,276 | 10.38 | 6.62 |
| ResNet-18 | **92.87 ± 0.35** | 434.4 ± 1.9 | 36.56 ± 0.12 | 476 / 495 | 10,532 | 8.04 | 3.30 |

**Peak host RAM** was about 3.5 GB (median) for every model and data size, in training and inference
alike, because it is dominated by the framework and the in-memory dataset.

<details>
<summary><b>Precision, recall and F1</b> (macro-averaged, full training set)</summary>

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|
| MLP | 57.18 ± 0.32 | 56.81 ± 0.30 | 57.18 ± 0.32 | 56.68 ± 0.34 |
| SmallCNN | 69.03 ± 0.33 | 68.93 ± 0.35 | 69.03 ± 0.33 | 68.86 ± 0.37 |
| MediumCNN | 89.43 ± 0.08 | 89.42 ± 0.10 | 89.43 ± 0.08 | 89.41 ± 0.08 |
| MobileNetV2 | 91.76 ± 0.15 | 91.75 ± 0.14 | 91.76 ± 0.15 | 91.74 ± 0.14 |
| ResNet-18 | 92.87 ± 0.35 | 92.88 ± 0.34 | 92.87 ± 0.35 | 92.87 ± 0.34 |

Macro recall equals accuracy because every CIFAR-10 test class has exactly 1000 images.
</details>

**Energy measurement.** Integrating 10 Hz power samples gives 6–17% less energy than the hardware
counter; CodeCarbon's GPU figure matches the counter because it reads the same NVML source. In total
the 100 runs used 908 kJ (0.25 kWh) of GPU training energy.

All raw numbers are in [`results/experiments.csv`](results/experiments.csv) (one row per run); the
other tables and the scaling fits are in the paper and in `results/`.

## Repository structure

```
src/        experiment code: data, models, training, measurement, run_all.py (100 runs), analyze.py
            (tables and figures), plus the pilot and check scripts used during development
results/    raw data (experiments.csv), run log, system info and the tables written by analyze.py
figures/    all figures; the paper uses fig2_scaling, fig3_theory_vs_measured and fig1_accuracy_vs_energy
paper/      LaTeX source, figures and the compiled PDF
```

## Installation

Requirements: an NVIDIA GPU with a recent driver and Python 3.12. Our run used Windows 11; the code
should also run on Linux, but we did not test it there.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/check_env.py           # checks PyTorch, CUDA and the GPU
```

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/check_env.py
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` in `cmd`.

CIFAR-10 is not included in the repository. It is downloaded automatically on first use (from the
Hugging Face copy `uoft-cs/cifar10`, falling back to the official torchvision source) and cached as
`data/cifar10.npz`.

## Reproducing the results

`results/` holds our published run. There are three ways to use the code:

**1. Rebuild our tables and figures (a few seconds, no training).** Reads `results/experiments.csv`
and rewrites the tables in `results/` and the figures in `figures/`; the output is identical to the
files in the repository.

```bash
python src/analyze.py
```

**2. Quick test (about 2 minutes, plus the one-time CIFAR-10 download).** Trains 4 small models for
one epoch to check that the setup works.

```bash
python src/run_all.py --trial --out-dir my_results
```

**3. Full experiment (100 runs, 3 h 38 min on our RTX 4060 Laptop).** Writes to a new folder so that
our data stays untouched, then analyses it.

```bash
python src/run_all.py --out-dir my_results
python src/analyze.py --results-dir my_results    # tables in my_results/, figures in my_results/figures/
```

`run_all.py` appends each finished run to `<out-dir>/experiments.csv` and skips completed runs when
restarted, so it can be interrupted and resumed; if every run is already done it stops without
changing anything. It also prevents Windows from sleeping and checks at start-up that the GPU is not
power-capped. Absolute numbers depend on the hardware and on laptop power settings; our run used the
vendor's "Performance" mode, maximum fan speed and a cooling pad.

To rebuild the paper:

```bash
cd paper
tectonic -X compile main.tex      # or upload the paper/ folder to Overleaf
```

After re-running `analyze.py`, copy `figures/fig1_*.png`, `fig2_*.png` and `fig3_*.png` into `paper/figures/`.

## Hardware & software

| Component | Specification |
|---|---|
| Machine | HP Victus 16 laptop, vendor "Performance" mode, fan at maximum, cooling pad |
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8 GB, power limit 113 W, driver 621.24 |
| CPU / RAM | AMD Ryzen 7 7840HS (8C/16T), 32 GB |
| OS | Windows 11 |
| Software | Python 3.12.10, PyTorch 2.11.0 + CUDA 12.8 + cuDNN 9.19, scikit-learn 1.9.1, CodeCarbon 3.3.2 |
| Main run | 100/100 runs without error in 3 h 38 min; full-data ResNet-18 runs 432–437 s at 2505 MHz, max GPU temperature 73 °C |

## Limitations

- All numbers come from one laptop GPU; on other hardware (e.g. a mobile CPU) the ranking of the
  models may change.
- One shared 30-epoch recipe for all models: fair, but not optimal for each model.
- No separate validation split; the pilot that fixed the recipe looked at test accuracy.
- CPU energy is only estimated by CodeCarbon (no RAPL interface on the AMD CPU).

## Authors

Department of Computer Engineering, Istanbul Health and Technology University, Istanbul, Turkey

- **Muhammed Enes Akça** ([@akca0](https://github.com/akca0))
- **İdris Salih Yıldırım** ([@Rakcery](https://github.com/Rakcery))
- **Yağmur Öztürk** ([@yamurbby](https://github.com/yamurbby))

CSE303 Algorithm Analysis course project.

## License

The code is released under the [MIT License](LICENSE).
