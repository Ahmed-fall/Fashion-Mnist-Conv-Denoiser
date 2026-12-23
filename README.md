# Gaussian Denoising of Fashion-MNIST with Convolutional Autoencoders

**Ahmed Madi** (120230077) and **Mohamed Elsaadany** (120230060)

This PyTorch experiment compares three autoencoders on 28 × 28 grayscale clothing images corrupted by Gaussian noise. At the training noise level (σ = 0.25), **two additive skip connections reduced test MSE by 13.0%** without increasing the convolutional model’s parameter count. At σ = 0.50, the fully connected model had the lowest MSE.

[Technical report](docs/Fashion-MNIST-Report.pdf) · [Presentation](docs/Fashion-MNIST-Presentation.pdf) · [Report source](docs/Fashion-MNIST-Report.tex) · [Experiment data](outputs/results.json)

## Test results

Each value is the mean over 10,000 test images at σ = 0.25. Lower MSE and higher PSNR and SSIM indicate better reconstruction. The evaluator computes PSNR for each image before averaging.

| Method | Trainable parameters | MSE ↓ | PSNR (dB) ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|
| Noisy input | 0 | 0.03822 | 14.20 | 0.4064 |
| MLP | 436,112 | 0.01085 | 20.40 | 0.7819 |
| Conv | 83,969 | 0.00646 | 22.44 | 0.8618 |
| Skip-Conv | 83,969 | **0.00562** | **22.95** | **0.8778** |

![Eight test examples with clean targets, noisy inputs and reconstructions from the three models](outputs/denoising_grid.png)

The MLP blurs the pullover print into a gray patch. Skip-Conv separates more of the dark strokes, but all three models lose much of the T-shirt print. The grid uses a separate noise draw from the aggregate scores.

### Sensitivity to noise

![PSNR and SSIM curves for five test noise levels](outputs/noise_sweep.png)

Skip-Conv led at σ = 0.10, 0.20 and 0.25. Conv led at 0.35. At 0.50, the MLP reached 16.69 dB, ahead of Conv at 14.63 dB and Skip-Conv at 13.28 dB. The experiment used one training run per model and one test corruption per level, so it cannot estimate variation across runs.

## Reproduce the experiment

Use Python 3.10 or later. Run these commands from the [repository](https://github.com/Ahmed-fall/Fashion-Mnist-Conv-Denoiser) root. The first training run downloads Fashion-MNIST into `data/`. PyTorch uses CUDA when available and falls back to CPU.

**Windows PowerShell**

```powershell
python -m venv .venv
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m pip install "torch>=2.5.0" "torchvision>=0.20.0" "numpy>=1.26.0" "matplotlib>=3.8.0"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_experiment.py --output-dir outputs/reproduction
```

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
python -m pip install "torch>=2.5.0" "torchvision>=0.20.0" "numpy>=1.26.0" "matplotlib>=3.8.0"
python -m unittest discover -s tests -v
python run_experiment.py --output-dir outputs/reproduction
```

The commands keep the original results intact. Omitting `--output-dir` writes to `outputs/` and replaces files with matching names. For a quick check, add `--epochs 1` and use a separate output directory. The tests use synthetic tensors and require no dataset download.

## Experimental protocol

The loader scales pixels to [0, 1], adds independent zero-mean Gaussian noise and clips the result to [0, 1]. Each model predicts the clean image from its noisy counterpart. Training ignores class labels.

| Split | Images | Corruption |
|---|---:|---|
| Training | 50,000 | Fresh noise per batch at σ = 0.25 |
| Validation | 10,000 | Fixed noise at σ = 0.25, seed 1001 |
| Test | 10,000 | Fixed noise per level, seeds 2002–2006 in ascending σ order |

Seed 42 determines the training and validation split. All models use AdamW for 15 epochs with batches of 128, an initial learning rate of 0.001, cosine decay and weight decay of 0.0001. The runner restores each model’s lowest-validation-MSE checkpoint before evaluating all methods on identical noisy inputs at each level.

If you change `--noise-std`, choose a value in the test sweep or add it to `eval_noise_levels` in [config.py](src/denoising/config.py). The summary looks up the training noise level in the sweep results.

## Architecture

| Model | Reconstruction path |
|---|---|
| MLP | Flatten the image and apply dense layers of width 784 → 256 → 64 → 256 → 784. |
| Conv | Apply shared 3 × 3 filters and max pooling to reach 64 × 7 × 7. Restore resolution with nearest-neighbor upsampling and convolution. |
| Skip-Conv | Add the encoder maps at 64 × 14 × 14 and 32 × 28 × 28 before the corresponding decoder blocks. |

Shapes follow channels × height × width. Hidden blocks use batch normalization and ReLU. A sigmoid bounds the output intensities. Skip connections preserve spatial detail but may also carry noise into the decoder. See [models.py](src/denoising/models.py) for the exact layers.

## Files and figures

- [Training curves](outputs/loss_curves.png) and [metric comparison](outputs/metric_comparison.png) summarize the saved run.
- The outputs/checkpoints/ directory contains the best validation weights for each model.
- [Metrics](src/denoising/metrics.py) implements per-image MSE, PSNR and SSIM.
- [Slide source](docs/Fashion-MNIST-Presentation.py) regenerates the presentation with ReportLab, Arial and Cambria. Run it from `docs/` and set `FONT_DIR` if the fonts are outside `C:/Windows/Fonts`.

Build the report source from the docs directory with the original figures in ../outputs/. The accompanying PDF uses separate typesetting. Review the text and tables in both documents if you replace the experimental run.
