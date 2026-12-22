# Fashion-MNIST Conv Denoiser

PyTorch image denoising on Fashion-MNIST comparing `MLPAutoencoder`, `ConvAutoencoder`, and `SkipConvAutoencoder` under Gaussian noise ($\sigma = 0.25$ training, $\sigma \in \{0.10, 0.20, 0.25, 0.35, 0.50\}$ test sweep).

## Stack
- Python 3.10+ (`miniforge3` `base`)
- PyTorch, torchvision, NumPy, Matplotlib

## Run
```bash
PYTHONPATH=src python run_experiment.py
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Outputs
- `outputs/results.json` — training histories, parameter counts, and test metrics (MSE, PSNR, SSIM)
- `outputs/loss_curves.png`, `outputs/metric_comparison.png`, `outputs/noise_sweep.png`, `outputs/denoising_grid.png`
- `outputs/checkpoints/` — best validation checkpoints (`.pt`)
