"""Unit tests for models, metrics, and deterministic noise handling."""

import unittest

import torch
from torch.utils.data import TensorDataset

from denoising.data import FixedNoisyDataset, add_gaussian_noise
from denoising.metrics import compute_mse, compute_psnr, compute_ssim
from denoising.models import MODEL_REGISTRY, build_model
from denoising.utils import count_parameters


class TestDenoisingPipeline(unittest.TestCase):
    def test_models_output_shape_and_range(self) -> None:
        x = torch.rand(4, 1, 28, 28)
        for name in MODEL_REGISTRY:
            model = build_model(name)
            model.eval()
            with torch.no_grad():
                y = model(x)
            self.assertEqual(y.shape, x.shape)
            self.assertGreaterEqual(float(y.min()), 0.0)
            self.assertLessEqual(float(y.max()), 1.0)

    def test_conv_and_skip_conv_share_param_count(self) -> None:
        conv = build_model("conv_ae")
        skip = build_model("skip_conv_ae")
        self.assertEqual(count_parameters(conv), count_parameters(skip))

    def test_gaussian_noise_clamping_and_determinism(self) -> None:
        clean = torch.rand(8, 1, 28, 28)
        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        n1 = add_gaussian_noise(clean, noise_std=0.25, generator=g1)
        n2 = add_gaussian_noise(clean, noise_std=0.25, generator=g2)
        self.assertTrue(torch.allclose(n1, n2))
        self.assertGreaterEqual(float(n1.min()), 0.0)
        self.assertLessEqual(float(n1.max()), 1.0)

    def test_fixed_noisy_dataset_is_deterministic(self) -> None:
        imgs = torch.rand(16, 1, 28, 28)
        labels = torch.arange(16)
        base = TensorDataset(imgs, labels)

        ds1 = FixedNoisyDataset(base, noise_std=0.25, seed=999)
        ds2 = FixedNoisyDataset(base, noise_std=0.25, seed=999)
        self.assertTrue(torch.allclose(ds1.noisy, ds2.noisy))
        self.assertTrue(torch.allclose(ds1.clean, ds2.clean))

    def test_metrics_identity_and_degradation(self) -> None:
        clean = torch.rand(4, 1, 28, 28)
        noisy = add_gaussian_noise(
            clean, noise_std=0.25, generator=torch.Generator().manual_seed(7)
        )

        self.assertTrue(torch.allclose(compute_mse(clean, clean), torch.zeros(4)))
        self.assertTrue(torch.allclose(compute_psnr(clean, clean), torch.full((4,), 100.0)))
        self.assertTrue(torch.allclose(compute_ssim(clean, clean), torch.ones(4), atol=1e-5))

        self.assertTrue((compute_mse(noisy, clean) > 0).all())
        self.assertTrue((compute_psnr(noisy, clean) < 100.0).all())
        self.assertTrue((compute_ssim(noisy, clean) < 1.0).all())


if __name__ == "__main__":
    unittest.main()
