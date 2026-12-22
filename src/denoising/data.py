"""Dataset loading, deterministic splitting, and Gaussian noise corruption."""

from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

from denoising.config import ExperimentConfig


def add_gaussian_noise(
    images: torch.Tensor,
    noise_std: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Add zero-mean Gaussian noise and clamp pixel values to [0, 1]."""
    if noise_std <= 0.0:
        return images.clone()
    if generator is not None:
        noise = torch.randn(images.shape, generator=generator, dtype=images.dtype)
        noise = noise.to(images.device)
    else:
        noise = torch.randn_like(images)
    return torch.clamp(images + noise_std * noise, 0.0, 1.0)


class FixedNoisyDataset(Dataset):
    """Wraps a clean image dataset with pre-generated deterministic noise.

    Pre-generating noisy inputs once guarantees that every model is evaluated on
    the exact same corrupted samples, independent of batching or model order.
    """

    def __init__(self, clean_dataset: Dataset, noise_std: float, seed: int) -> None:
        loader = DataLoader(clean_dataset, batch_size=512, shuffle=False)
        clean_batches = []
        label_batches = []
        for imgs, labels in loader:
            clean_batches.append(imgs)
            label_batches.append(labels)

        self.clean = torch.cat(clean_batches, dim=0)
        self.labels = torch.cat(label_batches, dim=0)

        gen = torch.Generator().manual_seed(seed)
        self.noisy = add_gaussian_noise(self.clean, noise_std=noise_std, generator=gen)

    def __len__(self) -> int:
        return self.clean.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.noisy[idx], self.clean[idx], self.labels[idx]


def make_fixed_noisy_loader(
    clean_dataset: Dataset,
    noise_std: float,
    seed: int,
    batch_size: int,
) -> DataLoader:
    """Create a deterministic DataLoader yielding (noisy, clean, label) batches."""
    ds = FixedNoisyDataset(clean_dataset, noise_std=noise_std, seed=seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def get_datasets(cfg: ExperimentConfig) -> tuple[Dataset, Dataset, Dataset]:
    """Download Fashion-MNIST and return deterministic (train, val, test) subsets."""
    transform = transforms.ToTensor()
    full_train = datasets.FashionMNIST(
        root=cfg.data_dir, train=True, download=True, transform=transform
    )
    test_dataset = datasets.FashionMNIST(
        root=cfg.data_dir, train=False, download=True, transform=transform
    )

    if cfg.train_size + cfg.val_size != len(full_train):
        raise ValueError(
            f"train_size ({cfg.train_size}) + val_size ({cfg.val_size}) "
            f"must equal {len(full_train)}."
        )

    split_gen = torch.Generator().manual_seed(cfg.seed)
    train_subset, val_subset = random_split(
        full_train, [cfg.train_size, cfg.val_size], generator=split_gen
    )
    return train_subset, val_subset, test_dataset


def get_dataloaders(
    cfg: ExperimentConfig,
) -> tuple[DataLoader, DataLoader, Dataset]:
    """Return (train_loader, fixed_val_loader, clean_test_dataset)."""
    train_subset, val_subset, test_dataset = get_datasets(cfg)

    train_gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=train_gen,
    )
    val_loader = make_fixed_noisy_loader(
        val_subset,
        noise_std=cfg.train_noise_std,
        seed=cfg.val_noise_seed,
        batch_size=cfg.batch_size,
    )
    return train_loader, val_loader, test_dataset
