import random
from collections import Counter
from pathlib import Path, PurePosixPath

import albumentations as A
import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset

DATASETS = ("MHCS", "MHCC")
CLASS_NAMES = ("non-tumor", "tumor")
CLASS_FOLDERS = {"N_256": 0, "P_256": 1}


def manifest_path(root, split):
    return Path(root) / f"fold_{split}.txt"


def manifest(root, dataset, split, file=None):
    path = Path(file) if file is not None else manifest_path(root, split)
    samples = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not samples:
        raise ValueError(f"Empty manifest: {path}")
    for name in samples:
        parts = PurePosixPath(name).parts
        if "\\" in name or ".." in parts or "." in parts or name != "/".join(parts):
            raise ValueError(f"Invalid sample ID in {path}")
        if dataset == "MHCS" and len(parts) != 1:
            raise ValueError(f"MHCS expects a patch ID in {path}")
        if dataset == "MHCC" and (len(parts) != 2 or parts[0] not in CLASS_FOLDERS):
            raise ValueError(f"MHCC expects N_256/ID or P_256/ID in {path}")
    return samples


def audit_splits(train, test):
    counts = Counter(train)
    test_counts = Counter(test)
    return {
        "train_rows": len(train), "train_unique": len(counts),
        "test_rows": len(test), "test_unique": len(test_counts),
        "shared_ids": len(counts.keys() & test_counts.keys()),
    }


def sample_paths(root, dataset, name):
    if dataset == "MHCS":
        return Path(root) / "image_256" / f"{name}.mat", Path(root) / "label_1" / f"{name}.png"
    return Path(root) / f"{name}.mat", None


def read_cube(path):
    cube = loadmat(path, variable_names=["data"])["data"]
    if cube.shape != (256, 256, 60):
        raise ValueError(f"Expected an H×W×C cube of shape (256, 256, 60) at {path}, got {cube.shape}")
    return cube


class MedicalHSI(Dataset):
    def __init__(self, root, dataset, samples, *, augment=False, unlabeled=False):
        self.root = Path(root)
        self.dataset = dataset
        self.samples = samples
        self.augment = augment
        self.unlabeled = unlabeled

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name = self.samples[index]
        image_path, label_path = sample_paths(self.root, self.dataset, name)
        image = read_cube(image_path)
        label = None
        if not self.unlabeled:
            if label_path is None:
                label = CLASS_FOLDERS[name.split("/")[0]]
            else:
                with Image.open(label_path) as mask:
                    label = np.asarray(mask, dtype=np.int64)
                if label.shape != image.shape[:2] or label.min() < 0 or label.max() > 1:
                    raise ValueError(f"Expected a 256×256 binary mask at {label_path}")
        if self.augment:
            transform = A.Compose([A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)])
            if self.dataset == "MHCS":
                random.seed(42)
            if label_path is not None and label is not None:
                augmented = transform(image=image, mask=label)
                image, label = augmented["image"], augmented["mask"]
            else:
                image = transform(image=image)["image"]
        image = torch.from_numpy(np.array(image, dtype=np.float32, copy=True)).permute(2, 0, 1)
        if self.unlabeled:
            return image
        return image, label, name


def loader(dataset, batch_size, workers, device, *, shuffle=False, drop_last=False):
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=workers, pin_memory=device.type == "cuda",
        shuffle=shuffle, drop_last=drop_last, persistent_workers=workers > 0,
    )
