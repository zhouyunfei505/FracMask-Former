import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import savemat

from datasets.medical_hsi import CLASS_FOLDERS, FOLDS, sample_paths


def synthetic_patch(label, testing):
    coords = np.linspace(-1, 1, 256, dtype=np.float32)
    y, x = np.meshgrid(coords, coords, indexing="ij")
    bands = np.linspace(0, 1, 60, dtype=np.float32)
    center_x = 0.35 if testing else -0.35
    center_y = 0.25 if label else -0.25
    radius = 0.32 if testing else 0.4
    mask = (x - center_x) ** 2 + (y - center_y) ** 2 < radius ** 2
    background = 0.18 + 0.08 * np.sin(4 * x + 2 * y)
    signal = (0.18 if label else 0.06) + 0.18 * bands ** 2
    cube = background[..., None] + 0.12 * bands + mask[..., None] * signal
    return (255 * cube).astype(np.uint8), mask.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic data for a FracMask-Former demo")
    parser.add_argument("--dataset", choices=FOLDS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.root.exists() and (not args.root.is_dir() or any(args.root.iterdir())):
        parser.error("--root must point to an empty or new directory")
    args.root.mkdir(parents=True, exist_ok=True)

    for split in ("train", "test"):
        names = []
        for folder, label in CLASS_FOLDERS.items():
            name = f"{split}_{label}"
            if args.dataset == "MHCC":
                name = f"{folder}/{name}"
            cube, mask = synthetic_patch(label, testing=split == "test")
            image_path, label_path = sample_paths(args.root, args.dataset, name)
            image_path.parent.mkdir(exist_ok=True)
            savemat(image_path, {"data": cube}, do_compression=True)
            if label_path is not None:
                label_path.parent.mkdir(exist_ok=True)
                Image.fromarray(mask).save(label_path)
            names.append(name)
        (args.root / f"fold{FOLDS[args.dataset]}_{split}.txt").write_text("\n".join(names) + "\n")


if __name__ == "__main__":
    main()
