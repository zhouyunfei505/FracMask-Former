import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat, savemat

from datasets.medical_hsi import DATASETS, MedicalHSI, audit_splits, manifest, read_cube, sample_paths


def image_digest(path):
    image = np.asarray(read_cube(path), dtype=np.float32, order="F")
    return hashlib.sha256(image.ravel(order="F")).digest()


def audit(args):
    train = manifest(args.root, args.dataset, "train", args.train_manifest)
    test = manifest(args.root, args.dataset, "test", args.test_manifest)
    report = audit_splits(train, test)
    train_roi = {name.rsplit("_patch_", 1)[0] for name in train}
    test_roi = {name.rsplit("_patch_", 1)[0] for name in test}
    report["shared_roi_ids"] = len(train_roi & test_roi)
    names = sorted(set(train) | set(test))
    report["missing_images"] = 0
    report["missing_masks"] = 0
    for name in names:
        image, label = sample_paths(args.root, args.dataset, name)
        report["missing_images"] += not image.is_file()
        report["missing_masks"] += label is not None and not label.is_file()
    if args.check_content and not (report["missing_images"] or report["missing_masks"]):
        paths = [sample_paths(args.root, args.dataset, name)[0] for name in names]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            digests = dict(zip(names, pool.map(image_digest, paths, chunksize=4)))
        train_signals = {digests[name] for name in train}
        matched = {name for name in set(test) if digests[name] in train_signals}
        report["test_ids_with_identical_training_cube"] = len(matched)
        report["different_test_ids_with_identical_training_cube"] = len(matched - set(train))
        if args.sample:
            report["samples_with_identical_training_cube"] = sorted(set(args.sample) & matched)
    if args.sample:
        for name in args.sample:
            if name not in test:
                raise ValueError("Every requested sample must belong to the test manifest")
        data = MedicalHSI(args.root, args.dataset, args.sample)
        for image, _, _ in data:
            if not image.isfinite().all():
                raise ValueError("Non-finite demo input")
    print(json.dumps(report, indent=2))
    return int(bool(report["missing_images"] or report["missing_masks"]))


def crop_mhcs(args):
    if Path(args.id).name != args.id or args.id in {".", "..", ""} or "\\" in args.id:
        raise ValueError("--id must be a single ROI identifier")
    if args.cube.suffix.lower() == ".hdr":
        import spectral
        cube = spectral.open_image(str(args.cube)).open_memmap()
    else:
        cube = loadmat(args.cube, variable_names=["data"])["data"]
    with Image.open(args.mask) as source:
        mask = np.asarray(source)
    if cube.shape != (1024, 1280, 60) or mask.shape != cube.shape[:2]:
        raise ValueError("Expected a 1024×1280×60 cube and a pixel-aligned single-channel mask")
    if not np.isin(mask, (0, 1, 255)).all():
        raise ValueError("Expected a binary mask encoded as 0/1 or 0/255")

    outputs = [(args.root / "image_256" / f"{args.id}_patch_{i}.mat",
                args.root / "label_1" / f"{args.id}_patch_{i}.png") for i in range(20)]
    if any(path.exists() for pair in outputs for path in pair):
        raise FileExistsError("At least one output patch already exists")
    for directory in (args.root / "image_256", args.root / "label_1"):
        directory.mkdir(parents=True, exist_ok=True)
    for index, (image_path, label_path) in enumerate(outputs):
        column, row = divmod(index, 4)
        x, y = column * 256, row * 256
        savemat(image_path, {"data": cube[y:y+256, x:x+256]})
        Image.fromarray((mask[y:y+256, x:x+256] != 0).astype(np.uint8)).save(label_path)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Prepare and audit the MHCS and MHCC patch layouts")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("audit")
    verify.add_argument("--dataset", choices=DATASETS, required=True)
    verify.add_argument("--root", type=Path, required=True)
    verify.add_argument("--train-manifest", type=Path)
    verify.add_argument("--test-manifest", type=Path)
    verify.add_argument("--check-content", action="store_true")
    verify.add_argument("--workers", type=int, default=8)
    verify.add_argument("--sample", nargs="+")
    verify.set_defaults(run=audit)

    crop = commands.add_parser("crop-mhcs")
    crop.add_argument("--cube", type=Path, required=True)
    crop.add_argument("--mask", type=Path, required=True)
    crop.add_argument("--id", required=True)
    crop.add_argument("--root", type=Path, required=True)
    crop.set_defaults(run=crop_mhcs)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
