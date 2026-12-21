import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from datasets.medical_hsi import CLASS_IDS, CLASS_NAMES, MedicalHSI, audit_splits, loader, manifest
from models import build_fracmask_former
from utils.checkpoints import load_model
from utils.metrics import SegmentationMetrics, classification_metrics, segmentation_metrics


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_ready(value), indent=2, allow_nan=False) + "\n")


def segmentation_predictions(logits, shape):
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    return F.interpolate(logits, size=shape, mode="bilinear", align_corners=True).argmax(1)


def classification_result(probability, target, name, *, sample_data=False):
    prediction = int(probability.argmax())
    classes = CLASS_IDS if sample_data else CLASS_NAMES
    return {
        "sample": name, "target": classes[target], "prediction": classes[prediction],
        "probabilities": dict(zip(classes, map(float, probability))),
    }


@torch.inference_mode()
def evaluate(model, dataset, batches, device, per_sample=False, *, sample_data=False):
    model.eval()
    if dataset == "MHCS":
        meter = SegmentationMetrics()
    else:
        probabilities, targets = [], []
    rows = []
    for images, labels, names in batches:
        logits = model(images.to(device, non_blocking=True))
        if dataset == "MHCS":
            predictions = segmentation_predictions(logits, labels.shape[-2:]).cpu().numpy()
            for prediction, target, name in zip(predictions, labels.numpy(), names):
                meter.update(prediction, target)
                if per_sample:
                    rows.append({"sample": name, **segmentation_metrics(prediction, target)})
        else:
            probability = logits.softmax(dim=1).cpu().numpy()
            probabilities.append(probability)
            targets.append(labels.numpy())
            if per_sample:
                rows.extend(
                    classification_result(p, int(y), name, sample_data=sample_data)
                    for p, y, name in zip(probability, labels, names)
                )
    if not len(batches):
        raise ValueError("No test batches. Reduce batch size or use full-manifest testing.")
    if dataset == "MHCS":
        return meter.result(), rows
    return classification_metrics(np.concatenate(probabilities), np.concatenate(targets)), rows


def data_arguments(parser, *, allow_test_only=False):
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sample-data", action="store_true", help="Use the real example data layout")
    train_source = parser.add_mutually_exclusive_group() if allow_test_only else parser
    train_source.add_argument("--train-manifest", type=Path)
    if allow_test_only:
        train_source.add_argument("--test-only", action="store_true", help="Use a bundle with a test manifest only")
    parser.add_argument("--test-manifest", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def evaluation_manifests(args, dataset):
    train = [] if args.test_only else manifest(
        args.root, dataset, "train", args.train_manifest, sample_data=args.sample_data,
    )
    test = manifest(args.root, dataset, "test", args.test_manifest, sample_data=args.sample_data)
    return train, test


def test_main(dataset):
    parser = argparse.ArgumentParser(description=f"Evaluate FracMask-Former on the {dataset} test manifest")
    data_arguments(parser, allow_test_only=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32 if dataset == "MHCS" else 16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--legacy-test-loader", action="store_true")
    parser.add_argument("--per-sample", type=Path)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train, test = evaluation_manifests(args, dataset)
    model = build_fracmask_former(dataset)
    load_model(model, args.checkpoint)
    model.to(device)
    data = MedicalHSI(args.root, dataset, test, augment=args.legacy_test_loader, sample_data=args.sample_data)
    batches = loader(data, args.batch_size, args.workers, device,
                     shuffle=args.legacy_test_loader, drop_last=args.legacy_test_loader and dataset == "MHCS")
    totals, rows = evaluate(
        model, dataset, batches, device, per_sample=args.per_sample is not None, sample_data=args.sample_data,
    )
    print(json.dumps(json_ready({"split": audit_splits(train, test), "metrics": totals}), indent=2))
    if args.per_sample is not None:
        write_json(args.per_sample, rows)
