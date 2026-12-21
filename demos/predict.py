import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from datasets.medical_hsi import DATASETS, MedicalHSI, sample_paths
from models import build_fracmask_former
from utils.checkpoints import load_model
from utils.evaluate import classification_result, data_arguments, evaluation_manifests, segmentation_predictions, write_json
from utils.metrics import segmentation_metrics


def pseudo_rgb(image):
    rgb = []
    for band in (10, 30, 50):
        channel = image[band].numpy()
        lower, upper = np.nanpercentile(channel, (2, 98))
        if upper <= lower:
            lower, upper = np.nanmin(channel), np.nanmax(channel)
        scaled = (channel - lower) / max(upper - lower, 1e-12)
        rgb.append((255 * np.clip(scaled, 0, 1)).astype(np.uint8))
    return Image.fromarray(np.stack(rgb, axis=-1))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Run FracMask-Former on selected held-out patches")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    data_arguments(parser, allow_test_only=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sample", nargs="+", help="Sample IDs to predict, defaults to the test manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train, test = evaluation_manifests(args, args.dataset)
    samples = args.sample if args.sample is not None else test
    train_ids, test_ids = set(train), set(test)
    for sample in samples:
        if sample in train_ids or sample not in test_ids:
            parser.error(f"Expected a test-only sample ID, got {sample}")

    device = torch.device(args.device)
    model = build_fracmask_former(args.dataset)
    load_model(model, args.checkpoint)
    model.to(device).eval()
    data = MedicalHSI(args.root, args.dataset, samples, sample_data=args.sample_data)
    results = []
    args.output.mkdir(parents=True, exist_ok=True)
    for image, label, name in data:
        logits = model(image.unsqueeze(0).to(device))
        image_path, label_path = sample_paths(args.root, args.dataset, name, sample_data=args.sample_data)
        if args.dataset == "MHCS":
            prediction = segmentation_predictions(logits, label.shape)[0].cpu().numpy()
            output = args.output / name
            output.mkdir(exist_ok=True)
            pseudo_rgb(image).save(output / "pseudo_rgb.png")
            Image.fromarray((label > 0).astype(np.uint8) * 255).save(output / "ground_truth.png")
            Image.fromarray((prediction > 0).astype(np.uint8) * 255).save(output / "prediction.png")
            results.append({
                "sample": name, "image": str(image_path.resolve()), "label": str(label_path.resolve()),
                "prediction": str((output / "prediction.png").resolve()),
                **segmentation_metrics(prediction, label),
            })
        else:
            result = classification_result(logits.softmax(1)[0].cpu().numpy(), label, name, sample_data=args.sample_data)
            if args.sample_data:
                preview = args.output / f"{name}_pseudo_rgb.png"
                pseudo_rgb(image).save(preview)
                result["preview"] = str(preview.resolve())
            results.append({**result, "image": str(image_path.resolve())})
    result_path = args.output / "results.json"
    write_json(result_path, results)
    print(result_path.resolve())


if __name__ == "__main__":
    main()
