import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from datasets.medical_hsi import DATASETS, MedicalHSI, audit_splits, loader, manifest, manifest_path
from models import build_fracmask_former
from utils.checkpoints import load_model, transfer_fsse
from utils.evaluate import data_arguments, evaluate, json_ready


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiments.json"


def initialize(model):
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight)
        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)


def supervised_loss(dataset, logits, labels):
    ce = F.cross_entropy(logits, labels)
    if dataset == "MHCC":
        return ce
    foreground = logits.softmax(1)[:, 1].contiguous().view(-1)
    labels = labels.contiguous().view(-1)
    intersection = (foreground * labels).sum()
    return ce + (1 - (2.0 * intersection + 1.0) / (foreground.sum() + labels.sum() + 1.0))


def learning_rate(dataset, lr, power, step, total, warmup):
    if step < warmup:
        return lr * step / warmup
    if dataset == "MHCC" and total > warmup:
        return lr * ((total - step) / (total - warmup)) ** power
    return lr * (1 - step / total) ** power


def training_loss(model, batch, dataset, device, step, pretraining):
    if pretraining:
        return model(batch.to(device, non_blocking=True), step)
    images, labels, _ = batch
    logits = model(images.to(device, non_blocking=True))
    labels = labels.to(device, dtype=torch.long, non_blocking=True)
    return supervised_loss(dataset, logits, labels)


def save_checkpoint(output, name, model, optimizer, epoch, step, best, settings):
    path = output / f"{name}.pth"
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "iter_num": step, "best": best, "settings": settings}, temporary)
    temporary.replace(path)


def train_main(dataset=None):
    pretraining = dataset is None
    parser = argparse.ArgumentParser(description="Pretrain or fine-tune FracMask-Former")
    data_arguments(parser)
    if pretraining:
        parser.add_argument("--dataset", choices=DATASETS, required=True)
        parser.add_argument("--exclude-test-overlap", action="store_true")
    else:
        parser.add_argument("--pretrained", type=Path)
        evaluation = parser.add_mutually_exclusive_group()
        evaluation.add_argument("--validation-manifest", type=Path)
        evaluation.add_argument("--legacy-test-eval", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    for field, dtype in (
        ("epochs", int), ("batch_size", int), ("workers", int), ("seed", int),
        ("warmup_epochs", int), ("lr", float), ("weight_decay", float),
    ):
        parser.add_argument("--" + field.replace("_", "-"), type=dtype)
    args = parser.parse_args()
    if not args.dry_run and args.output is None:
        parser.error("--output is required for training")
    if not pretraining and args.pretrained and args.resume:
        parser.error("--pretrained applies only to a new FracMask-Former fine-tuning run")
    if not pretraining and not (args.pretrained or args.resume):
        parser.error("FracMask-Former fine-tuning requires --pretrained or --resume")

    dataset = args.dataset if pretraining else dataset
    defaults = json.loads(CONFIG.read_text())[dataset]
    stage = defaults["pretraining" if pretraining else "supervised"]
    settings = {key: value for key, value in defaults.items() if key not in {"pretraining", "supervised"}}
    settings.update(stage)
    for key in settings:
        override = getattr(args, key, None)
        if override is not None:
            settings[key] = override
    if (settings["epochs"] < 1 or settings["batch_size"] < 1 or settings["workers"] < 0
            or settings["warmup_epochs"] < 0 or settings["lr"] <= 0 or settings["weight_decay"] < 0):
        parser.error("Invalid training settings")

    train = manifest(args.root, dataset, "train", args.train_manifest, sample_data=args.sample_data)
    test = []
    test_path = args.test_manifest
    if test_path is None:
        test_path = manifest_path(args.root, "test", sample_data=args.sample_data)
    if test_path.is_file() or args.test_manifest is not None or not args.sample_data:
        test = manifest(args.root, dataset, "test", test_path, sample_data=args.sample_data)
    if not pretraining and args.legacy_test_eval and not test:
        parser.error("--legacy-test-eval requires a test manifest")
    split = audit_splits(train, test)
    print(json.dumps({"split": split, "settings": settings}), flush=True)
    if pretraining and split["shared_ids"]:
        if not args.exclude_test_overlap:
            parser.error("The training manifest shares patch IDs with test. Use a disjoint manifest or --exclude-test-overlap.")
        test_ids = set(test)
        train = [name for name in train if name not in test_ids]
        if not train:
            parser.error("No pretraining samples after excluding test patch IDs")
        print(json.dumps({"pretraining_rows": len(train), "excluded_rows": split["train_rows"] - len(train)}))

    signature = {
        "dataset": dataset,
        "stage": "pretraining" if pretraining else "fracmask-former",
        "training_ids_sha256": hashlib.sha256("\n".join(train).encode()).hexdigest(),
    }
    settings.update(signature)
    batch_size, workers, seed = (settings[key] for key in ("batch_size", "workers", "seed"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = pretraining and device.type == "cuda"
    data = MedicalHSI(
        args.root, dataset, train, augment=not args.dry_run, unlabeled=pretraining, sample_data=args.sample_data,
    )
    batches = loader(data, 1 if args.dry_run else batch_size, 0 if args.dry_run else workers, device,
                     shuffle=not args.dry_run, drop_last=dataset == "MHCS" and not args.dry_run)
    if not len(batches):
        parser.error("No training batches. Datasets using drop_last require at least one full batch.")

    validation = None
    if not pretraining and (args.validation_manifest or args.legacy_test_eval):
        names = test
        if args.validation_manifest:
            names = manifest(args.root, dataset, "validation", args.validation_manifest, sample_data=args.sample_data)
            if set(names) & (set(train) | set(test)):
                parser.error("The validation manifest shares patch IDs with training or test")
        validation_data = MedicalHSI(
            args.root, dataset, names, augment=args.legacy_test_eval, sample_data=args.sample_data,
        )
        validation = loader(validation_data, batch_size, workers, device, shuffle=args.legacy_test_eval,
                            drop_last=args.legacy_test_eval and dataset == "MHCS")

    model = build_fracmask_former(dataset, pretraining=pretraining)
    initialize(model)
    if not pretraining and args.pretrained:
        pretrained = build_fracmask_former(dataset, pretraining=True)
        load_model(pretrained, args.pretrained)
        print(f"Transferred {transfer_fsse(model, pretrained)} FSSE tensors", flush=True)
        del pretrained
    resume = load_model(model, args.resume) if args.resume else None
    model.to(device)
    if args.dry_run:
        model.eval()
        with torch.no_grad():
            loss = training_loss(model, next(iter(batches)), dataset, device, 1, pretraining)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite dry-run loss")
        print(json.dumps({"dry_run_loss": loss.item()}))
        return

    if pretraining:
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    else:
        parameters = model.parameters()
        if dataset == "MHCS":
            encoder = list(model.transformer.embeddings_encoder.hybrid_model.parameters())
            encoder_ids = {id(parameter) for parameter in encoder}
            parameters = [{"params": encoder}, {"params": [p for p in model.parameters() if id(p) not in encoder_ids]}]
        optimizer = torch.optim.SGD(parameters, lr=settings["lr"], momentum=settings["momentum"],
                                    weight_decay=settings["weight_decay"])

    start = step = 0
    best = float("inf") if pretraining else -float("inf")
    if resume is not None:
        if "settings" in resume and resume["settings"] != settings:
            parser.error("Resume requires the same training settings as the checkpoint")
        optimizer.load_state_dict(resume["optimizer"])
        start, step = resume["epoch"] + 1, resume["iter_num"]
        best = resume.get("best", resume.get("loss_best", best))
        if step != start * len(batches) or start >= settings["epochs"]:
            parser.error("Resume epoch or iteration count does not match this run")
        del resume

    args.output.mkdir(parents=True, exist_ok=True)
    total = settings["epochs"] * len(batches)
    warmup = settings["warmup_epochs"] * len(batches)
    for epoch in range(start, settings["epochs"]):
        model.train()
        loss_sum = 0.0
        for batch in batches:
            step += 1
            optimizer.zero_grad()
            loss = training_loss(model, batch, dataset, device, step, pretraining)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}")
            loss.backward()
            rate = learning_rate(dataset, settings["lr"], settings["lr_power"], step, total, warmup)
            if not pretraining and dataset == "MHCS":
                for group in optimizer.param_groups:
                    group["lr"] = rate
            optimizer.step()
            for group in optimizer.param_groups:
                group["lr"] = rate
            loss_sum += loss.item()

        mean_loss = loss_sum / len(batches)
        metrics = {}
        if pretraining:
            improved = epoch >= 50 and mean_loss < best
            if improved:
                best = mean_loss
        else:
            improved = False
            eval_from = settings.get("eval_from_epoch", 61) - 1
            evaluate_now = (epoch >= eval_from and epoch % 5 == 0) or step == total
            if validation is not None and evaluate_now:
                metrics, _ = evaluate(model, dataset, validation, device)
                score = metrics["DSC" if dataset == "MHCS" else "OA"]
                if improved := bool(args.validation_manifest and score > best):
                    best = score
        print(json.dumps(json_ready({"epoch": epoch + 1, "loss": mean_loss, "lr": rate, **metrics})), flush=True)
        if improved:
            save_checkpoint(args.output, "best", model, optimizer, epoch, step, best, settings)
        if pretraining and (epoch + 1) % 50 == 0:
            save_checkpoint(args.output, f"epoch{epoch+1:03d}", model, optimizer, epoch, step, best, settings)
        save_checkpoint(args.output, "last", model, optimizer, epoch, step, best, settings)
