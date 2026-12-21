# Fractional-Domain Masked Representation Learning for Medical Hyperspectral Imaging

FracMask-Former is a two-stage framework for medical hyperspectral segmentation and classification. Self-supervised pretraining uses Spectrally Consistent Rotating Sector Masking (SCRSM) in the fractional domain. The Fractional Spectral-Spatial Encoder (FSSE) uses Multi-domain Feature Extraction Blocks (MFEBs) and is trained with original-domain, fractional-domain, and edge reconstruction losses.

Fine-tuning transfers the FSSE and adds Fractional-domain Representation Enhancement Blocks (FREBs) with Learnable-order Multi-head Fractional Self-Attention (LMFSA). The MHCS segmentation decoder uses a Skip Refinement Block (SRB) on each of its three skip connections. The MHCC model predicts an image-level class.

## Installation

Use Python 3.10. Install the PyTorch build for your CPU or CUDA environment and run `python -m pip install -r requirements.txt` from the repository root. The CUDA workflow was verified with PyTorch 2.9.0 and CUDA 13.0. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Data preparation

Obtain authorized processed cubes, masks, and manifests. The code supports Microscopic Hyperspectral Choledoch Segmentation (MHCS) and Microscopic Hyperspectral Choledoch Classification (MHCC). [Source collection](https://www.kaggle.com/datasets/ethelzq/multidimensional-choledoch-database)

```text
data/
  MHCS/
    image_256/<patch-id>.mat
    label_1/<patch-id>.png
    fold2_train.txt
    fold2_test.txt
  MHCC/
    N_256/<patch-id>.mat
    P_256/<patch-id>.mat
    fold5_train.txt
    fold5_test.txt
```

Cubes use the MAT key `data` and shape `256 × 256 × 60` (HWC). MHCS masks are binary PNGs with values 0 and 1. Manifest entries omit extensions. Prefix MHCC IDs with `N_256/` for non-tumor or `P_256/` for tumor. Use `--train-manifest` and `--test-manifest` to supply custom files.

```bash
export MHCS_ROOT=./data/MHCS
export MHCC_ROOT=./data/MHCC

python -m preprocessing.prepare audit --dataset MHCS --root "$MHCS_ROOT"
python -m preprocessing.prepare audit --dataset MHCC --root "$MHCC_ROOT"
python -m preprocessing.prepare crop-mhcs --cube ./data/aligned_roi.mat \
  --mask ./data/binary_roi.png --id ROI_ID --root ./data/prepared_MHCS
```

The MHCS crop command accepts an aligned `1024 × 1280 × 60` MAT or ENVI HDR cube and binary mask. Use processed cubes for MHCC.

## Pretrained Models

Cloud-storage links will be added once the checkpoints are available.

| Dataset | File | Local path | Download |
| --- | --- | --- | --- |
| MHCS | `MHCS_pretrained.pth` | `weights/MHCS_pretrained.pth` | Pending |
| MHCC | `MHCC_pretrained.pth` | `weights/MHCC_pretrained.pth` | Pending |

Place each file at the listed path and pass that path to the matching fine-tuning script with `--pretrained`. Each checkpoint contains the self-supervised FSSE and reconstruction decoder. Fine-tuning transfers the FSSE and trains the downstream modules.

## Self-supervised pretraining

Supply the manifest for your MHCS pretraining cohort. Use each run's `last.pth` to load the final epoch. Runs longer than 50 epochs also select `best.pth` by training loss.

```bash
export MHCS_PRETRAIN_MANIFEST=./data/MHCS/pretrain_train.txt

python pretrain.py --dataset MHCS --root "$MHCS_ROOT" \
  --train-manifest "$MHCS_PRETRAIN_MANIFEST" --output runs/mhcs/pretrain
python pretrain.py --dataset MHCC --root "$MHCC_ROOT" \
  --output runs/mhcc/pretrain
```

## Fine-tuning and testing

Supply the appropriate pretrained file or a checkpoint from your own pretraining run. The default settings are in [`configs/experiments.json`](configs/experiments.json). Each epoch saves `last.pth`. Use `--validation-manifest` to select `best.pth` by validation DSC for MHCS or validation OA for MHCC.

### MHCS segmentation

The implementation uses cross-entropy and foreground Dice for MHCS. The manuscript describes class-averaged Dice.

```bash
python train_segmentation.py --root "$MHCS_ROOT" \
  --pretrained weights/MHCS_pretrained.pth --output runs/mhcs/finetune
python test_segmentation.py --root "$MHCS_ROOT" \
  --checkpoint runs/mhcs/finetune/last.pth
```

### MHCC classification

```bash
python train_classification.py --root "$MHCC_ROOT" \
  --pretrained weights/MHCC_pretrained.pth --output runs/mhcc/finetune
python test_classification.py --root "$MHCC_ROOT" \
  --checkpoint runs/mhcc/finetune/last.pth
```

## Demo

The synthetic demos cover pretraining, fine-tuning, testing, and prediction. Each demo generates two synthetic training patches and two separate synthetic test patches. Pretraining and fine-tuning each run for one epoch. Fine-tuning uses the checkpoint produced by the demo pretraining step, and testing and prediction use the resulting fine-tuned checkpoint. These examples verify functionality only.

### MHCS demo

```bash
D=outputs/demo/mhcs
python -m demos.prepare --dataset MHCS --root "$D/data"
python pretrain.py --dataset MHCS --root "$D/data" --output "$D/pretrain" \
  --epochs 1 --batch-size 1 --workers 0 --warmup-epochs 1
python train_segmentation.py --root "$D/data" --pretrained "$D/pretrain/last.pth" \
  --output "$D/finetune" --epochs 1 --batch-size 1 --workers 0 --warmup-epochs 1
python test_segmentation.py --root "$D/data" --checkpoint "$D/finetune/last.pth" --workers 0
python -m demos.predict --dataset MHCS --root "$D/data" \
  --checkpoint "$D/finetune/last.pth" --sample test_0 test_1 --output "$D/predictions"
```

The prediction directory contains masks, pseudo-RGB previews, and `results.json`.

### MHCC demo

```bash
D=outputs/demo/mhcc
python -m demos.prepare --dataset MHCC --root "$D/data"
python pretrain.py --dataset MHCC --root "$D/data" --output "$D/pretrain" \
  --epochs 1 --batch-size 1 --workers 0 --warmup-epochs 1
python train_classification.py --root "$D/data" --pretrained "$D/pretrain/last.pth" \
  --output "$D/finetune" --epochs 1 --batch-size 1 --workers 0 --warmup-epochs 1
python test_classification.py --root "$D/data" --checkpoint "$D/finetune/last.pth" --workers 0
python -m demos.predict --dataset MHCC --root "$D/data" \
  --checkpoint "$D/finetune/last.pth" --sample N_256/test_0 P_256/test_1 --output "$D/predictions"
```

The prediction directory contains the reference classes, predictions, and class probabilities in `results.json`.

## Source and citation

The implementation includes adapted TransUNet components. SRB uses efficient channel attention. [TransUNet](https://github.com/Beckschen/TransUNet) · [Apache 2.0 notice](licenses/TransUNet-Apache-2.0.txt) · [ECA-Net](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_ECA-Net_Efficient_Channel_Attention_for_Deep_Convolutional_Neural_Networks_CVPR_2020_paper.html)

Please cite Yunfei Zhou, Huan Liu, Wei Li, Geng Qin, Qingli Li, and Qian Du, *Fractional-Domain Masked Representation Learning for Medical Hyperspectral Imaging*. [FracMask-Former repository](https://github.com/YunfeiZhou505/FracMask-Former)

## License

FracMask-Former source code is licensed under the [Apache License 2.0](LICENSE). Third-party code follows its respective licenses. See [NOTICE](NOTICE) for source attribution and modifications. Datasets and model weights are subject to their own terms.
