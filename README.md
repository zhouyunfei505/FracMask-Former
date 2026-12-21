# Fractional-Domain Masked Representation Learning for Medical Hyperspectral Imaging

FracMask-Former is a two-stage framework for medical hyperspectral segmentation and classification. Self-supervised pretraining uses Spectrally Consistent Rotating Sector Masking (SCRSM) in the fractional domain. The Fractional Spectral-Spatial Encoder (FSSE) uses Multi-domain Feature Extraction Blocks (MFEBs) and is trained with original-domain, fractional-domain, and edge reconstruction losses.

Fine-tuning transfers the FSSE and adds Fractional-domain Representation Enhancement Blocks (FREBs) with Learnable-order Multi-head Fractional Self-Attention (LMFSA). The MHCC model predicts an image-level class. The MHCS segmentation decoder uses a Skip Refinement Block (SRB) with efficient channel attention on each of its three skip connections. [ECA-Net](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_ECA-Net_Efficient_Channel_Attention_for_Deep_Convolutional_Neural_Networks_CVPR_2020_paper.html)

![FracMask-Former architecture](assets/FracMask_Former.png)

## Installation

Use Python 3.10. Install the PyTorch build for your CPU or CUDA environment and run `python -m pip install -r requirements.txt` from the repository root. The CUDA workflow was verified with PyTorch 2.9.0 and CUDA 13.0. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## Quick Start

Download [Sample_Data.zip](https://github.com/zhouyunfei505/FracMask-Former/releases/download/v1.0.0/Sample_Data.zip) and unpack it from the repository root. The archive contains two real patches per task. The examples demonstrate the workflow for functional testing. See the archive's attribution file for the [data source](https://www.kaggle.com/datasets/ethelzq/multidimensional-choledoch-database) and [CC BY-SA 4.0 terms](https://creativecommons.org/licenses/by-sa/4.0/).

```bash
mkdir -p data
unzip Sample_Data.zip -d data
SAMPLES=./data/Sample_Data
```

For fine-tuning, place the files from [Pretrained Models](#pretrained-models) in `weights/`. To use your own pretraining run, pass its `pretrain/last.pth` to `--pretrained`. Use a **fine-tuned** checkpoint for testing and prediction.

### MHCS segmentation

The training and test lists each contain a different patch. Prediction saves the segmentation mask, reference mask, pseudo-RGB preview, and a JSON summary.

```bash
S=outputs/quickstart/mhcs
python pretrain.py --dataset MHCS --root "$SAMPLES/MHCS" --sample-data \
  --output "$S/pretrain" --epochs 1 --batch-size 1 --workers 0 --warmup-epochs 1
python train_segmentation.py --root "$SAMPLES/MHCS" --sample-data \
  --pretrained weights/MHCS_pretrained.pth --output "$S/finetune" \
  --epochs 2 --batch-size 1 --workers 0 --warmup-epochs 1
python test_segmentation.py --root "$SAMPLES/MHCS" --sample-data \
  --checkpoint "$S/finetune/last.pth" --batch-size 1 --workers 0
python -m demos.predict --dataset MHCS --root "$SAMPLES/MHCS" --sample-data \
  --checkpoint "$S/finetune/last.pth" --output "$S/predictions"
```

### MHCC classification

The archive has one patch per class. The training demo uses both patches. The evaluation and prediction examples use the separate `inference.txt` list. Set `MHCC_CHECKPOINT` to an existing fine-tuned checkpoint if you have one. The fallback reuses the two training patches to check that the pipeline runs. Prediction writes class IDs, probabilities, and pseudo-RGB previews.

```bash
C=outputs/quickstart/mhcc
python pretrain.py --dataset MHCC --root "$SAMPLES/MHCC" --sample-data \
  --output "$C/pretrain" --epochs 1 --batch-size 1 --workers 0 --warmup-epochs 1
python train_classification.py --root "$SAMPLES/MHCC" --sample-data \
  --pretrained weights/MHCC_pretrained.pth --output "$C/finetune" \
  --epochs 1 --batch-size 1 --workers 0 --warmup-epochs 1
MHCC_CHECKPOINT=${MHCC_CHECKPOINT:-"$C/finetune/last.pth"}
python test_classification.py --root "$SAMPLES/MHCC" --sample-data --test-only \
  --test-manifest "$SAMPLES/MHCC/inference.txt" --checkpoint "$MHCC_CHECKPOINT" \
  --batch-size 1 --workers 0
python -m demos.predict --dataset MHCC --root "$SAMPLES/MHCC" --sample-data --test-only \
  --test-manifest "$SAMPLES/MHCC/inference.txt" --checkpoint "$MHCC_CHECKPOINT" \
  --output "$C/predictions"
```

Use the full datasets and the experiment settings below to evaluate the methods in the paper.

## Datasets

The paper evaluates six datasets. This repository implements data loading, training, and evaluation for MHCS and MHCC. The tables link to the original collections and publications.

### Segmentation

| Dataset | Task | Data access | Reference |
| --- | --- | --- | --- |
| MHCS (Microscopic Hyperspectral Choledoch Segmentation) | Segmentation | [Kaggle collection](https://www.kaggle.com/datasets/ethelzq/multidimensional-choledoch-database) · [Full ECNU database (registration and approval required)](https://bio-hsi.ecnu.edu.cn/) | [Zhang et al., *IEEE Access*, 2019](https://doi.org/10.1109/ACCESS.2019.2947470) |
| HP (Human Placenta) | Segmentation | [Zenodo dataset](https://zenodo.org/records/8045940) | [Puustinen et al., *Data in Brief*, 2023](https://doi.org/10.1016/j.dib.2023.109526) |
| HMI-LUSC (LUST) | Segmentation | [Figshare dataset](https://doi.org/10.6084/m9.figshare.30188080.v1) | [Yan et al., *Scientific Data*, 2026](https://doi.org/10.1038/s41597-026-06766-7) |

### Classification

| Dataset | Task | Data access | Reference |
| --- | --- | --- | --- |
| MHCC (Microscopic Hyperspectral Choledoch Classification) | Classification | [Kaggle collection](https://www.kaggle.com/datasets/ethelzq/multidimensional-choledoch-database) · [Full ECNU database (registration and approval required)](https://bio-hsi.ecnu.edu.cn/) | [Zhang et al., *IEEE Access*, 2019](https://doi.org/10.1109/ACCESS.2019.2947470) |
| PLGC (Precancerous Lesions of Gastric Cancer) | Classification | Request access from the original paper's corresponding author. | [Zhang et al., *Journal of Biophotonics*, 2022](https://doi.org/10.1002/jbio.202200163) |
| HistologyHSI-GB | Classification | [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/histologyhsi-gb/) · [Dataset DOI](https://doi.org/10.7937/Z1K6-VD17) | [Ortega et al., *Scientific Data*, 2024](https://doi.org/10.1038/s41597-024-03510-x) |

## Data preparation

MHCS needs hyperspectral cubes, paired binary segmentation masks, and train/test sample lists. MHCC needs hyperspectral cubes, class labels, and train/test sample lists. Store cubes as `256 × 256 × 60` (HWC) MAT arrays under the key `data`.

Set `--root` to the prepared dataset directory and use `fold_train.txt` and `fold_test.txt`. Keep existing sample assignments and pass manifests with other names via `--train-manifest` and `--test-manifest`. Use one sample ID per line, without a file extension. MHCC manifest entries include the class directory. The loader specifies the expected relative paths. [Dataset loader](datasets/medical_hsi.py)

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

| Dataset | Checkpoint | Download | Access Code |
| --- | --- | --- | --- |
| MHCS | `MHCS_pretrained.pth` | [Baidu Netdisk](https://pan.baidu.com/s/1kGg8_wbKAyYz1dPlQMQYEw?pwd=vvwx) | `vvwx` |
| MHCC | `MHCC_pretrained.pth` | [Baidu Netdisk](https://pan.baidu.com/s/1y224AzeH0EJDZJouE61fxA?pwd=y4y9) | `y4y9` |

Place the downloaded checkpoints in the repository's `weights/` directory and pass the matching path to the fine-tuning script with `--pretrained`. Each checkpoint contains the self-supervised FSSE and reconstruction decoder. Fine-tuning transfers the FSSE and trains the downstream modules.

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

Supply the appropriate pretrained file or a checkpoint from your own pretraining run. Both tasks fine-tune for 200 epochs by default. Each epoch saves `last.pth`. Use `--validation-manifest` to select `best.pth` by validation DSC for MHCS or validation OA for MHCC. [Experiment settings](configs/experiments.json)

### MHCS segmentation

The implementation uses cross-entropy and foreground Dice for MHCS. The manuscript describes class-averaged Dice. Evaluation reports DSC, IoU, and HD95.

```bash
python train_segmentation.py --root "$MHCS_ROOT" \
  --pretrained weights/MHCS_pretrained.pth --output runs/mhcs/finetune
python test_segmentation.py --root "$MHCS_ROOT" \
  --checkpoint runs/mhcs/finetune/last.pth
```

### MHCC classification

Evaluation reports overall accuracy (OA), average per-class accuracy (AA), and Cohen's kappa (Kappa).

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
mapfile -t DEMO_SAMPLES < "$D/data/fold_test.txt"
python -m demos.predict --dataset MHCC --root "$D/data" \
  --checkpoint "$D/finetune/last.pth" --sample "${DEMO_SAMPLES[@]}" --output "$D/predictions"
```

The prediction directory contains the reference classes, predictions, and class probabilities in `results.json`.

## Citation

Please cite Yunfei Zhou, Huan Liu, Wei Li, Geng Qin, Qingli Li, and Qian Du, *Fractional-Domain Masked Representation Learning for Medical Hyperspectral Imaging*. [FracMask-Former repository](https://github.com/zhouyunfei505/FracMask-Former)

## License

FracMask-Former source code is licensed under the [Apache License 2.0](LICENSE). Third-party code follows its respective licenses. See [NOTICE](NOTICE) for source attribution and modifications. Datasets and model weights are subject to their own terms.
