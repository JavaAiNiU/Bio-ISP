# Bio-ISP

This repository provides the official PyTorch implementation of the paper:

> **From RAW Signals to Perceptual Color: Feedback-Guided Unfolding for RAW-to-sRGB Rendering**

Bio-ISP is a feedback-guided deep unfolding network for RAW-to-sRGB rendering. The model incorporates human-visual-system-inspired luminance and opponent-color priors and jointly refines illumination and color representations. This repository contains the minimal code required to train and evaluate Bio-ISP on the datasets used in the paper, including the ZRR-to-MAI cross-camera experiment.

The datasets, pretrained checkpoints, generated images, and experiment logs are not distributed in this repository.

## Datasets

The experiments in the paper use three datasets:

| Dataset | Task | Data used in the paper |
| --- | --- | --- |
| **ZRR** (Zurich RAW-to-RGB) | RAW-to-sRGB rendering | 10-bit Huawei P20 RAW inputs paired with Canon DSLR sRGB targets; 46.8k training pairs and 1.2k evaluation pairs |
| **MAI** | RAW-to-sRGB rendering | 12-bit Sony IMX586 RAW inputs mapped to the color distribution of Fujifilm cameras; a 9:1 split containing approximately 21.7k training pairs and 2.4k evaluation pairs |
| **MCR** | Low-light RAW restoration | 4,980 indoor and outdoor images at 1280 x 1024 resolution, captured with different exposure times |

Please obtain each dataset from its official source and comply with its license. Keep the original MCR filenames because the data loader extracts exposure information from them.

## Repository structure

```text
Bio-ISP/
|-- train_MAI3.py          # Train on MAI
|-- train_ZRR3.py          # Train on ZRR
|-- train_MCR3.py          # Train on MCR
|-- test_MAI.py            # Evaluate on MAI
|-- test_ZRR.py            # Evaluate on ZRR
|-- test_MCR.py            # Evaluate on MCR
|-- test_ZRR2MAI.py        # Train on ZRR, test on MAI
|-- model/
|   `-- NetWork3.py        # Bio-ISP network
|-- datasets/              # Dataset loaders
|-- Losses/                # Training losses
`-- utils/                 # Metrics and utilities
```

The PWC-Net alignment code and aligned ZRR evaluation are not included in this minimal release.

## Installation

Python 3.10 or later is recommended. Training uses PyTorch distributed data parallelism with the NCCL backend, so a CUDA-capable Linux environment is required.

```bash
git clone https://github.com/JavaAiNiU/Bio-ISP.git
cd Bio-ISP

conda create -n bio-isp python=3.10 -y
conda activate bio-isp
```

Install the CUDA-enabled PyTorch build appropriate for your system, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The perceptual loss and LPIPS evaluation may download pretrained weights on first use. An internet connection is therefore required unless the weights are already available in the PyTorch cache.

## Data preparation

The scripts receive a dataset root through `--data_dir` and text files describing the train and evaluation splits.

For MAI and ZRR, each line must contain the RAW input and its sRGB target, separated by a space:

```text
relative/path/to/input_raw.png relative/path/to/ground_truth_rgb.png
```

For MCR, each line must contain the low-light RAW input, reference RAW image, and reference RGB image:

```text
relative/path/to/input_raw.png relative/path/to/ground_truth_raw.png relative/path/to/ground_truth_rgb.png
```

Paths inside a list file are resolved relative to `--data_dir`. The list file itself can be specified using either an absolute path or a path relative to `--data_dir`.

An example layout is:

```text
/path/to/MAI/
|-- train.txt
|-- test.txt
`-- images/
```

## Training

All training entry points use `torchrun`, including single-GPU training. Use `--nproc_per_node=1` for one GPU and increase it to the number of GPUs for multi-GPU training.

### MAI

```bash
torchrun --standalone --nproc_per_node=1 train_MAI3.py \
  --data_dir /path/to/MAI \
  --train_list_file train.txt \
  --test_list_file test.txt \
  --result_dir outputs/MAI
```

### ZRR

```bash
torchrun --standalone --nproc_per_node=1 train_ZRR3.py \
  --data_dir /path/to/ZRR \
  --train_list_file train.txt \
  --test_list_file test.txt \
  --result_dir outputs/ZRR
```

### MCR

```bash
torchrun --standalone --nproc_per_node=1 train_MCR3.py \
  --data_dir /path/to/MCR \
  --train_list_file train.txt \
  --test_list_file test.txt \
  --result_dir outputs/MCR
```

The training scripts write checkpoints, logs, and TensorBoard files below `--result_dir`. Add `--resume` to continue from the most recent checkpoint in the generated `last_model` directory. Other training options can be inspected with, for example:

```bash
python train_MAI3.py --help
```

## Evaluation

Pass a trained `.pth` checkpoint to `--model`.

### MAI

```bash
python test_MAI.py \
  --data_dir /path/to/MAI \
  --test_list_file test.txt \
  --model /path/to/mai_checkpoint.pth \
  --result_dir test_outputs/MAI
```

### ZRR

```bash
python test_ZRR.py \
  --data_dir /path/to/ZRR \
  --test_list_file test.txt \
  --model /path/to/zrr_checkpoint.pth \
  --result_dir test_outputs/ZRR
```

### MCR

```bash
python test_MCR.py \
  --data_dir /path/to/MCR \
  --test_list_file test.txt \
  --model /path/to/mcr_checkpoint.pth \
  --result_dir test_outputs/MCR
```

### Cross-camera evaluation: ZRR to MAI

The following command evaluates a checkpoint trained on ZRR directly on the MAI test set without fine-tuning:

```bash
python test_ZRR2MAI.py \
  --data_dir /path/to/MAI \
  --test_list_file test.txt \
  --model /path/to/zrr_checkpoint.pth \
  --result_dir test_outputs/ZRR2MAI
```

Evaluation metrics are written to `<result_dir>/logs/test.log`, and rendered images are saved under `<result_dir>/images/`.

## Citation

If you find this work useful, please cite the paper. The BibTeX entry will be added after publication.

