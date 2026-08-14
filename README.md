# Bio-ISP minimal training and evaluation code

This repository contains the minimal source code needed to train and evaluate
the Bio-ISP model on the MAI, ZRR, and MCR datasets. It also includes the
cross-camera ZRR-to-MAI evaluation used in the paper.

Datasets, trained checkpoints, generated images, and historical experiment
logs are not included.

## Project structure

```text
.
|-- train_MAI3.py
|-- train_ZRR3.py
|-- train_MCR3.py
|-- test_MAI.py
|-- test_ZRR.py
|-- test_MCR.py
|-- test_ZRR2MAI.py
|-- model/
|   `-- NetWork3.py
|-- datasets/
|   |-- ZRRMCRDataset.py
|   `-- MCRDataset.py
|-- Losses/
|   |-- wavelet_loss.py
|   |-- color_loss.py
|   `-- vgg_loss.py
`-- utils/
    |-- metrics.py
    `-- util.py
```

The PWC-Net alignment code and aligned ZRR evaluation are intentionally not
included in this minimal release.

## Environment

Python 3.10 or later is recommended. Install the CUDA-enabled PyTorch build
that matches your system first, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Training uses `torch.distributed` with the NCCL backend and therefore requires
a CUDA-capable Linux environment. Start even a single-GPU run with `torchrun`.
The VGG16 perceptual loss and LPIPS metric download pretrained weights on first
use unless those weights are already present in the PyTorch cache.

## Dataset list files

For MAI and ZRR, each list-file line must contain two space-separated paths:

```text
relative/path/to/input_raw relative/path/to/ground_truth_rgb
```

For MCR, each line must contain three paths:

```text
input_raw_path ground_truth_raw_path ground_truth_rgb_path
```

List-file paths may be absolute or relative to `--data_dir`. Dataset files are
not redistributed here; prepare them according to their official licenses.

## Training

MAI:

```bash
torchrun --standalone --nproc_per_node=4 train_MAI3.py \
  --data_dir /path/to/MAI \
  --train_list_file /path/to/MAI/train.txt \
  --test_list_file /path/to/MAI/val.txt \
  --result_dir outputs/MAI
```

ZRR:

```bash
torchrun --standalone --nproc_per_node=4 train_ZRR3.py \
  --data_dir /path/to/ZRR \
  --train_list_file /path/to/ZRR/train.txt \
  --test_list_file /path/to/ZRR/test.txt \
  --result_dir outputs/ZRR
```

MCR:

```bash
torchrun --standalone --nproc_per_node=4 train_MCR3.py \
  --data_dir /path/to/MCR \
  --train_list_file MCR_train_test_list.txt \
  --test_list_file MCR_test_list.txt \
  --result_dir outputs/MCR
```

Add `--resume` to continue from the checkpoint in the corresponding
`last_model` directory. Use `--nproc_per_node=1` for one GPU.

## Evaluation

MAI:

```bash
python test_MAI.py \
  --data_dir /path/to/MAI \
  --test_list_file /path/to/MAI/val.txt \
  --model /path/to/mai_checkpoint.pth
```

ZRR:

```bash
python test_ZRR.py \
  --data_dir /path/to/ZRR \
  --test_list_file /path/to/ZRR/test.txt \
  --model /path/to/zrr_checkpoint.pth
```

MCR:

```bash
python test_MCR.py \
  --data_dir /path/to/MCR \
  --test_list_file MCR_test_list.txt \
  --model /path/to/mcr_checkpoint.pth
```

Cross-camera evaluation, using a ZRR-trained checkpoint on MAI:

```bash
python test_ZRR2MAI.py \
  --data_dir /path/to/MAI \
  --test_list_file /path/to/MAI/val.txt \
  --model /path/to/zrr_checkpoint.pth
```

By default, evaluation logs and generated images are written under
`test_outputs/`. Use `--result_dir` to choose another location.

