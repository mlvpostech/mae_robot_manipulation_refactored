# MAE Image Representation Learning for Robust Robot Manipulation

This system leverages MAE (Masked Autoencoder)-based pre-training to alleviate the data scarcity problem in vision-based imitation learning, enabling the robot to learn stable and rich representations for manipulation tasks. It follows a two-phase approach: (1) **pre-training** a ViT backbone on demonstration videos, then (2) **downstream** fine-tuning where the backbone is either frozen or only partially updated, achieving high action prediction performance even with a small amount of task-specific data. Through MAE-based reconstruction learning, the model comprehensively captures object locations, scene structure, and temporal flow, providing more effective sequence representations compared to conventional contrastive learning.

---
## Environment Setup
Create a virtual environment and install Python packages:
```bash
conda create -n robot_mae python=3.10
conda activate robot_mae
pip install -r requirements.txt
```
- Tested with Python 3.10
- Install a version of PyTorch compatible with your Python version and hardware as needed

## Data Setup
The data used for testing follows the dataset from:

> [**Visual Imitation Made Easy**](https://arxiv.org/pdf/2008.04899)  
> [CoRL 2020](https://www.robot-learning.org/)

For custom data, organize your data directory as follows:
```bash
./
└── data/
    └── test/
        └── TESTGH000000_frames/
            └── images/
                ├── frame_000001.jpg
                ├── frame_000002.jpg
                ├── frame_000003.jpg
                └── ...
    └── train/
        └── ...
    └── val/
        └── ...
```

## Training and Evaluation
### (1) Pre-training
1. Set `root_dir`, `train_dir`, and `val_dir` in the `params` dictionary of `pretrain_mae.py`

    1.1 `train_layer_num`: Defaults to 11; specifies layers to freeze. (e.g., setting to 11 trains up to layer 10 and freezes the rest)
2. Run `pretrain_mae.py` to train the model
3. After training, model weights are saved to the path specified by `save_dir` in the `params` dictionary

    3.1 Training and evaluation progress can be monitored via Wandb

### Detailed Configuration
Each option can be adjusted by modifying the `params` dictionary in `pretrain_mae.py`

(e.g., `epochs`, `patch_size`, `mask_ratio`, etc.)

### (2) Downstream Training
1. Set data paths: configure `train_dir`, `val_dir`, and `test_dir` arguments in `downstream_train_mae.py`
2. Set pre-training path: configure the `pretrain_path` argument in `downstream_train_mae.py`
3. Run `downstream_train_mae.py` to train the model

    3.1 Training and evaluation progress can be monitored via Wandb
4. After training, per-image evaluation results can be visually inspected in the `./results` folder

## Acknowledgement
This repository is based on the codebase from [Visual-Imitation-Made-Easy](https://github.com/sarahisyoung/Visual-Imitation-Made-Easy/). Thanks for their excellent work.

## Contributors
Original authors: [Hong Yeonju](https://github.com/lightorange0v0), [Lee Sungjae](https://github.com/ubless607).  
