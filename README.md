# GeoXPR — Satellite Imagery Segmentation & Tree Crown Detection

PyTorch deep learning pipeline developed during an internship at **GeoXPR** for semantic and instance segmentation of high-resolution multi-spectral satellite imagery (tropical forest canopy and individual tree crown detection).

## Key Highlights

- **Custom & Pretrained Architectures**: From-scratch **U-Net** (`src/models/unet.py`) and custom **Mask R-CNN** components with FPN, RPN, and RoI heads (`src/models/mask_rcnn/`), plus zero-shot **SAM** experiments (`src/qgis/segmentation_sam.py`).
- **Modular YAML-Driven Training**: Reproducible experiment configs (`src/configs/*.yaml`), dataset normalization statistics caching, custom **Dice + BCE** losses (`src/losses/dice_loss.py`), and geometric/photometric augmentations (`src/transforms/`).
- **Geospatial & Hardware-Aware Engineering**: Multi-spectral GeoTIFF patch extraction with `rasterio` and `albumentations` (`src/qgis/`), plus GPU thermal throttling safeguards during long runs (`src/hardware/manage_temp.py`).

## Repository Structure

```text
geoxpr/
├── src/
│   ├── train.py                # Main YAML-driven training entrypoint
│   ├── evaluate.py             # Evaluation, prediction plotting & model comparison
│   ├── paths.py                # Centralized project/data/weights/output paths
│   ├── requirements.txt        # Python dependencies
│   ├── configs/                # Experiment YAML configs (unet_tcd.yaml, deeplab.yaml, ...)
│   ├── datasets_custom/        # OAM-TCD dataset loader & mean/std computation
│   ├── models/
│   │   ├── unet.py             # Custom U-Net architecture
│   │   └── mask_rcnn/          # FPN, RPN, RoI & Mask R-CNN modules
│   ├── losses/                 # Custom Dice / BCE loss functions
│   ├── transforms/             # Geometric & graphic augmentation pipelines
│   ├── plot/                   # Prediction visualization & side-by-side comparison
│   ├── hardware/               # GPU temperature guard during training
│   └── qgis/                   # GeoTIFF patch dataset & SAM segmentation scripts
├── data/                       # Local datasets & model weights (gitignored)
└── outputs/                    # Saved figures and evaluation plots
```

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r src/requirements.txt
```

### 2. Train a Model

```bash
# Train U-Net on the OAM-TCD tree crown dataset using a YAML config
python3 src/train.py --config unet_tcd.yaml

# Train with the upgraded U-Net configuration
python3 src/train.py --config unet_tcd_upgraded.yaml
```

### 3. Evaluate & Visualize Predictions

```bash
# Plot predictions against ground truth masks
python3 src/evaluate.py --config unet_tcd.yaml --mode plot_prediction

# Compare two trained models side-by-side
python3 src/evaluate.py --config unet_tcd.yaml --config_bis unet_tcd_upgraded.yaml --mode compare_prediction

# Run dataset evaluation
python3 src/evaluate.py --config unet_tcd.yaml --mode evaluate
```
