# LookOut: Diverse Multi-Future Prediction and Planning for Self-Driving

This is a PyTorch implementation of the LookOut system described in the paper:

**LookOut: Diverse Multi-Future Prediction and Planning for Self-Driving**  
Alexander Cui, Sergio Casas, Abbas Sadat, Renjie Liao, Raquel Urtasun  
*Uber ATG, University of Toronto, California Institute of Technology*

Paper: [https://arxiv.org/pdf/2101.06547](https://arxiv.org/pdf/2101.06547)

## Overview

LookOut is an end-to-end autonomy system for self-driving vehicles that:

1. **Detects** objects in the scene using 3D voxel-based LiDAR detection
2. **Predicts** diverse, scene-consistent multi-agent future trajectories
3. **Scores** scenarios to estimate their probabilities
4. **Plans** contingency trajectories with shared short-term actions and long-term contingent plans

The key innovation is the diversity objective that explicitly rewards sampling future scenarios requiring distinct reactions from the self-driving vehicle, leading to safer and less conservative motion plans.

## Architecture

```
┌─────────────────┐
│   LiDAR Point   │
│     Clouds      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Voxel Detector │ ───► Detections (Vehicles, Pedestrians, Bicyclists)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│Diverse Forecaster│ ───► S diverse trajectory samples
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Scenario Scorer │ ───► Probabilities for each scenario
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│Contingency Planner│ ───► Shared action + Contingent plans
└─────────────────┘
```

## Installation

### Requirements

- Python 3.7+
- PyTorch 1.9.0+
- CUDA 10.2+ (for GPU support)

### Setup

```bash
# Clone the repository
cd LookOut

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Usage

### Configuration

Edit `config/config.yaml` to configure:
- Model parameters (detection, forecasting, scoring, planning)
- Training hyperparameters
- Data paths
- Device settings

### Training

```bash
python scripts/train.py \
    --config config/config.yaml \
    --data_root /path/to/dataset \
    [--resume /path/to/checkpoint.pth]
```

### Evaluation

```bash
python scripts/evaluate.py \
    --config config/config.yaml \
    --checkpoint /path/to/checkpoint.pth \
    --data_root /path/to/dataset \
    --split test \
    --output results.json
```

### Inference

```bash
python scripts/inference.py \
    --config config/config.yaml \
    --checkpoint /path/to/checkpoint.pth \
    [--point_cloud /path/to/pointcloud.pcd]
```

## Model Components

### 1. Voxel Detector (`lookout/models/detection.py`)

3D object detection from LiDAR point clouds using voxel-based feature extraction:
- Voxelizes point clouds into 3D grids
- Extracts features using 3D convolutions
- Detects vehicles, pedestrians, and bicyclists
- Outputs bounding boxes with class probabilities

### 2. Diverse Forecaster (`lookout/models/forecasting.py`)

Diverse multi-agent trajectory prediction:
- Encodes agent histories and interactions
- Uses CVAE to generate diverse trajectory samples
- Explicitly optimizes diversity based on distinct SDV reactions
- Produces S scene-consistent trajectory samples

### 3. Scenario Scorer (`lookout/models/scoring.py`)

Estimates probability of each future scenario:
- Takes agent encodings and predicted trajectories as input
- Outputs calibrated probabilities for each scenario
- Enables planner to balance likely vs. safety-critical scenarios

### 4. Contingency Planner (`lookout/models/planning.py`)

Motion planning with contingency handling:
- Plans short-term shared action (1 second)
- Plans long-term contingent trajectories for each scenario
- Optimizes for safety, comfort, and progress
- Avoids overly conservative behavior

## Data Format

The dataset should provide:
- **Point clouds**: LiDAR point clouds as `[N, 4]` arrays (x, y, z, intensity)
- **Agent histories**: `[A, T_hist, 2]` arrays of past positions
- **Agent futures**: `[A, T_fut, 2]` arrays of future positions (for training)
- **Ego state**: `[2]` current ego position
- **Goal**: `[2]` goal position
- **Agent sizes**: `[A, 2]` width and length for each agent

See `lookout/data/dataset.py` for the expected data format.

## Training

The training process optimizes multiple objectives:
1. **Detection loss**: Classification + regression for object detection
2. **Forecasting loss**: Reconstruction + diversity + KL divergence
3. **Scoring loss**: Probability calibration
4. **Planning loss**: Safety + comfort + progress

Loss weights can be configured in `config/config.yaml`.

## Evaluation Metrics

The system reports:
- **mAP**: Mean Average Precision for detection (IoU 0.5, 0.7)
- **SADE**: Scene Average Displacement Error (min, mean)
- **SASD**: Scene Average Scale Displacement (diversity metric)
- **Collision Rate**: Percentage of scenarios with collisions
- **Progress**: Distance traveled
- **Jerk/Acceleration**: Comfort metrics

## Implementation Notes

- The current implementation uses simplified versions of some components for clarity
- In production, you would use:
  - Sparse convolutions for efficient voxel processing
  - More sophisticated trajectory parameterization for planning
  - Proper NMS and matching for detection evaluation

## Implementation Verification

This implementation has been verified against the paper's specifications, including:
- ✅ Diversity objective based on distinct SDV reactions (not just trajectory distances)
- ✅ Scene-consistent joint distribution modeling
- ✅ Proper CVAE architecture with prior/posterior networks
- ✅ Correct loss formulation (reconstruction + diversity + KL)
- ✅ Contingency planning with shared actions and contingent plans

See `IMPLEMENTATION_VERIFICATION.md` for detailed verification notes.

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{cui2021lookout,
  title={LookOut: Diverse Multi-Future Prediction and Planning for Self-Driving},
  author={Cui, Alexander and Casas, Sergio and Sadat, Abbas and Liao, Renjie and Urtasun, Raquel},
  journal={arXiv preprint arXiv:2101.06547},
  year={2021}
}
```

## License

This implementation is provided for research purposes. Please refer to the original paper and dataset licenses for usage terms.

## Acknowledgments

This implementation is based on the LookOut paper by Uber ATG, University of Toronto, and Caltech.

