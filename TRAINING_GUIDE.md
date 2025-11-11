# Training Guide for LookOut on nuScenes

This guide explains how to train the LookOut model on the nuScenes mini dataset.

## Prerequisites

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

2. **Dataset setup**:
   - Ensure nuScenes mini dataset is located at: `/home/pratyush/ISyE_Research/datasets/unzipped/Nuscenes/v1.0-mini`
   - The dataset should contain:
     - `v1.0-mini/` folder with JSON metadata files
     - `samples/` folder with sensor data
     - `sweeps/` folder with sensor sweeps

## Configuration

The configuration file `config/config.yaml` is already set up for nuScenes mini:
- `data_root`: `/home/pratyush/ISyE_Research/datasets/unzipped/Nuscenes`
- `version`: `v1.0-mini`
- `train_split`: `mini_train` (8 scenes)
- `val_split`: `mini_val` (2 scenes)
- `batch_size`: 4 (reduced for mini dataset)

## Training

### Option 1: Using the training script directly

```bash
python scripts/train.py \
    --config config/config.yaml \
    --data_root /home/pratyush/ISyE_Research/datasets/unzipped/Nuscenes
```

### Option 2: Using the shell script

```bash
bash scripts/train_nuscenes.sh
```

### Option 3: Resume from checkpoint

```bash
python scripts/train.py \
    --config config/config.yaml \
    --data_root /home/pratyush/ISyE_Research/datasets/unzipped/Nuscenes \
    --resume checkpoints/latest_model.pth
```

## Dataset Details

### nuScenes Mini Splits

- **mini_train**: 8 scenes (scene-0061, scene-0553, scene-0655, scene-0757, scene-0796, scene-1077, scene-1094, scene-1100)
- **mini_val**: 2 scenes (scene-0103, scene-0916)

The splits are loaded from `nuScenes_splits.txt` which contains the official nuScenes splits.

### Data Format

Each sample contains:
- **Point cloud**: LiDAR point cloud from `LIDAR_TOP` sensor [N, 4] (x, y, z, intensity)
- **Agent histories**: Past positions for all agents [A, T_hist, 2] where T_hist=10 (1 second at 10Hz)
- **Agent futures**: Future positions for all agents [A, T_fut, 2] where T_fut=50 (5 seconds at 10Hz)
- **Ego state**: Current ego vehicle position [2]
- **Goal**: Target position for planning [2]
- **Agent sizes**: Width and length for each agent [A, 2]

### Agent Categories

The dataset filters for:
- Vehicles (cars, trucks, buses, etc.)
- Pedestrians
- Bicycles

## Training Process

The training process optimizes multiple objectives:

1. **Detection loss**: Object detection from LiDAR
2. **Forecasting loss**: 
   - Reconstruction loss (min over samples)
   - Diversity loss (based on planner reactions)
   - KL divergence loss
3. **Scoring loss**: Scenario probability calibration
4. **Planning loss**: Safety, comfort, and progress

## Monitoring Training

Training progress is logged to TensorBoard:

```bash
tensorboard --logdir runs/lookout
```

View at: http://localhost:6006

## Checkpoints

Checkpoints are saved to `checkpoints/`:
- `best_model.pth`: Best model based on validation loss
- `latest_model.pth`: Latest model after each epoch

## Troubleshooting

### Out of Memory

If you encounter CUDA out of memory errors:
- Reduce `batch_size` in `config/config.yaml`
- Reduce `num_workers` in data configuration
- Use gradient accumulation

### Dataset Loading Issues

- Verify the dataset path is correct
- Check that `nuScenes_splits.txt` is in the project root
- Ensure nuScenes devkit is properly installed

### Slow Training

- Reduce `num_workers` if data loading is the bottleneck
- Use smaller batch size
- Consider using fewer samples per scene

## Next Steps

After training on mini dataset:
1. Evaluate on validation set: `python scripts/evaluate.py --checkpoint checkpoints/best_model.pth --data_root /path/to/data`
2. Train on full dataset by changing splits to `train` and `val` in config
3. Fine-tune hyperparameters based on validation performance

## Notes

- The mini dataset is small (8 train scenes, 2 val scenes), so training will be quick but may overfit
- For production use, train on the full nuScenes dataset (700 train, 150 val scenes)
- The current implementation uses simplified components; production would use sparse convolutions, better trajectory parameterization, etc.


