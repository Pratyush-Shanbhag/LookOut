#!/bin/bash
# Training script for LookOut on nuScenes mini dataset
# Make sure to activate the conda environment first: conda activate lookout

# Activate conda environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lookout

# Fix CUDA_VISIBLE_DEVICES - ensure GPU 0 is visible
unset CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=0

# Verify CUDA (warn if not available but continue)
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" || echo "Warning: CUDA check failed, continuing anyway..."

# Start training
python scripts/train.py \
    --config config/config.yaml \
    --data_root /home/pratyush/ISyE_Research/datasets/unzipped/Nuscenes/v1.0-mini

