#!/bin/bash
# Setup script for LookOut conda environment

ENV_NAME="lookout"
PYTHON_VERSION="3.9"

echo "Creating conda environment: $ENV_NAME with Python $PYTHON_VERSION"

# Create conda environment
conda create -n $ENV_NAME python=$PYTHON_VERSION -y

# Activate environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $ENV_NAME

echo "Installing PyTorch with CUDA support..."
# Install PyTorch with CUDA (adjust CUDA version as needed)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

echo "Installing other dependencies..."
# Install other requirements
pip install -r requirements.txt

echo "Installing LookOut package in development mode..."
pip install -e .

echo ""
echo "Setup complete! To activate the environment, run:"
echo "  conda activate $ENV_NAME"
echo ""
echo "To verify installation:"
echo "  python -c 'import torch; print(f\"PyTorch: {torch.__version__}\"); print(f\"CUDA available: {torch.cuda.is_available()}\")'"
echo "  python -c 'from nuscenes import NuScenes; print(\"nuScenes devkit installed\")'"


