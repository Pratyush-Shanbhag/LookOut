# Environment Setup for LookOut

This project uses a separate conda environment to keep dependencies isolated.

## Quick Setup

Run the setup script:

```bash
bash setup_conda_env.sh
```

This will:
1. Create a new conda environment named `lookout`
2. Install Python 3.9
3. Install PyTorch with CUDA support
4. Install all required dependencies from `requirements.txt`
5. Install the LookOut package in development mode

## Manual Setup

If you prefer to set up manually:

```bash
# Create environment
conda create -n lookout python=3.9 -y

# Activate environment
conda activate lookout

# Install PyTorch with CUDA (adjust CUDA version as needed)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# Install other dependencies
pip install -r requirements.txt

# Install LookOut package
pip install -e .
```

## Verify Installation

```bash
# Activate environment
conda activate lookout

# Check PyTorch and CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# Check nuScenes devkit
python -c "from nuscenes import NuScenes; print('nuScenes devkit installed successfully')"
```

## Using the Environment

After setup, always activate the environment before training:

```bash
conda activate lookout
python scripts/train.py --config config/config.yaml --data_root /path/to/data
```

## Dependencies

The environment includes:
- **PyTorch**: Deep learning framework with CUDA support
- **nuscenes-devkit**: For loading nuScenes dataset
- **pyquaternion**: For quaternion operations
- **Other utilities**: numpy, scipy, matplotlib, tqdm, pyyaml, tensorboard, scikit-learn

## Notes

- The environment uses Python 3.9 for compatibility
- PyTorch is installed with CUDA 11.8 support (adjust if you have a different CUDA version)
- All dependencies are listed in `requirements.txt`
- The package is installed in development mode (`-e`) so code changes take effect immediately


