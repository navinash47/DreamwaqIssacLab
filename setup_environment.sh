#!/bin/bash
# Setup script for DreamWaQ Isaac Lab environment

echo "Setting up DreamWaQ Isaac Lab environment..."

# Activate conda environment
echo "Activating conda environment: issaclab_dw"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate issaclab_dw

# Check if Isaac Lab is installed
echo "Checking Isaac Lab installation..."
python -c "import omni.isaac.lab" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Isaac Lab not found. Installing..."
    pip install isaac-lab
else
    echo "Isaac Lab is already installed."
fi

# Install additional dependencies
echo "Installing additional dependencies..."
pip install torch torchvision torchaudio
pip install numpy matplotlib tensorboard
pip install gymnasium

# Create necessary directories
echo "Creating necessary directories..."
mkdir -p logs
mkdir -p assets
mkdir -p checkpoints

# Set environment variables
export ISAAC_SIM_PATH="/home/lily-hcrlab/isaac_sim"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "Environment setup complete!"
echo "To run training: python apps/train.py"
echo "To run inference: python apps/play.py --checkpoint path/to/checkpoint.pth"
