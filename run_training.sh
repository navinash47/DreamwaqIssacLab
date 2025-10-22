#!/bin/bash
# Run DreamWaQ training with Isaac Lab

echo "Starting DreamWaQ training..."

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate issaclab_dw

# Set environment variables
export ISAAC_SIM_PATH="/home/lily-hcrlab/isaac_sim"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Run training
python apps/train.py \
    --task Go1RoughTerrain \
    --num_envs 1024 \
    --num_steps 100000 \
    --save_interval 5000 \
    --log_interval 50 \
    --device cuda:0 \
    --headless
