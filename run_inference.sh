#!/bin/bash
# Run DreamWaQ inference with Isaac Lab

if [ $# -eq 0 ]; then
    echo "Usage: $0 <checkpoint_path>"
    echo "Example: $0 logs/dreamwaq_Go1RoughTerrain_20231201_120000/final_model.pth"
    exit 1
fi

CHECKPOINT_PATH=$1

echo "Starting DreamWaQ inference with checkpoint: $CHECKPOINT_PATH"

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate issaclab_dw

# Set environment variables
export ISAAC_SIM_PATH="/home/lily-hcrlab/isaac_sim"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Run inference
python apps/play.py \
    --task Go1RoughTerrain \
    --checkpoint "$CHECKPOINT_PATH" \
    --num_envs 16 \
    --num_episodes 10 \
    --device cuda:0 \
    --render
