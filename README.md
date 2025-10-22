# DreamWaQ Isaac Lab Integration

This project integrates the DreamWaQ reinforcement learning algorithm with Isaac Lab for robotic simulation and training.

## Features

- **DreamWaQ Algorithm**: Model-based RL with world model and policy optimization
- **Isaac Lab Integration**: High-performance robotic simulation environment
- **Go1 Robot**: Quadruped robot simulation in rough terrain
- **Training & Inference**: Complete training and inference pipelines
- **Visualization**: Training metrics and reward component visualization

## Project Structure

```
DreamwaqIssacLab/
├── apps/                    # Main application scripts
│   ├── train.py            # Training script
│   └── play.py             # Inference script
├── configs/                # Configuration files
│   └── go1_rough_terrain.py # Go1 robot configuration
├── dreamwaq/               # DreamWaQ algorithm implementation
│   ├── __init__.py
│   └── dreamwaq.py         # Core algorithm
├── scripts/                # Utility scripts
│   ├── detailed_visualization.py
│   └── visualize_training.py
├── logs/                   # Training logs and checkpoints
├── assets/                 # Generated assets (plots, videos)
├── requirements.txt        # Python dependencies
├── setup_environment.sh   # Environment setup script
├── run_training.sh        # Training runner script
├── run_inference.sh       # Inference runner script
└── README.md              # This file
```

## Setup

### 1. Environment Setup

```bash
# Activate the conda environment
conda activate issaclab_dw

# Run the setup script
./setup_environment.sh
```

### 2. Manual Setup (if needed)

```bash
# Install Isaac Lab
pip install isaac-lab

# Install additional dependencies
pip install -r requirements.txt

# Set environment variables
export ISAAC_SIM_PATH="/home/lily-hcrlab/isaac_sim"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## Usage

### Training

```bash
# Quick training with default settings
./run_training.sh

# Or run training manually with custom parameters
python apps/train.py \
    --task Go1RoughTerrain \
    --num_envs 1024 \
    --num_steps 100000 \
    --save_interval 5000 \
    --log_interval 50 \
    --device cuda:0 \
    --headless
```

### Inference

```bash
# Run inference with a trained model
./run_inference.sh logs/dreamwaq_Go1RoughTerrain_20231201_120000/final_model.pth

# Or run inference manually
python apps/play.py \
    --task Go1RoughTerrain \
    --checkpoint path/to/checkpoint.pth \
    --num_envs 16 \
    --num_episodes 10 \
    --device cuda:0 \
    --render
```

### Visualization

```bash
# Visualize training results
python scripts/visualize_training.py

# Generate detailed training plots
python scripts/detailed_visualization.py
```

## Configuration

### Environment Configuration

The main environment configuration is in `configs/go1_rough_terrain.py`. Key parameters:

- **Robot**: Go1 quadruped robot
- **Terrain**: Rough terrain with varying difficulty
- **Observations**: Proprioception + height scanning
- **Actions**: Joint position targets
- **Rewards**: Velocity tracking, stability, efficiency

### DreamWaQ Configuration

The DreamWaQ algorithm can be configured in the training script:

- **World Model**: Learns environment dynamics
- **Policy**: Outputs actions given observations
- **Value Function**: Estimates state values
- **Replay Buffer**: Stores experience for training

## Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--num_envs` | 1024 | Number of parallel environments |
| `--num_steps` | 100000 | Total training steps |
| `--save_interval` | 5000 | Save checkpoint every N steps |
| `--log_interval` | 50 | Log metrics every N episodes |
| `--device` | cuda:0 | Device to run on |
| `--headless` | False | Run without GUI |

## Monitoring

Training progress can be monitored through:

1. **Console Output**: Real-time training metrics
2. **TensorBoard**: Detailed training curves
3. **Generated Plots**: Reward components and training metrics
4. **Log Files**: Stored in `logs/` directory

## Troubleshooting

### Common Issues

1. **Isaac Lab Import Error**: Make sure Isaac Lab is properly installed
2. **CUDA Out of Memory**: Reduce `--num_envs` or use CPU
3. **Missing Dependencies**: Run `./setup_environment.sh`
4. **Checkpoint Not Found**: Ensure checkpoint path is correct

### Environment Variables

```bash
export ISAAC_SIM_PATH="/home/lily-hcrlab/isaac_sim"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Acknowledgments

- Isaac Lab team for the simulation framework
- DreamWaQ algorithm implementation
- Go1 robot model and configuration
