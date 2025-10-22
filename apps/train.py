#!/usr/bin/env python3
"""
DreamWaQ Training Script for Isaac Lab
Trains a DreamWaQ policy using Isaac Lab simulation environment.
"""

import os
import sys
import argparse
import torch
import numpy as np
from datetime import datetime

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.utils import configclass
    from isaaclab.utils.dict import update_dict
    from isaaclab.utils.io import dump_pickle, dump_yaml
    
    # Import our custom configuration
    from configs.go1_rough_terrain import Go1RoughTerrainCfg
    
    # Import DreamWaQ components
    from dreamwaq import DreamWaQ, DreamWaQConfig
    
    ISAAC_LAB_AVAILABLE = True
    print("✅ Isaac Lab is available and ready!")
except ImportError as e:
    print(f"❌ Isaac Lab not available: {e}")
    print("Falling back to simplified environment...")
    import gymnasium as gym
    ISAAC_LAB_AVAILABLE = False

# Always import DreamWaQ components (they should work regardless)
from dreamwaq import DreamWaQ, DreamWaQConfig

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train DreamWaQ policy in Isaac Lab")
    parser.add_argument("--task", type=str, default="Go1RoughTerrain", 
                       help="Isaac Lab task name")
    parser.add_argument("--num_envs", type=int, default=4096,
                       help="Number of parallel environments")
    parser.add_argument("--num_steps", type=int, default=1000000,
                       help="Total number of training steps")
    parser.add_argument("--save_interval", type=int, default=10000,
                       help="Save model every N steps")
    parser.add_argument("--log_interval", type=int, default=100,
                       help="Log metrics every N steps")
    parser.add_argument("--checkpoint", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--headless", action="store_true",
                       help="Run in headless mode (no GUI)")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device to run on (cuda:0, cpu, etc.)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    return parser.parse_args()

def setup_environment(args):
    """Set up the Isaac Lab environment."""
    if not ISAAC_LAB_AVAILABLE:
        print("Using fallback environment: CartPole-v1")
        env = gym.make("CartPole-v1")
        return env
    
    # Create environment configuration
    env_cfg = Go1RoughTerrainCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    
    # Create environment
    env = ManagerBasedRLEnv(cfg=env_cfg)
    
    return env

def setup_dreamwaq(env, args):
    """Set up the DreamWaQ algorithm."""
    # Get observation and action dimensions
    obs_dim = env.observation_space.shape[0]
    if hasattr(env.action_space, 'n'):
        action_dim = env.action_space.n
    else:
        action_dim = env.action_space.shape[0]
    
    # Create DreamWaQ configuration
    config = DreamWaQConfig(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=128 if not ISAAC_LAB_AVAILABLE else 512,
        latent_dim=16 if not ISAAC_LAB_AVAILABLE else 32,
        num_layers=2 if not ISAAC_LAB_AVAILABLE else 3,
        learning_rate=3e-4,
        batch_size=64 if not ISAAC_LAB_AVAILABLE else 256,
        buffer_size=10000 if not ISAAC_LAB_AVAILABLE else 1000000,
        gamma=0.99,
        tau=0.005,
        device=args.device,
    )
    
    # Create DreamWaQ agent
    agent = DreamWaQ(config)
    
    # Load checkpoint if provided
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"Loading checkpoint from {args.checkpoint}")
        agent.load_checkpoint(args.checkpoint)
    
    return agent

def train_episode(env, agent, args):
    """Train for one episode."""
    if ISAAC_LAB_AVAILABLE:
        obs, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        while True:
            # Get action from agent
            with torch.no_grad():
                action = agent.select_action(obs)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Store experience
            agent.store_transition(obs, action, reward, terminated, truncated)
            
            episode_reward += reward.mean().item()
            episode_length += 1
            
            # Check if episode is done
            if terminated.any() or truncated.any():
                break
    else:
        # Fallback environment (CartPole)
        obs, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        
        while True:
            # Get action from agent
            with torch.no_grad():
                obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
                action = agent.select_action(obs_tensor)
                action = action.argmax().item()
            
            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            # Store experience
            agent.store_transition(
                torch.tensor(obs, dtype=torch.float32).to(agent.device),
                torch.tensor(action, dtype=torch.float32).to(agent.device),
                torch.tensor(reward, dtype=torch.float32).to(agent.device),
                torch.tensor(terminated, dtype=torch.bool).to(agent.device),
                torch.tensor(truncated, dtype=torch.bool).to(agent.device)
            )
            
            episode_reward += reward
            episode_length += 1
            obs = next_obs
            
            # Check if episode is done
            if terminated or truncated:
                break
    
    return episode_reward, episode_length

def train(args):
    """Main training loop."""
    print("="*60)
    print("DREAMWAQ TRAINING WITH ISAAC LAB")
    print("="*60)
    print(f"Task: {args.task}")
    print(f"Number of environments: {args.num_envs}")
    print(f"Total steps: {args.num_steps}")
    print(f"Device: {args.device}")
    print(f"Headless: {args.headless}")
    print("="*60)
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Set up environment
    print("Setting up Isaac Lab environment...")
    env = setup_environment(args)
    
    # Set up DreamWaQ agent
    print("Setting up DreamWaQ agent...")
    agent = setup_dreamwaq(env, args)
    
    # Create log directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"logs/dreamwaq_{args.task}_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)
    
    # Training loop
    print("Starting training...")
    total_steps = 0
    episode_count = 0
    
    while total_steps < args.num_steps:
        # Train one episode
        episode_reward, episode_length = train_episode(env, agent, args)
        
        total_steps += episode_length * args.num_envs
        episode_count += 1
        
        # Log metrics
        if episode_count % args.log_interval == 0:
            print(f"Episode {episode_count}, Steps: {total_steps}, "
                  f"Reward: {episode_reward:.2f}, Length: {episode_length}")
        
        # Save checkpoint
        if total_steps % args.save_interval == 0:
            checkpoint_path = os.path.join(log_dir, f"checkpoint_{total_steps}.pth")
            agent.save_checkpoint(checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
    
    # Final save
    final_checkpoint = os.path.join(log_dir, "final_model.pth")
    agent.save_checkpoint(final_checkpoint)
    print(f"Training completed! Final model saved to: {final_checkpoint}")
    
    # Close environment
    env.close()

def main():
    """Main function."""
    args = parse_args()
    
    if not ISAAC_LAB_AVAILABLE:
        print("Isaac Lab is not available, using fallback environment.")
        print("This will use CartPole-v1 for testing DreamWaQ algorithm.")
        print("For full Isaac Lab functionality, install missing dependencies.")
    
    try:
        train(args)
        return 0
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())