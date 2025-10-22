#!/usr/bin/env python3
"""
DreamWaQ Inference Script for Isaac Lab
Runs a trained DreamWaQ policy in Isaac Lab simulation environment.
"""

import os
import sys
import argparse
import torch
import numpy as np
import time

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.utils import configclass
    from isaaclab.utils.dict import update_dict
    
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
    parser = argparse.ArgumentParser(description="Play DreamWaQ policy in Isaac Lab")
    parser.add_argument("--task", type=str, default="Go1RoughTerrain", 
                       help="Isaac Lab task name")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument("--num_envs", type=int, default=16,
                       help="Number of parallel environments")
    parser.add_argument("--num_episodes", type=int, default=10,
                       help="Number of episodes to run")
    parser.add_argument("--headless", action="store_true",
                       help="Run in headless mode (no GUI)")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device to run on (cuda:0, cpu, etc.)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--render", action="store_true",
                       help="Enable rendering")
    parser.add_argument("--save_video", type=str, default=None,
                       help="Save video to file (e.g., 'output.mp4')")
    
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
    
    # Enable rendering if requested
    if args.render:
        env_cfg.sim.enable_rendering = True
    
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
    
    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    
    print(f"Loading checkpoint from {args.checkpoint}")
    agent.load_checkpoint(args.checkpoint)
    agent.eval()  # Set to evaluation mode
    
    return agent

def run_episode(env, agent, args, episode_num):
    """Run one episode."""
    if ISAAC_LAB_AVAILABLE:
        obs, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        print(f"Episode {episode_num + 1}: Starting...")
        
        while not done:
            # Get action from agent
            with torch.no_grad():
                action = agent.select_action(obs, deterministic=True)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward.mean().item()
            episode_length += 1
            
            # Check if episode is done
            done = terminated.any() or truncated.any()
            
            # Small delay for visualization
            if args.render:
                time.sleep(0.01)
    else:
        # Fallback environment (CartPole)
        obs, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        print(f"Episode {episode_num + 1}: Starting...")
        
        while not done:
            # Get action from agent
            with torch.no_grad():
                obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
                action = agent.select_action(obs_tensor, deterministic=True)
                action = action.argmax().item()
            
            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1
            obs = next_obs
            
            # Check if episode is done
            done = terminated or truncated
            
            # Small delay for visualization
            if args.render:
                time.sleep(0.01)
    
    print(f"Episode {episode_num + 1}: Reward = {episode_reward:.2f}, Length = {episode_length}")
    return episode_reward, episode_length

def play(args):
    """Main inference loop."""
    print("="*60)
    print("DREAMWAQ INFERENCE WITH ISAAC LAB")
    print("="*60)
    print(f"Task: {args.task}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Number of environments: {args.num_envs}")
    print(f"Number of episodes: {args.num_episodes}")
    print(f"Device: {args.device}")
    print(f"Headless: {args.headless}")
    print(f"Render: {args.render}")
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
    
    # Run episodes
    print("Starting inference...")
    total_rewards = []
    total_lengths = []
    
    for episode in range(args.num_episodes):
        reward, length = run_episode(env, agent, args, episode)
        total_rewards.append(reward)
        total_lengths.append(length)
    
    # Print summary
    print("\n" + "="*60)
    print("INFERENCE SUMMARY")
    print("="*60)
    print(f"Episodes completed: {args.num_episodes}")
    print(f"Average reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Average length: {np.mean(total_lengths):.2f} ± {np.std(total_lengths):.2f}")
    print(f"Best reward: {np.max(total_rewards):.2f}")
    print(f"Worst reward: {np.min(total_rewards):.2f}")
    print("="*60)
    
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
        play(args)
        return 0
    except Exception as e:
        print(f"Inference failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())