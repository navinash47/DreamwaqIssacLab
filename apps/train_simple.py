#!/usr/bin/env python3
"""
Simplified DreamWaQ Training Script
Trains a DreamWaQ policy with a basic environment for testing.
"""

import os
import sys
import argparse
import torch
import numpy as np
from datetime import datetime
import gymnasium as gym

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import DreamWaQ components
from dreamwaq import DreamWaQ, DreamWaQConfig

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train DreamWaQ policy (simplified)")
    parser.add_argument("--task", type=str, default="CartPole-v1", 
                       help="Environment name")
    parser.add_argument("--num_steps", type=int, default=10000,
                       help="Total number of training steps")
    parser.add_argument("--save_interval", type=int, default=2000,
                       help="Save model every N steps")
    parser.add_argument("--log_interval", type=int, default=100,
                       help="Log metrics every N steps")
    parser.add_argument("--checkpoint", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device to run on (cuda:0, cpu, etc.)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    return parser.parse_args()

def setup_environment(args):
    """Set up a simple gym environment for testing."""
    env = gym.make(args.task)
    return env

def setup_dreamwaq(env, args):
    """Set up the DreamWaQ algorithm."""
    # Get observation and action dimensions
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n if hasattr(env.action_space, 'n') else env.action_space.shape[0]
    
    # Create DreamWaQ configuration
    config = DreamWaQConfig(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=128,
        latent_dim=16,
        num_layers=2,
        learning_rate=3e-4,
        batch_size=64,
        buffer_size=10000,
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
    obs, _ = env.reset()
    episode_reward = 0
    episode_length = 0
    
    while True:
        # Get action from agent
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
            action = agent.select_action(obs_tensor)
            if hasattr(env.action_space, 'n'):
                action = action.argmax().item()
            else:
                action = action.squeeze().cpu().numpy()
        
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
    print("DREAMWAQ TRAINING (SIMPLIFIED)")
    print("="*60)
    print(f"Task: {args.task}")
    print(f"Total steps: {args.num_steps}")
    print(f"Device: {args.device}")
    print("="*60)
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Set up environment
    print("Setting up environment...")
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
        
        total_steps += episode_length
        episode_count += 1
        
        # Train the agent
        if agent.replay_buffer.size >= agent.config.batch_size:
            losses = agent.train(agent.config.batch_size)
            if episode_count % args.log_interval == 0:
                print(f"Episode {episode_count}, Steps: {total_steps}, "
                      f"Reward: {episode_reward:.2f}, Length: {episode_length}")
                if losses:
                    print(f"  Losses: {losses}")
        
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
