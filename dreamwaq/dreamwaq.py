"""
DreamWaQ Algorithm Implementation
A model-based reinforcement learning algorithm with world model and policy optimization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import os

@dataclass
class DreamWaQConfig:
    """Configuration for DreamWaQ algorithm."""
    obs_dim: int
    action_dim: int
    hidden_dim: int = 512
    latent_dim: int = 32
    num_layers: int = 3
    learning_rate: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 1000000
    gamma: float = 0.99
    tau: float = 0.005
    device: str = "cuda:0"

class WorldModel(nn.Module):
    """World model that learns the environment dynamics."""
    
    def __init__(self, obs_dim: int, action_dim: int, latent_dim: int, hidden_dim: int):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        
        # Encoder: observation -> latent
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
        # Decoder: latent -> observation
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, obs_dim)
        )
        
        # Dynamics: latent + action -> next latent
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
        # Reward predictor: latent -> reward
        self.reward_predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Done predictor: latent -> done probability
        self.done_predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation to latent representation."""
        return self.encoder(obs)
    
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to observation."""
        return self.decoder(latent)
    
    def predict_next(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next latent state given current latent and action."""
        x = torch.cat([latent, action], dim=-1)
        return self.dynamics(x)
    
    def predict_reward(self, latent: torch.Tensor) -> torch.Tensor:
        """Predict reward from latent state."""
        return self.reward_predictor(latent)
    
    def predict_done(self, latent: torch.Tensor) -> torch.Tensor:
        """Predict done probability from latent state."""
        return self.done_predictor(latent)
    
    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the world model."""
        latent = self.encode(obs)
        next_latent = self.predict_next(latent, action)
        next_obs = self.decode(next_latent)
        reward = self.predict_reward(latent)
        done = self.predict_done(latent)
        return next_obs, reward, done, next_latent

class Policy(nn.Module):
    """Policy network that outputs actions given observations."""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int, num_layers: int = 3):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        layers = []
        layers.append(nn.Linear(obs_dim, hidden_dim))
        layers.append(nn.ReLU())
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        
        layers.append(nn.Linear(hidden_dim, action_dim))
        layers.append(nn.Tanh())  # Actions are typically bounded
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass through the policy network."""
        return self.network(obs)

class ValueFunction(nn.Module):
    """Value function that estimates state values."""
    
    def __init__(self, obs_dim: int, hidden_dim: int, num_layers: int = 3):
        super().__init__()
        self.obs_dim = obs_dim
        
        layers = []
        layers.append(nn.Linear(obs_dim, hidden_dim))
        layers.append(nn.ReLU())
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass through the value function."""
        return self.network(obs)

class ReplayBuffer:
    """Experience replay buffer for storing transitions."""
    
    def __init__(self, capacity: int, obs_dim: int, action_dim: int, device: str):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        
        # Initialize buffers
        self.obs = torch.zeros((capacity, obs_dim), device=device)
        self.actions = torch.zeros((capacity, action_dim), device=device)
        self.rewards = torch.zeros((capacity, 1), device=device)
        self.next_obs = torch.zeros((capacity, obs_dim), device=device)
        self.dones = torch.zeros((capacity, 1), device=device)
    
    def add(self, obs: torch.Tensor, action: torch.Tensor, reward: torch.Tensor, 
            next_obs: torch.Tensor, done: torch.Tensor):
        """Add a transition to the buffer."""
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample a batch of transitions."""
        indices = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.obs[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_obs[indices],
            self.dones[indices]
        )

class DreamWaQ:
    """DreamWaQ algorithm implementation."""
    
    def __init__(self, config: DreamWaQConfig):
        self.config = config
        self.device = torch.device(config.device)
        
        # Initialize networks
        self.world_model = WorldModel(
            config.obs_dim, config.action_dim, config.latent_dim, config.hidden_dim
        ).to(self.device)
        
        self.policy = Policy(
            config.obs_dim, config.action_dim, config.hidden_dim, config.num_layers
        ).to(self.device)
        
        self.value_function = ValueFunction(
            config.obs_dim, config.hidden_dim, config.num_layers
        ).to(self.device)
        
        # Target networks for stable learning
        self.target_value_function = ValueFunction(
            config.obs_dim, config.hidden_dim, config.num_layers
        ).to(self.device)
        self.target_value_function.load_state_dict(self.value_function.state_dict())
        
        # Optimizers
        self.world_model_optimizer = optim.Adam(
            self.world_model.parameters(), lr=config.learning_rate
        )
        self.policy_optimizer = optim.Adam(
            self.policy.parameters(), lr=config.learning_rate
        )
        self.value_optimizer = optim.Adam(
            self.value_function.parameters(), lr=config.learning_rate
        )
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            config.buffer_size, config.obs_dim, config.action_dim, self.device
        )
        
        # Training step counter
        self.step_count = 0
    
    def select_action(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Select an action given an observation."""
        with torch.no_grad():
            if deterministic:
                return self.policy(obs)
            else:
                # Add noise for exploration during training
                action = self.policy(obs)
                noise = torch.randn_like(action) * 0.1
                return torch.clamp(action + noise, -1.0, 1.0)
    
    def store_transition(self, obs: torch.Tensor, action: torch.Tensor, 
                       reward: torch.Tensor, terminated: torch.Tensor, truncated: torch.Tensor):
        """Store a transition in the replay buffer."""
        # Convert to proper format
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)
        if reward.dim() == 0:
            reward = reward.unsqueeze(0).unsqueeze(-1)
        if terminated.dim() == 0:
            terminated = terminated.unsqueeze(0).unsqueeze(-1)
        
        # For now, we'll use the same obs as next_obs (this should be improved)
        self.replay_buffer.add(obs, action, reward, obs, terminated)
    
    def train_world_model(self, batch_size: int) -> Dict[str, float]:
        """Train the world model on a batch of transitions."""
        if self.replay_buffer.size < batch_size:
            return {}
        
        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(batch_size)
        
        # Forward pass through world model
        pred_next_obs, pred_rewards, pred_dones, _ = self.world_model(obs, actions)
        
        # Compute losses
        obs_loss = nn.MSELoss()(pred_next_obs, next_obs)
        reward_loss = nn.MSELoss()(pred_rewards, rewards)
        done_loss = nn.BCELoss()(pred_dones, dones.float())
        
        total_loss = obs_loss + reward_loss + done_loss
        
        # Backward pass
        self.world_model_optimizer.zero_grad()
        total_loss.backward()
        self.world_model_optimizer.step()
        
        return {
            "world_model/obs_loss": obs_loss.item(),
            "world_model/reward_loss": reward_loss.item(),
            "world_model/done_loss": done_loss.item(),
            "world_model/total_loss": total_loss.item()
        }
    
    def train_policy(self, batch_size: int) -> Dict[str, float]:
        """Train the policy using the world model."""
        if self.replay_buffer.size < batch_size:
            return {}
        
        obs, _, _, _, _ = self.replay_buffer.sample(batch_size)
        
        # Get actions from policy
        actions = self.policy(obs)
        
        # Predict next states and rewards using world model
        _, rewards, _, _ = self.world_model(obs, actions)
        next_values = self.target_value_function(obs)  # Simplified
        
        # Compute policy loss (simplified REINFORCE)
        values = self.value_function(obs)
        policy_loss = -rewards.mean()  # Simplified
        
        # Only train if loss requires gradients
        if policy_loss.requires_grad:
            # Backward pass
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()
        
        return {
            "policy/loss": policy_loss.item(),
            "policy/reward": rewards.mean().item()
        }
    
    def train_value_function(self, batch_size: int) -> Dict[str, float]:
        """Train the value function."""
        if self.replay_buffer.size < batch_size:
            return {}
        
        obs, _, rewards, _, _ = self.replay_buffer.sample(batch_size)
        
        # Compute target values
        with torch.no_grad():
            target_values = rewards + self.config.gamma * self.target_value_function(obs)
        
        # Compute value loss
        values = self.value_function(obs)
        value_loss = nn.MSELoss()(values, target_values)
        
        # Backward pass
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()
        
        # Update target network
        for param, target_param in zip(self.value_function.parameters(), 
                                     self.target_value_function.parameters()):
            target_param.data.copy_(
                self.config.tau * param.data + (1 - self.config.tau) * target_param.data
            )
        
        return {
            "value/loss": value_loss.item(),
            "value/target": target_values.mean().item()
        }
    
    def train(self, batch_size: int) -> Dict[str, float]:
        """Perform one training step."""
        self.step_count += 1
        
        # Train all components
        world_model_losses = self.train_world_model(batch_size)
        policy_losses = self.train_policy(batch_size)
        value_losses = self.train_value_function(batch_size)
        
        # Combine all losses
        all_losses = {**world_model_losses, **policy_losses, **value_losses}
        return all_losses
    
    def eval(self):
        """Set networks to evaluation mode."""
        self.world_model.eval()
        self.policy.eval()
        self.value_function.eval()
        self.target_value_function.eval()
    
    def train_mode(self):
        """Set networks to training mode."""
        self.world_model.train()
        self.policy.train()
        self.value_function.train()
        self.target_value_function.train()
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'world_model': self.world_model.state_dict(),
            'policy': self.policy.state_dict(),
            'value_function': self.value_function.state_dict(),
            'target_value_function': self.target_value_function.state_dict(),
            'world_model_optimizer': self.world_model_optimizer.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'value_optimizer': self.value_optimizer.state_dict(),
            'step_count': self.step_count,
            'config': self.config
        }, path)
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.world_model.load_state_dict(checkpoint['world_model'])
        self.policy.load_state_dict(checkpoint['policy'])
        self.value_function.load_state_dict(checkpoint['value_function'])
        self.target_value_function.load_state_dict(checkpoint['target_value_function'])
        
        self.world_model_optimizer.load_state_dict(checkpoint['world_model_optimizer'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
        self.value_optimizer.load_state_dict(checkpoint['value_optimizer'])
        
        self.step_count = checkpoint['step_count']
