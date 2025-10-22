#!/usr/bin/env python3
"""
Detailed Training Visualization for DreamWaQ
Shows all reward components and training metrics
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import glob

def load_training_data(log_dir):
    """Load training data from TensorBoard logs"""
    event_files = glob.glob(os.path.join(log_dir, "**/events.out.tfevents.*"), recursive=True)
    latest_file = max(event_files, key=os.path.getctime)
    
    ea = EventAccumulator(latest_file)
    ea.Reload()
    return ea

def plot_reward_components(ea, save_path=None):
    """Plot all reward components"""
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    fig.suptitle('DreamWaQ Training - Reward Components', fontsize=16)
    
    reward_components = [
        ('Episode/rew_tracking_lin_vel', 'Linear Velocity Tracking', axes[0, 0]),
        ('Episode/rew_tracking_ang_vel', 'Angular Velocity Tracking', axes[0, 1]),
        ('Episode/rew_orientation', 'Orientation', axes[0, 2]),
        ('Episode/rew_base_height', 'Base Height', axes[1, 0]),
        ('Episode/rew_lin_vel_z', 'Linear Velocity Z', axes[1, 1]),
        ('Episode/rew_ang_vel_xy', 'Angular Velocity XY', axes[1, 2]),
        ('Episode/rew_action_rate', 'Action Rate', axes[2, 0]),
        ('Episode/rew_smoothness', 'Smoothness', axes[2, 1]),
        ('Episode/rew_joint_power', 'Joint Power', axes[2, 2])
    ]
    
    for i, (tag, title, ax) in enumerate(reward_components):
        if tag in ea.Tags()['scalars']:
            data = ea.Scalars(tag)
            steps = [s.step for s in data]
            values = [s.value for s in data]
            ax.plot(steps, values, alpha=0.7, linewidth=1)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel('Training Steps')
            ax.set_ylabel('Reward')
            ax.grid(True, alpha=0.3)
            
            # Add final value annotation
            final_val = values[-1]
            ax.annotate(f'Final: {final_val:.3f}', 
                       xy=(steps[-1], final_val), 
                       xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                       fontsize=8)
        else:
            ax.text(0.5, 0.5, f'{title}\n(No data)', ha='center', va='center', transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Reward components plot saved to: {save_path}")
    plt.show()

def plot_training_metrics(ea, save_path=None):
    """Plot training metrics and losses"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('DreamWaQ Training - Metrics & Losses', fontsize=16)
    
    # Mean reward over time
    if 'Train/mean_reward' in ea.Tags()['scalars']:
        data = ea.Scalars('Train/mean_reward')
        steps = [s.step for s in data]
        values = [s.value for s in data]
        axes[0, 0].plot(steps, values, 'b-', linewidth=2)
        axes[0, 0].set_title('Mean Episode Reward')
        axes[0, 0].set_xlabel('Training Steps')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=values[-1], color='r', linestyle='--', alpha=0.7, label=f'Final: {values[-1]:.2f}')
        axes[0, 0].legend()
    
    # Episode length
    if 'Train/mean_episode_length' in ea.Tags()['scalars']:
        data = ea.Scalars('Train/mean_episode_length')
        steps = [s.step for s in data]
        values = [s.value for s in data]
        axes[0, 1].plot(steps, values, 'g-', linewidth=2)
        axes[0, 1].set_title('Mean Episode Length')
        axes[0, 1].set_xlabel('Training Steps')
        axes[0, 1].set_ylabel('Length')
        axes[0, 1].grid(True, alpha=0.3)
    
    # Value function loss
    if 'Loss/value_function' in ea.Tags()['scalars']:
        data = ea.Scalars('Loss/value_function')
        steps = [s.step for s in data]
        values = [s.value for s in data]
        axes[0, 2].plot(steps, values, 'r-', linewidth=2)
        axes[0, 2].set_title('Value Function Loss')
        axes[0, 2].set_xlabel('Training Steps')
        axes[0, 2].set_ylabel('Loss')
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_yscale('log')
    
    # Surrogate loss
    if 'Loss/surrogate' in ea.Tags()['scalars']:
        data = ea.Scalars('Loss/surrogate')
        steps = [s.step for s in data]
        values = [s.value for s in data]
        axes[1, 0].plot(steps, values, 'm-', linewidth=2)
        axes[1, 0].set_title('Surrogate Loss')
        axes[1, 0].set_xlabel('Training Steps')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_yscale('log')
    
    # Autoencoder loss
    if 'Loss/autoenc_function' in ea.Tags()['scalars']:
        data = ea.Scalars('Loss/autoenc_function')
        steps = [s.step for s in data]
        values = [s.value for s in data]
        axes[1, 1].plot(steps, values, 'orange', linewidth=2)
        axes[1, 1].set_title('Autoencoder Loss')
        axes[1, 1].set_xlabel('Training Steps')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_yscale('log')
    
    # Performance metrics
    if 'Perf/total_fps' in ea.Tags()['scalars']:
        data = ea.Scalars('Perf/total_fps')
        steps = [s.step for s in data]
        values = [s.value for s in data]
        axes[1, 2].plot(steps, values, 'purple', linewidth=2)
        axes[1, 2].set_title('Training FPS')
        axes[1, 2].set_xlabel('Training Steps')
        axes[1, 2].set_ylabel('FPS')
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training metrics plot saved to: {save_path}")
    plt.show()

def print_training_summary(ea):
    """Print a summary of training results"""
    print("\n" + "="*60)
    print("DREAMWAQ TRAINING SUMMARY")
    print("="*60)
    
    # Key metrics
    if 'Train/mean_reward' in ea.Tags()['scalars']:
        reward_data = ea.Scalars('Train/mean_reward')
        initial_reward = reward_data[0].value
        final_reward = reward_data[-1].value
        improvement = final_reward - initial_reward
        print(f"📈 Mean Episode Reward:")
        print(f"   Initial: {initial_reward:.2f}")
        print(f"   Final:   {final_reward:.2f}")
        print(f"   Improvement: {improvement:.2f} ({improvement/abs(initial_reward)*100:.1f}%)")
    
    if 'Train/mean_episode_length' in ea.Tags()['scalars']:
        length_data = ea.Scalars('Train/mean_episode_length')
        final_length = length_data[-1].value
        print(f"⏱️  Mean Episode Length: {final_length:.0f} steps")
    
    # Loss values
    if 'Loss/value_function' in ea.Tags()['scalars']:
        vf_loss = ea.Scalars('Loss/value_function')[-1].value
        print(f"🎯 Value Function Loss: {vf_loss:.4f}")
    
    if 'Loss/surrogate' in ea.Tags()['scalars']:
        surr_loss = ea.Scalars('Loss/surrogate')[-1].value
        print(f"🎯 Surrogate Loss: {surr_loss:.4f}")
    
    # Performance
    if 'Perf/total_fps' in ea.Tags()['scalars']:
        fps = ea.Scalars('Perf/total_fps')[-1].value
        print(f"⚡ Training FPS: {fps:.0f}")
    
    # Training progress
    total_steps = len(ea.Scalars('Train/mean_reward'))
    print(f"🔄 Training Iterations: {total_steps}")
    
    print("\n🎉 Training completed successfully!")
    print("="*60)

def main():
    log_dir = "/home/lily-hcrlab/DreamwaqIssacLab/logs/"
    
    print("Loading training data...")
    ea = load_training_data(log_dir)
    
    # Print summary
    print_training_summary(ea)
    
    # Create visualizations
    print("\nGenerating reward component plots...")
    plot_reward_components(ea, "/home/lily-hcrlab/DreamwaqIssacLab/assets/reward_components.png")
    
    print("\nGenerating training metrics plots...")
    plot_training_metrics(ea, "/home/lily-hcrlab/DreamwaqIssacLab/assets/training_metrics.png")
    
    print("\n✅ Visualization complete!")
    print("📊 Check the generated plots:")
    print("   - reward_components.png")
    print("   - training_metrics.png")

if __name__ == "__main__":
    main()
