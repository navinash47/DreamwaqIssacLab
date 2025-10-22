#!/usr/bin/env python3
"""
Training Visualization Script for DreamWaQ
Extracts and plots training metrics from TensorBoard logs
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import glob

def extract_tensorboard_data(log_dir):
    """Extract data from TensorBoard event files"""
    event_files = glob.glob(os.path.join(log_dir, "**/events.out.tfevents.*"), recursive=True)
    
    if not event_files:
        print(f"No TensorBoard event files found in {log_dir}")
        return None
    
    print(f"Found {len(event_files)} event files")
    
    # Load the most recent event file
    latest_file = max(event_files, key=os.path.getctime)
    print(f"Loading data from: {latest_file}")
    
    ea = EventAccumulator(latest_file)
    ea.Reload()
    
    return ea

def plot_training_metrics(ea, save_path=None):
    """Plot training metrics"""
    if ea is None:
        print("No data to plot")
        return
    
    # Get available scalar tags
    scalar_tags = ea.Tags()['scalars']
    print(f"Available metrics: {scalar_tags}")
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('DreamWaQ Training Results', fontsize=16)
    
    # Plot episode rewards
    if 'Episode/episode_reward' in scalar_tags:
        reward_data = ea.Scalars('Episode/episode_reward')
        steps = [s.step for s in reward_data]
        values = [s.value for s in reward_data]
        axes[0, 0].plot(steps, values, 'b-', alpha=0.7)
        axes[0, 0].set_title('Episode Reward')
        axes[0, 0].set_xlabel('Training Steps')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
    
    # Plot episode length
    if 'Episode/episode_length' in scalar_tags:
        length_data = ea.Scalars('Episode/episode_length')
        steps = [s.step for s in length_data]
        values = [s.value for s in length_data]
        axes[0, 1].plot(steps, values, 'g-', alpha=0.7)
        axes[0, 1].set_title('Episode Length')
        axes[0, 1].set_xlabel('Training Steps')
        axes[0, 1].set_ylabel('Length')
        axes[0, 1].grid(True, alpha=0.3)
    
    # Plot value function loss
    if 'Loss/value_function' in scalar_tags:
        vf_loss_data = ea.Scalars('Loss/value_function')
        steps = [s.step for s in vf_loss_data]
        values = [s.value for s in vf_loss_data]
        axes[1, 0].plot(steps, values, 'r-', alpha=0.7)
        axes[1, 0].set_title('Value Function Loss')
        axes[1, 0].set_xlabel('Training Steps')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot surrogate loss
    if 'Loss/surrogate' in scalar_tags:
        surr_loss_data = ea.Scalars('Loss/surrogate')
        steps = [s.step for s in surr_loss_data]
        values = [s.value for s in surr_loss_data]
        axes[1, 1].plot(steps, values, 'm-', alpha=0.7)
        axes[1, 1].set_title('Surrogate Loss')
        axes[1, 1].set_xlabel('Training Steps')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()

def main():
    log_dir = "/home/lily-hcrlab/DreamwaqIssacLab/logs/"
    
    print("=== DreamWaQ Training Visualization ===")
    print(f"Loading data from: {log_dir}")
    
    # Extract data
    ea = extract_tensorboard_data(log_dir)
    
    if ea is None:
        return
    
    # Print summary statistics
    print("\n=== Training Summary ===")
    scalar_tags = ea.Tags()['scalars']
    for tag in scalar_tags:
        data = ea.Scalars(tag)
        if data:
            values = [s.value for s in data]
            print(f"{tag}: {len(values)} data points, final value: {values[-1]:.4f}")
    
    # Create plots
    print("\n=== Generating Plots ===")
    plot_training_metrics(ea, save_path="/home/lily-hcrlab/DreamwaqIssacLab/assets/training_results.png")
    
    print("\n=== Visualization Complete ===")
    print("Check the generated plot: training_results.png")

if __name__ == "__main__":
    main()
