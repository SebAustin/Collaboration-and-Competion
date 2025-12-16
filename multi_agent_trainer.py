"""
Multi-Agent Training Utilities
Shared utilities for score tracking, visualization, and checkpoint management.
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import os


def track_scores(scores, scores_window, window_size=100):
    """Track scores and compute moving average.
    
    Params
    ======
        scores (list): list of episode scores
        scores_window (deque): deque for moving window
        window_size (int): size of moving window
    
    Returns
    =======
        avg_score (float): average score over window
    """
    scores_window.append(scores)
    avg_score = np.mean(scores_window)
    return avg_score


def plot_training_scores(scores, title="Training Progress", target_score=None, 
                         window_size=100, save_path=None):
    """Plot training scores with moving average.
    
    Params
    ======
        scores (list): list of episode scores
        title (str): plot title
        target_score (float): target score to plot as horizontal line
        window_size (int): window size for moving average
        save_path (str): path to save plot (optional)
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot raw scores
    ax.plot(scores, alpha=0.3, label='Score per Episode', color='blue')
    
    # Plot moving average
    if len(scores) >= window_size:
        moving_avg = []
        for i in range(len(scores)):
            if i >= window_size - 1:
                moving_avg.append(np.mean(scores[i-(window_size-1):i+1]))
            else:
                moving_avg.append(np.mean(scores[:i+1]))
        ax.plot(moving_avg, linewidth=2, label=f'{window_size}-Episode Moving Average', color='orange')
    
    # Target line
    if target_score is not None:
        ax.axhline(y=target_score, color='r', linestyle='--', linewidth=2, 
                   label=f'Target Score ({target_score})')
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()
    
    # Print statistics
    print(f"\nTraining Statistics:")
    print(f"  Total Episodes: {len(scores)}")
    print(f"  Best Score: {np.max(scores):.3f}")
    if len(scores) >= window_size:
        print(f"  Final {window_size}-Episode Average: {np.mean(scores[-window_size:]):.3f}")
    else:
        print(f"  Average Score: {np.mean(scores):.3f}")


def plot_multi_agent_scores(goalie_scores, striker_scores, title="Multi-Agent Training Progress",
                            window_size=100, save_path=None):
    """Plot scores for multiple agent types (e.g., goalies and strikers).
    
    Params
    ======
        goalie_scores (list): list of goalie episode scores
        striker_scores (list): list of striker episode scores
        title (str): plot title
        window_size (int): window size for moving average
        save_path (str): path to save plot (optional)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
    
    # Plot goalie scores
    ax1.plot(goalie_scores, alpha=0.3, label='Episode Score', color='blue')
    if len(goalie_scores) >= window_size:
        moving_avg_g = [np.mean(goalie_scores[max(0, i-window_size):i+1]) 
                        for i in range(len(goalie_scores))]
        ax1.plot(moving_avg_g, linewidth=2, label=f'{window_size}-Episode Moving Average', color='darkblue')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Score')
    ax1.set_title('Goalie Team Scores')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot striker scores
    ax2.plot(striker_scores, alpha=0.3, label='Episode Score', color='orange')
    if len(striker_scores) >= window_size:
        moving_avg_s = [np.mean(striker_scores[max(0, i-window_size):i+1]) 
                        for i in range(len(striker_scores))]
        ax2.plot(moving_avg_s, linewidth=2, label=f'{window_size}-Episode Moving Average', color='darkorange')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Score')
    ax2.set_title('Striker Team Scores')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()
    
    print(f'\nFinal {window_size}-episode average:')
    if len(goalie_scores) >= window_size:
        print(f'  Goalies:  {np.mean(goalie_scores[-window_size:]):.3f}')
    else:
        print(f'  Goalies:  {np.mean(goalie_scores):.3f}')
    if len(striker_scores) >= window_size:
        print(f'  Strikers: {np.mean(striker_scores[-window_size:]):.3f}')
    else:
        print(f'  Strikers: {np.mean(striker_scores):.3f}')


def print_training_progress(episode, avg_score, score, total_episodes, print_every=100):
    """Print training progress.
    
    Params
    ======
        episode (int): current episode number
        avg_score (float): average score over window
        score (float): current episode score
        total_episodes (int): total number of episodes
        print_every (int): print every N episodes
    """
    if episode % print_every == 0:
        print(f'\rEpisode {episode}/{total_episodes}\tAverage Score: {avg_score:.3f}\tScore: {score:.3f}')
    else:
        print(f'\rEpisode {episode}/{total_episodes}\tAverage Score: {avg_score:.3f}\tScore: {score:.3f}', end="")


def check_solved(avg_score, target_score, episode, solved_episode=None):
    """Check if environment is solved.
    
    Params
    ======
        avg_score (float): average score over window
        target_score (float): target score to achieve
        episode (int): current episode number
        solved_episode (int): episode when solved (None if not solved)
    
    Returns
    =======
        solved (bool): whether environment is solved
        solved_episode (int): episode when solved
    """
    if avg_score >= target_score and solved_episode is None:
        solved_episode = episode
        print(f'\n\n✅ Environment solved in {episode} episodes!\tAverage Score: {avg_score:.3f}')
        return True, solved_episode
    return False, solved_episode


def save_checkpoint(agent, filepath_prefix, episode, score, avg_score):
    """Save agent checkpoint.
    
    Params
    ======
        agent: agent object with save() method
        filepath_prefix (str): prefix for checkpoint files
        episode (int): current episode number
        score (float): current episode score
        avg_score (float): average score over window
    """
    checkpoint_dir = 'checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint_path = os.path.join(checkpoint_dir, f'{filepath_prefix}_ep{episode}_avg{avg_score:.3f}')
    agent.save(checkpoint_path)
    
    print(f"Checkpoint saved: {checkpoint_path}")


def load_checkpoint(agent, filepath_prefix):
    """Load agent checkpoint.
    
    Params
    ======
        agent: agent object with load() method
        filepath_prefix (str): prefix for checkpoint files
    """
    agent.load(filepath_prefix)
    print(f"Checkpoint loaded: {filepath_prefix}")


def compute_episode_statistics(scores, window_size=100):
    """Compute episode statistics.
    
    Params
    ======
        scores (list): list of episode scores
        window_size (int): window size for moving average
    
    Returns
    =======
        stats (dict): dictionary with statistics
    """
    stats = {
        'total_episodes': len(scores),
        'best_score': np.max(scores) if scores else 0,
        'worst_score': np.min(scores) if scores else 0,
        'mean_score': np.mean(scores) if scores else 0,
        'std_score': np.std(scores) if scores else 0,
    }
    
    if len(scores) >= window_size:
        stats[f'final_{window_size}_episode_avg'] = np.mean(scores[-window_size:])
        stats[f'final_{window_size}_episode_std'] = np.std(scores[-window_size:])
    
    return stats


def print_statistics(stats):
    """Print statistics dictionary.
    
    Params
    ======
        stats (dict): statistics dictionary
    """
    print("\nTraining Statistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key.replace('_', ' ').title()}: {value:.3f}")
        else:
            print(f"  {key.replace('_', ' ').title()}: {value}")

