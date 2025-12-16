"""
Training script for DDPG Multi-Agent Tennis
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from unityagents import UnityEnvironment
from ddpg_agent import DDPGAgent
import torch

def train_ddpg(agent, env, brain_name, num_agents, n_episodes=2000, max_t=1000, print_every=100):
    """Train DDPG agent.
    
    Params
    ======
        agent: DDPG agent
        env: Unity environment
        brain_name: name of brain
        num_agents: number of agents
        n_episodes (int): maximum number of training episodes
        max_t (int): maximum number of timesteps per episode
        print_every (int): how often to print progress
    """
    scores_deque = deque(maxlen=100)
    scores_all = []
    max_score = -np.Inf
    
    for i_episode in range(1, n_episodes+1):
        env_info = env.reset(train_mode=True)[brain_name]
        states = env_info.vector_observations
        agent.reset()
        scores = np.zeros(num_agents)
        
        for t in range(max_t):
            # Select actions for both agents
            actions = [agent.act(states[i]) for i in range(num_agents)]
            
            # Take actions in the environment
            env_info = env.step(actions)[brain_name]
            next_states = env_info.vector_observations
            rewards = env_info.rewards
            dones = env_info.local_done
            
            # Store experiences for both agents
            for i in range(num_agents):
                agent.step(states[i], actions[i], rewards[i], next_states[i], dones[i])
            
            states = next_states
            scores += rewards
            
            if np.any(dones):
                break
        
        # Track scores
        score = np.max(scores)
        scores_deque.append(score)
        scores_all.append(score)
        avg_score = np.mean(scores_deque)
        
        print(f'\rEpisode {i_episode}\tAverage Score: {avg_score:.3f}\tScore: {score:.3f}', end="")
        
        if i_episode % print_every == 0:
            print(f'\rEpisode {i_episode}\tAverage Score: {avg_score:.3f}')
        
        if avg_score >= 0.5:
            print(f'\n\nEnvironment solved in {i_episode} episodes!\tAverage Score: {avg_score:.3f}')
            agent.save('checkpoint_ddpg_actor.pth', 'checkpoint_ddpg_critic.pth')
            break
            
        if score > max_score:
            max_score = score
    
    return scores_all


def plot_scores(scores, title="DDPG Training Progress"):
    """Plot training scores."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot raw scores
    ax.plot(scores, alpha=0.3, label='Score per Episode')
    
    # Plot moving average
    if len(scores) >= 100:
        moving_avg = []
        for i in range(len(scores)):
            if i >= 99:
                moving_avg.append(np.mean(scores[i-99:i+1]))
            else:
                moving_avg.append(np.mean(scores[:i+1]))
        ax.plot(moving_avg, linewidth=2, label='100-Episode Moving Average')
    
    # Target line
    ax.axhline(y=0.5, color='r', linestyle='--', linewidth=2, label='Target Score (0.5)')
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_scores_ddpg.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nTraining Statistics:")
    print(f"  Total Episodes: {len(scores)}")
    print(f"  Best Score: {np.max(scores):.3f}")
    if len(scores) >= 100:
        print(f"  Final 100-Episode Average: {np.mean(scores[-100:]):.3f}")
    else:
        print(f"  Average Score: {np.mean(scores):.3f}")


if __name__ == "__main__":
    # Initialize environment
    env = UnityEnvironment(file_name="Tennis.app")
    
    # Get the default brain
    brain_name = env.brain_names[0]
    brain = env.brains[brain_name]
    
    # Reset the environment
    env_info = env.reset(train_mode=True)[brain_name]
    
    # Get environment info
    num_agents = len(env_info.agents)
    action_size = brain.vector_action_space_size
    states = env_info.vector_observations
    state_size = states.shape[1]
    
    print('Number of agents:', num_agents)
    print('Size of each action:', action_size)
    print('State size:', state_size)
    
    # Create agent
    agent = DDPGAgent(state_size=state_size, action_size=action_size, random_seed=42)
    
    # Train the agent
    print("\nStarting DDPG training...")
    scores = train_ddpg(agent, env, brain_name, num_agents, n_episodes=2000)
    
    # Plot results
    plot_scores(scores)
    
    # Close environment
    env.close()
    print("\nTraining complete!")

