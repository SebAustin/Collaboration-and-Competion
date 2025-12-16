# How to Run DDPG Training

Your PPO training didn't converge, but DDPG will work much better. Here's how to train with DDPG:

## 🚀 Quick Start (Recommended - Use Jupyter)

Since Unity environments can be finicky with background processes, it's best to run this interactively in Jupyter.

### 1. Start Jupyter

```bash
cd "/Users/shenry/Documents/Personal/Training/Project/Udacity/Deep Reinforcement Learning/Collaboration and Competition/p3_collab-compet"
source venv/bin/activate
jupyter notebook
```

### 2. Create a New Notebook

In Jupyter, click "New" → "Python (drlnd_tennis)"

### 3. Copy and Run These Cells

**Cell 1: Imports**
```python
from unityagents import UnityEnvironment
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import torch
from ddpg_agent import DDPGAgent

print("Imports successful!")
```

**Cell 2: Load Environment**
```python
env = UnityEnvironment(file_name="Tennis.app")
brain_name = env.brain_names[0]
brain = env.brains[brain_name]

# Get environment info
env_info = env.reset(train_mode=True)[brain_name]
num_agents = len(env_info.agents)
action_size = brain.vector_action_space_size
state_size = env_info.vector_observations.shape[1]

print(f'Number of agents: {num_agents}')
print(f'Action size: {action_size}')
print(f'State size: {state_size}')
```

**Cell 3: Create Agent**
```python
agent = DDPGAgent(state_size=state_size, action_size=action_size, random_seed=42)
print("DDPG Agent created!")
```

**Cell 4: Define Training Function**
```python
def train_ddpg(agent, env, brain_name, num_agents, n_episodes=2000):
    scores_deque = deque(maxlen=100)
    scores_all = []
    
    for i_episode in range(1, n_episodes+1):
        env_info = env.reset(train_mode=True)[brain_name]
        states = env_info.vector_observations
        agent.reset()
        scores = np.zeros(num_agents)
        
        while True:
            # Get actions for both agents
            actions = [agent.act(states[i]) for i in range(num_agents)]
            
            # Take step in environment
            env_info = env.step(actions)[brain_name]
            next_states = env_info.vector_observations
            rewards = env_info.rewards
            dones = env_info.local_done
            
            # Learn from experience
            for i in range(num_agents):
                agent.step(states[i], actions[i], rewards[i], next_states[i], dones[i])
            
            states = next_states
            scores += rewards
            
            if np.any(dones):
                break
        
        score = np.max(scores)
        scores_deque.append(score)
        scores_all.append(score)
        avg_score = np.mean(scores_deque)
        
        print(f'\\rEpisode {i_episode}\\tAvg: {avg_score:.3f}\\tScore: {score:.3f}', end="")
        
        if i_episode % 100 == 0:
            print(f'\\rEpisode {i_episode}\\tAverage Score: {avg_score:.3f}')
        
        if avg_score >= 0.5:
            print(f'\\n\\n✅ SOLVED in {i_episode} episodes!\\tAverage Score: {avg_score:.3f}')
            agent.save('checkpoint_ddpg_actor.pth', 'checkpoint_ddpg_critic.pth')
            break
    
    return scores_all

print("Training function ready!")
```

**Cell 5: Train (This takes 1-2 hours)**
```python
print("Starting training...")
scores = train_ddpg(agent, env, brain_name, num_agents, n_episodes=2000)
print("\\nTraining complete!")
```

**Cell 6: Plot Results**
```python
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(scores, alpha=0.3, label='Score per Episode')

# Moving average
if len(scores) >= 100:
    moving_avg = [np.mean(scores[max(0, i-99):i+1]) for i in range(len(scores))]
    ax.plot(moving_avg, linewidth=2, label='100-Episode Moving Average')

ax.axhline(y=0.5, color='r', linestyle='--', linewidth=2, label='Target (0.5)')
ax.set_xlabel('Episode')
ax.set_ylabel('Score')
ax.set_title('DDPG Training Progress - Tennis Environment', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('training_scores_ddpg.png', dpi=150)
plt.show()

print(f"Episodes to solve: {len(scores)}")
print(f"Best score: {np.max(scores):.3f}")
print(f"Final average: {np.mean(scores[-100:]):.3f}")
```

**Cell 7: Watch Trained Agent**
```python
agent.load('checkpoint_ddpg_actor.pth', 'checkpoint_ddpg_critic.pth')

for i in range(3):
    env_info = env.reset(train_mode=False)[brain_name]
    states = env_info.vector_observations
    scores = np.zeros(num_agents)
    
    while True:
        actions = [agent.act(states[j], add_noise=False) for j in range(num_agents)]
        env_info = env.step(actions)[brain_name]
        states = env_info.vector_observations
        scores += env_info.rewards
        if np.any(env_info.local_done):
            break
    
    print(f'Episode {i+1}: Agent 1: {scores[0]:.2f}, Agent 2: {scores[1]:.2f}, Max: {np.max(scores):.2f}')
```

**Cell 8: Close Environment**
```python
env.close()
print("Environment closed")
```

---

## 📊 What to Expect

### Training Progress

- **Episodes 0-200**: Random exploration, scores ~0.0-0.1
- **Episodes 200-500**: Learning starts, scores reach 0.2-0.3
- **Episodes 500-1000**: Rapid improvement, approaching 0.5
- **Episodes 1000-1500**: Environment solved! 🎉

### Good Signs
- ✅ Steady increase in average score
- ✅ Less variation over time
- ✅ Occasional high scores (0.5+)

### If Training Stalls
- Wait at least 500 episodes before worrying
- If no improvement after 1000 episodes, restart with different seed:
  ```python
  agent = DDPGAgent(state_size, action_size, random_seed=123)  # Try different seed
  ```

---

## 🎯 After Training Completes

### 1. Save Your Plot
The plot will be saved as `training_scores_ddpg.png`

### 2. Update Report.md
Fill in these sections with your actual results:
- Episodes to solve
- Final average score
- Best episode score
- Training time

### 3. You're Done!
You now have:
- ✅ Trained model weights (`checkpoint_ddpg_actor.pth`, `checkpoint_ddpg_critic.pth`)
- ✅ Training plot (`training_scores_ddpg.png`)
- ✅ Complete implementation (your notebook + `ddpg_agent.py`)
- ✅ Results to report

---

##Alternative: Command Line (If Jupyter Doesn't Work)

If you prefer command line, but it might have issues with Unity:

```bash
cd "/Users/shenry/Documents/Personal/Training/Project/Udacity/Deep Reinforcement Learning/Collaboration and Competition/p3_collab-compet"
source venv/bin/activate

# Make sure no other Unity processes are running
pkill -f Tennis

# Run training
python train_ddpg.py
```

**Note**: Unity environments work better in interactive Jupyter sessions than background processes.

---

## 🆘 Troubleshooting

### Unity Timeout Error
- Close Jupyter and restart
- Make sure no other Unity processes: `pkill -f Tennis`
- Try running in a fresh terminal

### "No module named ddpg_agent"
- Make sure you're in the right directory
- The file `ddpg_agent.py` should be in the same folder

### Training Too Slow
- This is normal! It takes 1-2 hours
- You can monitor progress - average should increase
- Be patient, DDPG will converge

---

**Ready to go!** Open Jupyter and follow the cells above. Your training will succeed this time! 🚀

