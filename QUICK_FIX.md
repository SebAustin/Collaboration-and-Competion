# 🔧 Quick Fix for Notebook Issues

Your current `Tennis.ipynb` has leftover PPO code causing errors. Here are two simple solutions:

---

## ✅ **Solution 1: Use the Clean Notebook (Easiest)**

I've tried to fix your notebook but there's too much leftover code. Instead:

1. **Delete cells 9-13** in your current Tennis.ipynb (they contain broken PPO code)

2. **Add these clean cells:**

**New Cell 9: Training Function**
```python
def train_ddpg(agent, env, brain_name, num_agents, n_episodes=2000):
    scores_deque = deque(maxlen=100)
    scores_all = []
    
    print("Starting DDPG training...")
    print("Target: Average score of 0.5 over 100 episodes")
    print("-" * 60)
    
    for i_episode in range(1, n_episodes+1):
        env_info = env.reset(train_mode=True)[brain_name]
        states = env_info.vector_observations
        agent.reset()
        scores = np.zeros(num_agents)
        
        while True:
            actions = [agent.act(states[i]) for i in range(num_agents)]
            env_info = env.step(actions)[brain_name]
            next_states = env_info.vector_observations
            rewards = env_info.rewards
            dones = env_info.local_done
            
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
        
        print(f'\rEpisode {i_episode}\tAvg: {avg_score:.3f}\tScore: {score:.3f}', end="")
        
        if i_episode % 100 == 0:
            print(f'\rEpisode {i_episode}\tAverage Score: {avg_score:.3f}')
        
        if avg_score >= 0.5:
            print(f'\n\n✅ SOLVED in {i_episode} episodes!\tAverage Score: {avg_score:.3f}')
            agent.save('checkpoint_ddpg_actor.pth', 'checkpoint_ddpg_critic.pth')
            break
    
    return scores_all

print("✅ Training function ready!")
```

**New Cell 10: Train**
```python
scores = train_ddpg(agent, env, brain_name, num_agents, n_episodes=2000)
print("\n✅ Training complete!")
```

**New Cell 11: Plot Results**
```python
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(scores, alpha=0.3, label='Score per Episode')

if len(scores) >= 100:
    moving_avg = [np.mean(scores[max(0, i-99):i+1]) for i in range(len(scores))]
    ax.plot(moving_avg, linewidth=2, label='100-Episode Moving Average')

ax.axhline(y=0.5, color='r', linestyle='--', linewidth=2, label='Target (0.5)')
ax.set_xlabel('Episode')
ax.set_ylabel('Score')
ax.set_title('DDPG Training - Tennis Environment', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('training_scores_ddpg.png', dpi=150)
plt.show()

print(f"\n📊 Results:")
print(f"  Episodes to solve: {len(scores)}")
print(f"  Best score: {np.max(scores):.3f}")
if len(scores) >= 100:
    print(f"  Final average: {np.mean(scores[-100:]):.3f}")
```

**New Cell 12: Watch Agent**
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
    
    print(f'Episode {i+1}: Agent1={scores[0]:.2f}, Agent2={scores[1]:.2f}, Max={np.max(scores):.2f}')
```

---

## ✅ **Solution 2: Use Command Line Script (Alternative)**

If the notebook is too problematic, just run the script:

```bash
cd "/Users/shenry/Documents/Personal/Training/Project/Udacity/Deep Reinforcement Learning/Collaboration and Competition/p3_collab-compet"
source venv/bin/activate
python train_ddpg.py
```

---

## 🎯 **What You Need**

After either solution:

1. **Keep cells 1-8** (they're correct):
   - Cell 1: Imports ✓
   - Cell 2: Note about environment ✓
   - Cell 3: Load Unity environment (with retry fix) ✓
   - Cell 4: Note about examining ✓
   - Cell 5: Get environment info ✓
   - Cell 6: Note about DDPG ✓
   - Cell 7: Create DDPG agent ✓
   - Cell 8: Note about training ✓

2. **Delete/Replace cells 9-onwards** (they have PPO code mixed in)

3. **Add the new clean cells** above

---

## 🚀 **Then Run:**

1. Restart Jupyter kernel
2. Run cells 1-8
3. Run new cell 9 (training function)
4. Run new cell 10 (start training - takes 1-2 hours)
5. Run new cell 11 (plot results)
6. Run new cell 12 (watch agent)

---

The key cells that work are **1-8**. Just need clean training cells after that!

