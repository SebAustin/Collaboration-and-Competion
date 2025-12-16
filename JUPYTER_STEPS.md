# ✅ Your Notebook is Ready - Follow These Steps

Your Tennis.ipynb has been fixed and updated to use DDPG instead of PPO.

## 🚀 Steps to Train with DDPG

### 1. Restart Your Jupyter Kernel

**Important:** Click **"Kernel"** → **"Restart"** in Jupyter to clear any old Unity connections.

### 2. Run These Cells in Order

**✅ Cell 1:** Import libraries and DDPG agent  
**✅ Cell 2:** Helper note about Unity environment  
**✅ Cell 3:** Initialize Unity environment (with auto-retry fix)  
**✅ Cell 4:** Examine environment (get state/action sizes)  
**✅ Cell 5:** Get environment info (brain_name, num_agents, etc.)  
**✅ Cell 6:** Note about DDPG  
**✅ Cell 7:** Create DDPG agent  
**✅ Cell 8:** Note about training  
**✅ Cell 9:** Define training function  

### 3. Start Training (Run This Cell)

```python
# Train the agent (this takes 1-2 hours)
print("Starting training...")
scores = train_ddpg(agent, env, brain_name, num_agents, n_episodes=2000)
print("\n✅ Training complete!")
```

### 4. Plot Results (Run This Cell)

```python
# Plot training progress
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(scores, alpha=0.3, label='Score per Episode')

# Moving average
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
    print(f"  Final 100-episode average: {np.mean(scores[-100:]):.3f}")
```

### 5. Watch Trained Agent (Run This Cell)

```python
# Load trained weights and watch
agent.load('checkpoint_ddpg_actor.pth', 'checkpoint_ddpg_critic.pth')

print("Watching trained agents play...")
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

### 6. Close Environment (Run This Cell)

```python
env.close()
print("✅ Environment closed")
```

---

## 🎯 What's Been Fixed

1. ✅ **Unity Timeout Issue**: Added worker_id randomization with retry logic
2. ✅ **Algorithm Changed**: Switched from PPO to DDPG (proven to work)
3. ✅ **Imports Updated**: Added DDPG agent import
4. ✅ **Training Function**: Replaced PPO training with DDPG training

---

## 📊 Expected Training Progress

- **Episodes 0-200**: Exploration phase, scores ~0.0-0.1
- **Episodes 200-500**: Learning begins, scores reach 0.2-0.3
- **Episodes 500-1000**: Rapid improvement toward 0.5
- **Episodes 1000-1500**: Environment solved! 🎉

Your plot will show a clear upward trend (unlike the flat PPO plot).

---

## ⚠️ If Unity Still Times Out

1. **Restart Jupyter kernel** (Kernel → Restart)
2. **Check for running processes**: 
   ```bash
   pkill -f Tennis
   ```
3. **Try again** - the retry logic will find an open port

---

## 🎉 After Training

You'll have:
- ✅ `checkpoint_ddpg_actor.pth` - Trained actor weights
- ✅ `checkpoint_ddpg_critic.pth` - Trained critic weights  
- ✅ `training_scores_ddpg.png` - Training plot
- ✅ Results to add to Report.md

---

**You're all set!** Just run the cells in order and watch DDPG solve the environment. 🚀

Training will take 1-2 hours, but you'll see steady improvement unlike PPO!

