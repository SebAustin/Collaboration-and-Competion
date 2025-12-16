# Soccer MAPPO Quick Fixes - Manual Update Guide

## Changes to Make in Soccer.ipynb

Your current training is running with suboptimal hyperparameters. After it completes, restart with these improved settings:

###  Change 1: Update MAPPOAgent Hyperparameters

**Location**: In the `train_soccer` function (around line 464-479)

**Current Code:**
```python
agent = MAPPOAgent(
    goalie_state_size=g_state_size,
    striker_state_size=s_state_size,
    goalie_action_size=g_action_size,
    striker_action_size=s_action_size,
    num_goalies=num_g_agents,
    num_strikers=num_s_agents,
    lr=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    epsilon=0.2,
    entropy_coef=0.01,
    value_coef=0.5,
    n_epochs=4,
    batch_size=128,
    seed=0
)
```

**New Code:**
```python
agent = MAPPOAgent(
    goalie_state_size=g_state_size,
    striker_state_size=s_state_size,
    goalie_action_size=g_action_size,
    striker_action_size=s_action_size,
    num_goalies=num_g_agents,
    num_strikers=num_s_agents,
    lr=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    epsilon=0.15,          # ← Changed from 0.2
    entropy_coef=0.05,     # ← Changed from 0.01  
    value_coef=0.5,
    n_epochs=10,           # ← Changed from 4
    batch_size=128,
    seed=0
)
```

### Change 2: Update More Frequently

**Location**: In the `train_soccer` function (around line 567)

**Current Code:**
```python
# Update policy every N episodes
if (episode + 1) % update_every == 0:
    agent.learn(next_global_state)
```

**New Code:**
```python
# Update policy every episode
if (episode + 1) % 1 == 0:
    agent.learn(next_global_state)
```

## Summary of Changes

| Parameter | Old Value | New Value | Reason |
|-----------|-----------|-----------|--------|
| `epsilon` | 0.2 | 0.15 | More conservative PPO updates for stability |
| `entropy_coef` | 0.01 | 0.05 | 5x more exploration to find better strategies |
| `n_epochs` | 4 | 10 | More learning from each rollout |
| `update_every` | 5 | 1 | Update after every episode for faster adaptation |

## Expected Impact

- **More balanced competition** between Goalies and Strikers
- **Better exploration** of strategies (especially for Goalies)
- **Faster adaptation** to opponent's changing tactics
- **Reduced score gap** (currently ~0.35, target < 0.10)

## How to Apply

1. **Let current training finish** (or stop it if you want)
2. **Restart Jupyter kernel**
3. **Make the 2 code changes above**
4. **Re-run training cells**

The changes are minimal but should significantly improve the learning dynamics!

