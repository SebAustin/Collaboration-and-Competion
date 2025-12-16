# Manual Fix Instructions for Soccer.ipynb

## The Problem
The notebook is using `lr=3e-4` but the updated `mappo_agent.py` expects `actor_lr` and `critic_lr` as separate parameters.

## The Solution - 2 Simple Changes

### Change 1: Update Agent Parameters (Cell 11, around line 30)

**FIND THIS LINE:**
```python
        lr=3e-4,
```

**REPLACE IT WITH THESE TWO LINES:**
```python
        actor_lr=3e-4,
        critic_lr=1e-3,
```

**ALSO UPDATE THESE VALUES IN THE SAME CELL:**
```python
        epsilon=0.15,           # Change from 0.2
        entropy_coef=0.05,      # Change from 0.01
        n_epochs=10,            # Change from 4
```

### Change 2: Update Every Episode (Cell 11, around line 80-85)

**FIND THIS LINE:**
```python
                if (episode + 1) % update_every == 0:
```

**REPLACE WITH:**
```python
                if (episode + 1) % 1 == 0:
```

## Complete Updated Agent Creation Code

Here's the complete section for Cell 11 (copy and paste if easier):

```python
    # Initialize MAPPO agent with advanced hyperparameters
    agent = MAPPOAgent(
        goalie_state_size=g_state_size,
        striker_state_size=s_state_size,
        goalie_action_size=g_action_size,
        striker_action_size=s_action_size,
        num_goalies=num_g_agents,
        num_strikers=num_s_agents,
        actor_lr=3e-4,          # NEW
        critic_lr=1e-3,         # NEW
        gamma=0.99,
        gae_lambda=0.95,
        epsilon=0.15,           # UPDATED
        entropy_coef=0.05,      # UPDATED
        value_coef=0.5,
        n_epochs=10,            # UPDATED
        batch_size=128,
        seed=0
    )
```

## After Making Changes

1. Save the notebook
2. Restart the kernel (Kernel → Restart)
3. Re-run Cell 1 (imports)
4. Re-run Cell 11 (defines train_soccer function)
5. Re-run Cell 13 (starts training)

## What You're Getting

✅ **Batch Normalization** - Networks now have BatchNorm layers for stable training
✅ **Separate Learning Rates** - Critic learns 3.3x faster than actor
✅ **LR Scheduling** - Learning rate decreases 5% every 500 episodes
✅ **More Exploration** - 5x higher entropy coefficient (0.05 vs 0.01)
✅ **More Learning** - 10 PPO epochs per update (vs 4)
✅ **Faster Updates** - Every episode (vs every 5)

## Expected Results

- Faster convergence
- Better balance between Goalies and Strikers
- Score gap should shrink from ~0.35 to < 0.10
- More stable training

