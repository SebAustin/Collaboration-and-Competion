# Soccer MAPPO Improvements Analysis

## Current Performance (Episode 1500)
- **Strikers**: +0.176 average (winning)
- **Goalies**: -0.176 average (losing)
- **Issue**: Persistent imbalance, strikers consistently dominating

## Identified Issues

### 1. **Imbalanced Learning Dynamics**
The zero-sum nature of soccer creates a difficult learning environment where:
- When strikers improve, goalies' rewards decrease (negative feedback loop)
- Goalies struggle to learn effective defense against improving strikers
- Curriculum learning needed to balance skill development

### 2. **Hyperparameter Concerns**

**Current Settings:**
```python
lr=3e-4              # Learning rate
n_epochs=4           # PPO update epochs
batch_size=128       # Mini-batch size
rollout_length=512   # Steps before update
update_every=5       # Episodes between updates
epsilon=0.2          # PPO clipping
entropy_coef=0.01    # Entropy bonus (exploration)
```

**Potential Issues:**
- **Low entropy (0.01)**: May cause premature convergence to suboptimal policies
- **Infrequent updates**: Updating every 5 episodes may be too slow
- **Few epochs (4)**: May not extract enough learning from collected experience

### 3. **Network Architecture**
- **Large networks** (512→256→128): Good capacity but may overfit
- **No batch normalization**: Could help training stability
- **No residual connections**: Could improve gradient flow

### 4. **Reward Structure**
- Pure zero-sum rewards create adversarial dynamics
- No reward shaping to guide learning
- Goalies may need auxiliary rewards (e.g., ball proximity, successful blocks)

## Recommended Improvements

### Phase 1: Quick Wins (Hyperparameter Tuning)

#### A. Increase Exploration
```python
entropy_coef=0.05    # Increase from 0.01 to encourage more exploration
```
**Rationale**: Higher entropy prevents early policy collapse, allows agents to discover better strategies.

#### B. More Frequent Updates
```python
update_every=1       # Update every episode instead of every 5
```
**Rationale**: Faster updates allow agents to adapt to opponent's changing strategies.

#### C. More Learning per Update
```python
n_epochs=10          # Increase from 4 to 10
```
**Rationale**: Extract more learning from collected experiences, especially important in competitive settings.

#### D. Adjust PPO Clipping
```python
epsilon=0.15         # Slightly reduce from 0.2
```
**Rationale**: More conservative updates may improve stability in competitive multi-agent setting.

### Phase 2: Advanced Improvements

#### A. Learning Rate Scheduling
```python
# Add to MAPPOAgent.__init__
self.actor_scheduler = optim.lr_scheduler.StepLR(
    self.goalie_actor_optimizer, step_size=500, gamma=0.95
)
self.critic_scheduler = optim.lr_scheduler.StepLR(
    self.goalie_critic_optimizer, step_size=500, gamma=0.95
)
# (same for striker networks)
```

#### B. Separate Learning Rates for Actor/Critic
```python
actor_lr=3e-4
critic_lr=1e-3       # Higher learning rate for critics
```
**Rationale**: Cr

itics need to adapt quickly to changing value landscapes in competitive environments.

#### C. Add Batch Normalization to Networks
```python
# In Actor.__init__
self.bn1 = nn.BatchNorm1d(fc1_units)
self.bn2 = nn.BatchNorm1d(fc2_units)

# In forward()
x = self.bn1(F.relu(self.fc1(state)))
x = self.bn2(F.relu(self.fc2(x)))
```

#### D. Reward Shaping (Advanced)
Add auxiliary rewards for goalies:
- Small reward for proximity to ball
- Reward for blocking shots
- Penalty reduction for "good attempts"

### Phase 3: Curriculum Learning

#### A. Progressive Difficulty
Start with easier task and gradually increase:
1. **Phase 1 (0-500 eps)**: Strikers with reduced speed
2. **Phase 2 (500-1500 eps)**: Normal strikers, extra goalie rewards
3. **Phase 3 (1500+ eps)**: Full competitive mode

#### B. Self-Play with Save Points
- Save best goalie/striker policies periodically
- Train against frozen versions of past opponents
- Prevents forgetting and ensures balanced progression

### Phase 4: Architecture Improvements

#### A. Attention Mechanisms
For multi-agent coordination:
```python
class AttentionActor(nn.Module):
    # Add attention over other agents' states
    # Helps goalies coordinate defense
```

#### B. Separate Value Heads
```python
# Split critic into:
# 1. State value V(s)
# 2. Advantage value A(s,a)
# Helps learning stability
```

## Implementation Priority

### Immediate (Can do now):
1. ✅ Increase `entropy_coef` to 0.05
2. ✅ Set `update_every` to 1
3. ✅ Increase `n_epochs` to 10
4. ✅ Adjust `epsilon` to 0.15

### Short-term (Next training run):
5. Add learning rate scheduling
6. Separate actor/critic learning rates
7. Add batch normalization to networks

### Long-term (Requires significant changes):
8. Implement reward shaping
9. Add curriculum learning
10. Explore attention mechanisms

## Expected Impact

**Phase 1 Changes:**
- More balanced learning between goalies and strikers
- Faster adaptation to opponent strategies
- Reduced risk of policy collapse

**Success Metrics:**
- Average score gap < 0.05 (currently 0.35+)
- Both teams showing improvement over time
- Less volatile score fluctuations

## Code Changes

### Quick Fix Implementation

```python
# In train_soccer function, update agent creation:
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

# In train_soccer loop:
if (episode + 1) % 1 == 0:  # ← Changed from % 5
    agent.learn(next_global_state)
```

## Notes

- Soccer is inherently harder than Tennis (competitive vs collaborative)
- Imbalanced learning is common in adversarial multi-agent RL
- May need 5000+ episodes even with improvements
- Consider tracking "goal differential" and "shots on goal" metrics for better insight

## Monitoring Recommendations

Track these metrics:
1. Score gap between teams (should decrease over time)
2. Policy entropy (should remain > 0.5 early, slowly decrease)
3. Value function accuracy (TD error)
4. Learning rate (if using scheduling)
5. Episode length (longer = more interesting games)

