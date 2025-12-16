# Tennis MADDPG Hyperparameter Review & Recommendations

## Current Performance Analysis

**Training Results:**
- Final 100-episode average: **0.041** (target: 0.5)
- Best episode score: **0.19**
- Episodes to first improvement: ~1400
- Performance plateau: ~0.04-0.06 after episode 2000

**Issues Identified:**
1. Learning is extremely slow (1400+ episodes before improvement)
2. Performance plateaus well below target
3. Exploration may be insufficient or decaying too quickly
4. Learning rates may be too conservative

---

## Current Hyperparameters

```python
# From maddpg_agent.py
BUFFER_SIZE = 1e6
BATCH_SIZE = 256          # ⚠️ Potentially too large
GAMMA = 0.99
TAU = 1e-3
LR_ACTOR = 1e-4           # ⚠️ May be too low
LR_CRITIC = 1e-3
UPDATE_EVERY = 2           # ⚠️ May be too infrequent
NUM_UPDATES = 2

# From Tennis.ipynb training function
noise_decay = 0.9995      # ⚠️ Very aggressive decay
min_noise = 0.05
max_t = 1000
n_episodes = 3000

# Noise parameters
theta = 0.15
sigma = 0.3               # Initial noise scale
```

---

## Critical Issues & Fixes

### 1. **Learning Rate Too Low** ⚠️ CRITICAL

**Problem:** `LR_ACTOR = 1e-4` is very conservative, causing slow learning.

**Recommendation:**
```python
LR_ACTOR = 2e-4  # Double the learning rate
# Or try adaptive: start at 3e-4, decay to 1e-4
```

**Impact:** Should significantly speed up learning, especially in early episodes.

---

### 2. **Batch Size Too Large** ⚠️ HIGH PRIORITY

**Problem:** `BATCH_SIZE = 256` may be too large for this task, reducing update frequency and diversity.

**Recommendation:**
```python
BATCH_SIZE = 128  # Reduce by half (matches successful DDPG config)
```

**Impact:** More frequent updates, better sample diversity, faster learning.

---

### 3. **Update Frequency Too Low** ⚠️ HIGH PRIORITY

**Problem:** `UPDATE_EVERY = 2` means learning only happens every other step.

**Recommendation:**
```python
UPDATE_EVERY = 1  # Update every step (matches successful configs)
NUM_UPDATES = 1   # Single update per step (more stable)
```

**Impact:** Faster learning, more consistent updates.

---

### 4. **Noise Decay Too Aggressive** ⚠️ HIGH PRIORITY

**Problem:** Noise starts decaying from episode 1, reducing exploration too quickly.

**Current:** `noise_decay = 0.9995` means noise reduces by ~0.05% per episode.

**Recommendation:**
```python
# Option 1: Delay noise decay
noise_decay_start = 500   # Start decay after 500 episodes
noise_decay = 0.9995      # Keep decay rate
min_noise = 0.1           # Increase minimum noise

# Option 2: Slower decay
noise_decay = 0.9999      # Much slower decay
min_noise = 0.15          # Higher minimum

# Option 3: Adaptive decay based on performance
if avg_score < 0.1:
    noise_decay = 1.0     # No decay until some progress
elif avg_score < 0.3:
    noise_decay = 0.9998  # Slow decay
else:
    noise_decay = 0.9995  # Normal decay
```

**Impact:** Better exploration, especially in early training.

---

### 5. **Memory Buffer Threshold Too High** ⚠️ MEDIUM PRIORITY

**Problem:** Learning only starts after `BATCH_SIZE * 10 = 2560` experiences.

**Current:** Line 286 in `maddpg_agent.py`:
```python
if len(self.memory) > BATCH_SIZE * 10:  # Need 2560 samples
```

**Recommendation:**
```python
# Reduce threshold for faster learning start
if len(self.memory) > BATCH_SIZE * 5:  # Only need 640 samples (if BATCH_SIZE=128)
# Or even:
if len(self.memory) > BATCH_SIZE * 3:  # Only need 384 samples
```

**Impact:** Learning starts much earlier, better sample efficiency.

---

### 6. **Network Architecture** ⚠️ MEDIUM PRIORITY

**Current:** Actor: 400 → 300 units

**Recommendation:**
```python
# Try larger networks for better capacity
fc1_units = 512  # Increase from 400
fc2_units = 256  # Slightly reduce from 300 (or keep at 300)
```

**Impact:** Better representation capacity, may help with complex coordination.

---

### 7. **Reward Handling** ⚠️ LOW PRIORITY

**Current:** Using `max(rewards)` for centralized reward (line 276).

**Alternative Approaches:**
```python
# Option 1: Sum rewards (encourages both agents)
full_reward = np.sum(rewards)

# Option 2: Mean reward (balanced)
full_reward = np.mean(rewards)

# Option 3: Weighted combination
full_reward = 0.7 * np.max(rewards) + 0.3 * np.mean(rewards)
```

**Impact:** May improve coordination, but current approach aligns with evaluation metric.

---

## Recommended Hyperparameter Set

### High-Priority Changes (Apply First)

```python
# In maddpg_agent.py
BATCH_SIZE = 128           # Reduced from 256
LR_ACTOR = 2e-4            # Increased from 1e-4
UPDATE_EVERY = 1           # Changed from 2
NUM_UPDATES = 1            # Changed from 2

# In Tennis.ipynb train_maddpg function
noise_decay_start = 500    # NEW: Delay decay
min_noise = 0.1            # Increased from 0.05

# In maddpg_agent.py step() method
if len(self.memory) > BATCH_SIZE * 5:  # Reduced from 10
```

### Medium-Priority Changes (If High-Priority Doesn't Help)

```python
# In Actor __init__
fc1_units = 512            # Increased from 400
fc2_units = 300            # Keep same

# In Critic __init__
fcs1_units = 512           # Increased from 400
fc2_units = 300            # Keep same
```

### Advanced: Adaptive Learning Rate

```python
# Use learning rate scheduling
from torch.optim.lr_scheduler import StepLR

actor_schedulers = [StepLR(optimizer, step_size=1000, gamma=0.9) 
                    for optimizer in agent.actor_optimizers]
critic_scheduler = StepLR(agent.critic_optimizer, step_size=1000, gamma=0.9)

# In training loop, after each episode:
for scheduler in actor_schedulers:
    scheduler.step()
critic_scheduler.step()
```

---

## Implementation Priority

### Phase 1: Quick Wins (Highest Impact)
1. ✅ Reduce `BATCH_SIZE` to 128
2. ✅ Change `UPDATE_EVERY` to 1
3. ✅ Reduce memory threshold to `BATCH_SIZE * 5`
4. ✅ Delay noise decay start to episode 500

**Expected Impact:** Should see improvement within 500-1000 episodes

### Phase 2: Learning Rate Tuning
5. ✅ Increase `LR_ACTOR` to 2e-4
6. ✅ Consider adaptive noise decay

**Expected Impact:** Faster convergence, better final performance

### Phase 3: Architecture Improvements
7. ✅ Increase network sizes
8. ✅ Add learning rate scheduling

**Expected Impact:** Better final performance, more stable learning

---

## Expected Results After Changes

**Conservative Estimate:**
- First improvement: 300-600 episodes (vs 1400)
- Target reached: 1500-2500 episodes (vs never)
- Final performance: 0.5+ average (vs 0.04)

**Optimistic Estimate:**
- First improvement: 200-400 episodes
- Target reached: 800-1500 episodes
- Final performance: 0.6+ average

---

## Testing Strategy

1. **Start with Phase 1 changes only**
   - Train for 1000 episodes
   - Check if improvement rate increases
   
2. **If Phase 1 helps, add Phase 2**
   - Continue training
   - Monitor for faster convergence
   
3. **If still struggling, add Phase 3**
   - May need to retrain from scratch
   - Monitor for stability

---

## Alternative: Switch to DDPG

If MADDPG continues to struggle, consider using the `ddpg_agent.py` implementation which has proven success on this task:

```python
from ddpg_agent import DDPGAgent

agent = DDPGAgent(state_size=state_size, action_size=action_size, 
                  num_agents=num_agents, random_seed=SEED)
```

**DDPG Advantages:**
- Proven to solve this environment (500-1500 episodes)
- Simpler architecture (shared networks)
- More stable training
- Better sample efficiency

---

## Code Changes Summary

### File: `mappo_agent.py` (or create `maddpg_agent_improved.py`)

**Lines to modify:**
- Line 17: `BATCH_SIZE = 128`
- Line 20: `LR_ACTOR = 2e-4`
- Line 23: `UPDATE_EVERY = 1`
- Line 24: `NUM_UPDATES = 1`
- Line 32: `fc1_units=512` (in Actor)
- Line 68: `fcs1_units=512` (in Critic)
- Line 286: `if len(self.memory) > BATCH_SIZE * 5:`

### File: `Tennis.ipynb`

**Cell 9 (train_maddpg function):**
- Add noise decay delay logic
- Increase `min_noise` to 0.1
- Consider adaptive noise decay

---

## Monitoring & Debugging

**Key Metrics to Track:**
1. **Episode scores** - Should show upward trend
2. **Critic loss** - Should decrease over time
3. **Actor loss** - Should stabilize
4. **Q-values** - Should increase as learning progresses
5. **Noise scale** - Monitor decay behavior

**Red Flags:**
- Critic loss exploding → Reduce learning rates
- No improvement after 500 episodes → Increase exploration
- Unstable training → Reduce learning rates or increase batch size
- Q-values not increasing → Check reward scaling or discount factor

---

## Conclusion

The main issues are:
1. **Too conservative learning** (low LR, infrequent updates)
2. **Insufficient exploration** (aggressive noise decay)
3. **Delayed learning start** (high memory threshold)

Applying Phase 1 changes should significantly improve performance. If not, consider switching to DDPG which has proven success on this task.

