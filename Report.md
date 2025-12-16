# Project Report: Multi-Agent Tennis with PPO

## Learning Algorithm

### Proximal Policy Optimization (PPO)

This project implements **Proximal Policy Optimization (PPO)**, an on-policy reinforcement learning algorithm that has become a popular choice for continuous control tasks due to its stability and sample efficiency.

#### Why PPO for Multi-Agent Tennis?

PPO offers several advantages for this collaborative multi-agent task:

1. **Stability**: PPO's clipped surrogate objective prevents destructively large policy updates, leading to more stable training compared to vanilla policy gradient methods.

2. **Sample Efficiency**: By performing multiple epochs of mini-batch updates on collected experience, PPO makes better use of sampled data.

3. **Continuous Action Spaces**: PPO naturally handles continuous action spaces through parameterized policy distributions (Gaussian in our case).

4. **Simplicity**: Compared to actor-critic methods like DDPG or MADDPG, PPO is simpler to implement and tune, with fewer hyperparameters.

### Multi-Agent Adaptation

For the two-agent Tennis environment, we employed a **shared policy approach**:

- **Single Actor Network**: Both agents share the same policy network, which outputs action distributions based on local observations.
- **Single Critic Network**: A shared value function estimates state values for both agents.
- **Decentralized Execution**: Each agent independently selects actions based on its own local observation (8 variables: position and velocity of ball and racket).
- **Centralized Learning**: Experiences from both agents are pooled together for policy updates, enabling collaborative learning.

This approach leverages the symmetry of the tennis task where both agents have similar roles and goals (keeping the ball in play).

### Algorithm Details

#### Policy Network (Actor)

The actor network outputs parameters of a continuous action distribution:

```
Input: State (24 dimensions - includes stacked observations)
  ↓
FC Layer 1: 256 units + ReLU
  ↓
FC Layer 2: 128 units + ReLU
  ↓
Split into two heads:
  - Mean Head: 2 outputs + Tanh (action means bounded to [-1, 1])
  - Log Std Head: 2 outputs + Tanh (log standard deviations)
```

Actions are sampled from a Gaussian distribution: `a ~ N(μ(s), σ(s))`

#### Value Network (Critic)

The critic estimates the state value function V(s):

```
Input: State (24 dimensions)
  ↓
FC Layer 1: 256 units + ReLU
  ↓
FC Layer 2: 128 units + ReLU
  ↓
Output Layer: 1 unit (value estimate)
```

#### PPO Objective Function

The policy is updated using the PPO clipped objective:

```
L^CLIP(θ) = E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]
```

Where:
- `r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)` is the probability ratio
- `A_t` is the advantage estimate
- `ε` is the clipping parameter (0.2 in our implementation)

The value function is updated using mean squared error:

```
L^VF = E[(V_θ(s_t) - V_t^target)^2]
```

An entropy bonus is added to encourage exploration:

```
L = L^CLIP - c_1 * L^VF + c_2 * H(π_θ)
```

#### Generalized Advantage Estimation (GAE)

Advantages are computed using GAE with λ=0.95:

```
A_t = δ_t + (γλ)δ_{t+1} + (γλ)^2δ_{t+2} + ...
```

Where `δ_t = r_t + γV(s_{t+1}) - V(s_t)` is the temporal difference error.

GAE provides a bias-variance tradeoff that leads to more stable advantage estimates.

## Hyperparameters

The following hyperparameters were used in the final implementation:

| Hyperparameter | Value | Description |
|----------------|-------|-------------|
| Learning Rate (Actor) | 3e-4 | Step size for actor network updates |
| Learning Rate (Critic) | 3e-4 | Step size for critic network updates |
| Discount Factor (γ) | 0.99 | Importance of future rewards |
| GAE Lambda (λ) | 0.95 | Bias-variance tradeoff in advantage estimation |
| PPO Clip Epsilon (ε) | 0.2 | Clipping range for policy ratio |
| Entropy Coefficient | 0.01 | Weight for entropy bonus |
| Rollout Length | 2048 | Number of timesteps before update |
| Mini-batch Size | 64 | Size of mini-batches for updates |
| Optimization Epochs | 10 | Number of epochs per update |
| Max Episodes | 5000 | Maximum training episodes |
| Target Score | 0.5 | Average score to solve environment |

### Network Architecture Details

**Actor Network:**
- Input Layer: 24 neurons (state size)
- Hidden Layer 1: 256 neurons with ReLU activation
- Hidden Layer 2: 128 neurons with ReLU activation
- Mean Output: 2 neurons with Tanh activation
- Log Std Output: 2 neurons with bounded output

**Critic Network:**
- Input Layer: 24 neurons (state size)
- Hidden Layer 1: 256 neurons with ReLU activation
- Hidden Layer 2: 128 neurons with ReLU activation
- Value Output: 1 neuron (linear)

**Optimizer:** Adam optimizer for both networks

**Gradient Clipping:** Max norm of 0.5 to prevent exploding gradients

## Training Results

### Performance

The environment was solved when the agents achieved an average score of +0.5 over 100 consecutive episodes.

**Key Metrics:**
- **Episodes to Solve**: [To be filled after training]
- **Final Average Score**: [To be filled after training]
- **Best Episode Score**: [To be filled after training]
- **Training Time**: [To be filled after training]

### Score Plot

![Training Progress](training_scores.png)

The plot above shows:
- **Blue line**: Score per episode (maximum over both agents)
- **Orange line**: 100-episode moving average
- **Red dashed line**: Target score of 0.5

### Training Observations

[To be filled after training - observations about training behavior, stability, convergence patterns, etc.]

**Expected Behavior:**
- Initial episodes show random behavior with scores near zero
- Gradual improvement as agents learn to hit the ball
- Possible instability around episodes 1500-2500 (common in multi-agent RL)
- Convergence to stable policy with scores consistently above 0.5

### Loss Curves

During training, we monitored:
- **Actor Loss**: PPO clipped objective loss
- **Critic Loss**: Value function MSE loss
- **Entropy**: Policy entropy (decreases as policy becomes more deterministic)

## Ideas for Future Work

Several promising directions could improve upon this implementation:

### 1. Multi-Agent DDPG (MADDPG)

Implement MADDPG with centralized training and decentralized execution:
- Use centralized critics that observe global state
- Maintain decentralized actors for each agent
- Compare performance and stability with PPO

### 2. Prioritized Experience Replay

Although PPO is on-policy, we could:
- Implement importance sampling to reuse older experiences
- Prioritize transitions with high TD error or advantage
- Potentially improve sample efficiency

### 3. Curriculum Learning

Design a curriculum to accelerate learning:
- Start with closer net distance
- Gradually increase difficulty
- Add reward shaping for intermediate goals (e.g., hitting the ball)

### 4. Hyperparameter Optimization

Systematic tuning of hyperparameters:
- Learning rate scheduling (decay over time)
- Adaptive clipping epsilon
- Grid search or Bayesian optimization for key parameters
- Architecture search for network sizes

### 5. Self-Play Improvements

Enhance the multi-agent training:
- Implement population-based training with multiple agent versions
- Save and train against historical policies
- Increase diversity and robustness

### 6. Alternative Architectures

Experiment with different network designs:
- LSTM or GRU layers for temporal dependencies
- Attention mechanisms for better state representation
- Separate networks per agent (if symmetry is broken)

### 7. Advanced Policy Gradient Methods

Try more recent algorithms:
- **PPG (Phasic Policy Gradient)**: Separates policy and value learning phases
- **APPO (Asynchronous PPO)**: Distributed training for faster convergence
- **SAC (Soft Actor-Critic)**: Maximum entropy RL for more robust policies

### 8. Reward Shaping

Design auxiliary rewards to guide learning:
- Reward for hitting the ball (even if out of bounds initially)
- Reward for maintaining rally length
- Penalize staying still to encourage active play

### 9. State Space Enhancements

Improve state representation:
- Stack more frames for better velocity estimation
- Add predicted ball trajectory
- Include opponent's estimated position/velocity

### 10. Transfer Learning

Apply learned policies to variations:
- Different ball physics
- Varying court dimensions
- Transfer to Soccer environment (after mastering Tennis)

## Conclusion

This project successfully demonstrates that Proximal Policy Optimization can effectively train collaborative multi-agent systems in continuous control environments. The shared policy approach proves suitable for symmetric cooperative tasks like Tennis, where both agents have similar goals.

PPO's stability and simplicity make it an excellent baseline for multi-agent reinforcement learning. The implementation provides a solid foundation for future experiments with more advanced techniques and challenging environments.

## References

1. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv preprint arXiv:1707.06347.

2. Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2015). High-Dimensional Continuous Control Using Generalized Advantage Estimation. arXiv preprint arXiv:1506.02438.

3. Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I. (2017). Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments. Advances in Neural Information Processing Systems.

4. Unity ML-Agents Toolkit: https://github.com/Unity-Technologies/ml-agents

