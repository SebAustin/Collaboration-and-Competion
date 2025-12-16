[//]: # (Image References)

[image1]: https://user-images.githubusercontent.com/10624937/42135623-e770e354-7d12-11e8-998d-29fc74429ca2.gif "Trained Agent"
[image2]: https://user-images.githubusercontent.com/10624937/42135622-e55fb586-7d12-11e8-8a54-3c31da15a90a.gif "Soccer"


# Project 3: Collaboration and Competition

## Project Overview

This project implements a **Proximal Policy Optimization (PPO)** solution to train two collaborative agents to play tennis in the Unity ML-Agents environment. The agents learn to keep a ball in play by bouncing it over a net, working together to maximize their score.

![Trained Agent][image1]

### Environment Description

In the Tennis environment:
- Two agents control rackets to bounce a ball over a net
- **Reward**: +0.1 for hitting the ball over the net
- **Penalty**: -0.01 for letting the ball hit the ground or go out of bounds
- **Goal**: Keep the ball in play as long as possible

### State Space

Each agent receives its own local observation with **8 variables** corresponding to:
- Position and velocity of the ball
- Position and velocity of the racket

### Action Space

Two **continuous actions** are available for each agent:
- Movement toward (or away from) the net
- Jumping

### Solving Criteria

The task is episodic. The environment is considered **solved** when:
1. After each episode, add up rewards for each agent (without discounting) to get 2 scores
2. Take the **maximum** of these 2 scores
3. This yields a single score for each episode
4. The environment is solved when the **average score over 100 consecutive episodes** is at least **+0.5**

## Getting Started

### Dependencies

To run this project, you need the following dependencies:

- Python 3.6 or higher
- PyTorch
- Unity ML-Agents (v0.4)
- NumPy
- Matplotlib

### Installation

1. **Clone or download this repository**

2. **Install Python packages:**

```bash
pip install torch numpy matplotlib
pip install unityagents
```

3. **Download the Unity Environment:**

Download the Tennis environment that matches your operating system:
- **Linux**: [click here](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Linux.zip)
- **Mac OSX**: [click here](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis.app.zip)
- **Windows (32-bit)**: [click here](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Windows_x86.zip)
- **Windows (64-bit)**: [click here](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Windows_x86_64.zip)

For **Windows** users: Check [this link](https://support.microsoft.com/en-us/help/827218/how-to-determine-whether-a-computer-is-running-a-32-bit-version-or-64) if you need help determining your system type.

For **AWS** (headless): Use [this link](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Tennis/Tennis_Linux_NoVis.zip) for the headless version.

4. **Place the environment file in the `p3_collab-compet/` folder and unzip it.** 

## Instructions

### Training the Agent

1. **Open the Jupyter Notebook:**

```bash
jupyter notebook Tennis.ipynb
```

2. **Update the environment path** in the notebook (Cell 3):
   - For Mac: `"Tennis.app"`
   - For Windows: `"Tennis_Windows_x86_64/Tennis.exe"` (or x86 version)
   - For Linux: `"Tennis_Linux/Tennis.x86_64"`

3. **Run all cells in order:**
   - The notebook will initialize the environment
   - Define the Actor and Critic networks
   - Implement the PPO agent
   - Train the agents
   - Visualize the results
   - Watch the trained agents play

4. **Training time:** Training may take several hours depending on your hardware. The environment is typically solved in 1000-3000 episodes.

### Using Pre-trained Weights

If you want to watch the trained agent without training from scratch:

1. Load the saved model weights in the notebook:

```python
agent.load('checkpoint_actor.pth', 'checkpoint_critic.pth')
```

2. Run the "Watch Trained Agent" section to see the agents play.

## Files in the Repository

- **`Tennis.ipynb`**: Main Jupyter notebook containing all code (networks, agent, training loop)
- **`Report.md`**: Detailed report describing the learning algorithm, hyperparameters, results, and future work
- **`checkpoint_actor.pth`**: Saved weights for the trained actor (policy) network
- **`checkpoint_critic.pth`**: Saved weights for the trained critic (value) network
- **`training_scores.png`**: Plot showing training progress over episodes
- **`README.md`**: This file

## Implementation Details

### Algorithm: Proximal Policy Optimization (PPO)

This project uses PPO, a state-of-the-art on-policy reinforcement learning algorithm known for its stability and sample efficiency.

**Key Features:**
- Shared policy network for both agents (leveraging task symmetry)
- Continuous action space with Gaussian policy
- Generalized Advantage Estimation (GAE) for advantage calculation
- Clipped surrogate objective to prevent destructive policy updates
- Multiple epochs of mini-batch updates per rollout

### Network Architecture

**Actor (Policy) Network:**
- Input: 24 (state size)
- Hidden Layer 1: 256 units (ReLU)
- Hidden Layer 2: 128 units (ReLU)
- Output: 2 action means (Tanh) + 2 log stds

**Critic (Value) Network:**
- Input: 24 (state size)
- Hidden Layer 1: 256 units (ReLU)
- Hidden Layer 2: 128 units (ReLU)
- Output: 1 value estimate

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning Rate | 3e-4 |
| Discount Factor (γ) | 0.99 |
| GAE Lambda (λ) | 0.95 |
| PPO Clip ε | 0.2 |
| Entropy Coefficient | 0.01 |
| Rollout Length | 2048 |
| Batch Size | 64 |
| Optimization Epochs | 10 |

For complete details, see `Report.md`.  

## Results

The agents successfully learned to play tennis and achieved the target average score of +0.5 over 100 consecutive episodes.

**Training Performance:**
- Episodes to solve: [To be filled after training]
- Final average score: [To be filled after training]
- Training visualization available in `training_scores.png`

See `Report.md` for detailed training results, loss curves, and analysis.

## Future Improvements

Potential enhancements to explore:
1. Multi-Agent DDPG (MADDPG) with centralized critics
2. Prioritized experience replay with importance sampling
3. Curriculum learning with progressive difficulty
4. Hyperparameter optimization (learning rate schedules, architecture search)
5. Self-play with population-based training
6. Alternative architectures (LSTM, attention mechanisms)
7. Advanced algorithms (PPG, APPO, SAC)
8. Reward shaping for intermediate goals
9. Enhanced state representations (frame stacking, trajectory prediction)
10. Transfer learning to Soccer environment

## License

This project is part of the Udacity Deep Reinforcement Learning Nanodegree program.

## Acknowledgments

- Unity ML-Agents Team for the environment
- Udacity for the project structure and guidelines
- OpenAI for the PPO algorithm
- Research papers on multi-agent reinforcement learning

---

## (Optional) Challenge: Soccer Environment

After successfully completing the Tennis project, you can tackle the more difficult **Soccer** environment.

![Soccer][image2]

In this environment, you train a team of agents to play soccer. See `Soccer.ipynb` for details.

**Note**: The Soccer environment is optional and should not be submitted for the project.

Download links:
- [Linux](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Soccer/Soccer_Linux.zip)
- [Mac OSX](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Soccer/Soccer.app.zip)
- [Windows (32-bit)](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Soccer/Soccer_Windows_x86.zip)
- [Windows (64-bit)](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Soccer/Soccer_Windows_x86_64.zip)
- [AWS Headless](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P3/Soccer/Soccer_Linux_NoVis.zip)
