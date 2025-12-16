"""
MADDPG (Multi-Agent Deep Deterministic Policy Gradient) Agent
Implements centralized training with decentralized execution for continuous action spaces.
"""

import numpy as np
import random
import copy
from collections import namedtuple, deque

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

BUFFER_SIZE = int(1e6)  # replay buffer size
BATCH_SIZE = 128        # minibatch size (reduced for better sample diversity and more frequent updates)
GAMMA = 0.99            # discount factor
TAU = 1e-3              # for soft update of target parameters
LR_ACTOR = 2e-4         # learning rate of the actor (increased from 1e-4 for faster learning)
LR_CRITIC = 1e-3        # learning rate of the critic
WEIGHT_DECAY = 0        # L2 weight decay
UPDATE_EVERY = 1        # how often to update the network (update every step for faster learning)
NUM_UPDATES = 1         # number of updates per step (single update for stability)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    """Actor (Policy) Network - Decentralized (uses only local state)."""

    def __init__(self, state_size, action_size, seed, fc1_units=512, fc2_units=300):
        """Initialize parameters and build model.
        Params
        ======
            state_size (int): Dimension of each state
            action_size (int): Dimension of each action
            seed (int): Random seed
            fc1_units (int): Number of nodes in first hidden layer
            fc2_units (int): Number of nodes in second hidden layer
        """
        super(Actor, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, action_size)
        self.bn1 = nn.BatchNorm1d(fc1_units)
        self.reset_parameters()

    def reset_parameters(self):
        self.fc1.weight.data.uniform_(*hidden_init(self.fc1))
        self.fc2.weight.data.uniform_(*hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state):
        """Build an actor (policy) network that maps states -> actions."""
        if state.dim() == 1:
            state = torch.unsqueeze(state, 0)
        x = F.relu(self.fc1(state))
        x = self.bn1(x)
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x))


class Critic(nn.Module):
    """Critic (Value) Network - Centralized (uses all states and actions)."""

    def __init__(self, full_state_size, full_action_size, seed, fcs1_units=512, fc2_units=300):
        """Initialize parameters and build model.
        Params
        ======
            full_state_size (int): Dimension of concatenated states from all agents
            full_action_size (int): Dimension of concatenated actions from all agents
            seed (int): Random seed
            fcs1_units (int): Number of nodes in the first hidden layer
            fc2_units (int): Number of nodes in the second hidden layer
        """
        super(Critic, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fcs1 = nn.Linear(full_state_size, fcs1_units)
        self.fc2 = nn.Linear(fcs1_units + full_action_size, fc2_units)
        self.fc3 = nn.Linear(fc2_units, 1)
        self.bn1 = nn.BatchNorm1d(fcs1_units)
        self.reset_parameters()

    def reset_parameters(self):
        self.fcs1.weight.data.uniform_(*hidden_init(self.fcs1))
        self.fc2.weight.data.uniform_(*hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, full_state, full_action):
        """Build a critic (value) network that maps (all_states, all_actions) -> Q-value."""
        if full_state.dim() == 1:
            full_state = torch.unsqueeze(full_state, 0)
        xs = F.relu(self.fcs1(full_state))
        xs = self.bn1(xs)
        x = torch.cat((xs, full_action), dim=1)
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def hidden_init(layer):
    fan_in = layer.weight.data.size()[0]
    lim = 1. / np.sqrt(fan_in)
    return (-lim, lim)


class OUNoise:
    """Ornstein-Uhlenbeck process."""

    def __init__(self, size, seed, mu=0., theta=0.15, sigma=0.4):
        """Initialize parameters and noise process.
        
        Params
        ======
            size: Size of noise vector
            seed: Random seed
            mu: Mean of noise (default 0)
            theta: Rate of mean reversion (default 0.15)
            sigma: Volatility/scale of noise (default 0.3, increased for better exploration)
        """
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.sigma_init = sigma  # Store initial sigma for reference
        self.seed = random.seed(seed)
        self.reset()

    def reset(self):
        """Reset the internal state (= noise) to mean (mu)."""
        self.state = copy.copy(self.mu)

    def sample(self):
        """Update internal state and return it as a noise sample."""
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.array([random.random() for i in range(len(x))])
        self.state = x + dx
        return self.state
    
    def scale_noise(self, scale):
        """Scale the noise by a factor (for noise decay during training)."""
        self.sigma = self.sigma_init * scale


class ReplayBuffer:
    """Fixed-size buffer to store centralized experience tuples."""

    def __init__(self, buffer_size, batch_size, seed):
        """Initialize a ReplayBuffer object.
        Params
        ======
            buffer_size (int): maximum size of buffer
            batch_size (int): size of each training batch
        """
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.experience = namedtuple("Experience", field_names=[
            "full_states", "full_actions", "full_rewards", "full_next_states", "full_dones"
        ])
        self.seed = random.seed(seed)

    def add(self, full_states, full_actions, full_rewards, full_next_states, full_dones):
        """Add a new centralized experience to memory."""
        e = self.experience(full_states, full_actions, full_rewards, full_next_states, full_dones)
        self.memory.append(e)

    def sample(self):
        """Randomly sample a batch of experiences from memory."""
        experiences = random.sample(self.memory, k=self.batch_size)

        full_states = torch.from_numpy(np.vstack([e.full_states for e in experiences if e is not None])).float().to(device)
        full_actions = torch.from_numpy(np.vstack([e.full_actions for e in experiences if e is not None])).float().to(device)
        full_rewards = torch.from_numpy(np.vstack([e.full_rewards for e in experiences if e is not None])).float().to(device)
        full_next_states = torch.from_numpy(np.vstack([e.full_next_states for e in experiences if e is not None])).float().to(device)
        full_dones = torch.from_numpy(np.vstack([e.full_dones for e in experiences if e is not None]).astype(np.uint8)).float().to(device)

        return (full_states, full_actions, full_rewards, full_next_states, full_dones)

    def __len__(self):
        """Return the current size of internal memory."""
        return len(self.memory)


class MADDPGAgent:
    """Multi-Agent DDPG Agent with centralized training and decentralized execution."""

    def __init__(self, state_size, action_size, num_agents, random_seed):
        """Initialize MADDPG Agent.
        
        Params
        ======
            state_size (int): dimension of each agent's state
            action_size (int): dimension of each agent's action
            num_agents (int): number of agents
            random_seed (int): random seed
        """
        self.state_size = state_size
        self.action_size = action_size
        self.num_agents = num_agents
        self.seed = random.seed(random_seed)
        self.timestep = 0
        self.episode_learning_count = 0  # Track learning updates per episode

        # Calculate sizes for centralized critic
        self.full_state_size = state_size * num_agents
        self.full_action_size = action_size * num_agents

        # Create actor networks (one per agent) - decentralized
        self.actors_local = [Actor(state_size, action_size, random_seed + i).to(device) 
                            for i in range(num_agents)]
        self.actors_target = [Actor(state_size, action_size, random_seed + i).to(device) 
                             for i in range(num_agents)]
        self.actor_optimizers = [optim.Adam(actor.parameters(), lr=LR_ACTOR) 
                                 for actor in self.actors_local]

        # Create centralized critic network
        self.critic_local = Critic(self.full_state_size, self.full_action_size, random_seed).to(device)
        self.critic_target = Critic(self.full_state_size, self.full_action_size, random_seed).to(device)
        self.critic_optimizer = optim.Adam(self.critic_local.parameters(), lr=LR_CRITIC, weight_decay=WEIGHT_DECAY)

        # Initialize target networks with same weights as local networks
        for i in range(num_agents):
            self.soft_update(self.actors_local[i], self.actors_target[i], 1.0)
        self.soft_update(self.critic_local, self.critic_target, 1.0)

        # Noise processes (one per agent)
        self.noises = [OUNoise(action_size, random_seed + i) for i in range(num_agents)]

        # Shared replay buffer for centralized experiences
        self.memory = ReplayBuffer(BUFFER_SIZE, BATCH_SIZE, random_seed)
        
        # Learning rate schedulers (optional, for adaptive learning rate)
        self.actor_schedulers = None
        self.critic_scheduler = None

    def act(self, states, add_noise=True):
        """Returns actions for all agents as per current policy.
        
        Params
        ======
            states (array): states for all agents (num_agents, state_size)
            add_noise (bool): whether to add noise for exploration
        """
        actions = []
        for i, state in enumerate(states):
            state_tensor = torch.from_numpy(state).float().to(device)
            self.actors_local[i].eval()
            with torch.no_grad():
                action = self.actors_local[i](state_tensor).cpu().data.numpy()
            self.actors_local[i].train()
            
            if add_noise:
                action += self.noises[i].sample()
            
            actions.append(np.clip(action, -1, 1))
        
        return np.array(actions)

    def reset(self):
        """Reset noise processes for all agents."""
        for noise in self.noises:
            noise.reset()

    def step(self, states, actions, rewards, next_states, dones):
        """Save centralized experience in replay memory and learn.
        
        Params
        ======
            states (array): states for all agents (num_agents, state_size)
            actions (array): actions for all agents (num_agents, action_size)
            rewards (array): rewards for all agents (num_agents,)
            next_states (array): next states for all agents (num_agents, state_size)
            dones (array): done flags for all agents (num_agents,)
        """
        # Flatten states and actions for centralized storage
        full_state = states.flatten()
        full_action = actions.flatten()
        full_next_state = next_states.flatten()
        # Use max reward for collaborative task (best agent's reward)
        # This aligns with the evaluation metric and encourages both agents to perform well
        full_reward = np.max(rewards)
        full_done = np.any(dones)

        # Save centralized experience
        self.memory.add(full_state, full_action, full_reward, full_next_state, full_done)

        # Learn every UPDATE_EVERY time steps
        self.timestep = (self.timestep + 1) % UPDATE_EVERY
        if self.timestep == 0:
            # Learn, if enough samples are available in memory (reduced threshold for faster learning start)
            if len(self.memory) > BATCH_SIZE * 5:
                self.episode_learning_count += NUM_UPDATES
                for _ in range(NUM_UPDATES):
                    experiences = self.memory.sample()
                    self.learn(experiences, GAMMA)

    def learn(self, experiences, gamma):
        """Update policy and value parameters using given batch of experience tuples.
        
        Params
        ======
            experiences (Tuple[torch.Tensor]): tuple of centralized experience tuples
            gamma (float): discount factor
        """
        full_states, full_actions, full_rewards, full_next_states, full_dones = experiences

        # ---------------------------- update centralized critic ---------------------------- #
        # Get predicted next-state actions from target actors
        next_actions = []
        for i in range(self.num_agents):
            agent_next_states = full_next_states[:, i*self.state_size:(i+1)*self.state_size]
            next_actions.append(self.actors_target[i](agent_next_states))
        full_next_actions = torch.cat(next_actions, dim=1)
        
        # Compute Q targets for current states
        Q_targets_next = self.critic_target(full_next_states, full_next_actions)
        Q_targets = full_rewards + (gamma * Q_targets_next * (1 - full_dones))
        
        # Compute critic loss
        Q_expected = self.critic_local(full_states, full_actions)
        critic_loss = F.mse_loss(Q_expected, Q_targets)
        
        # Minimize the loss
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_local.parameters(), 1)
        self.critic_optimizer.step()

        # ---------------------------- update decentralized actors ---------------------------- #
        # Compute actor loss for each agent
        for i in range(self.num_agents):
            agent_states = full_states[:, i*self.state_size:(i+1)*self.state_size]
            actions_pred = self.actors_local[i](agent_states)
            
            # Create full action vector with predicted action for agent i and current actions for others
            full_actions_pred = full_actions.clone()
            full_actions_pred[:, i*self.action_size:(i+1)*self.action_size] = actions_pred
            
            # Compute actor loss (negative Q-value)
            actor_loss = -self.critic_local(full_states, full_actions_pred).mean()
            
            # Minimize the loss
            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors_local[i].parameters(), 1)
            self.actor_optimizers[i].step()

        # ----------------------- update target networks ----------------------- #
        for i in range(self.num_agents):
            self.soft_update(self.actors_local[i], self.actors_target[i], TAU)
        self.soft_update(self.critic_local, self.critic_target, TAU)

    def soft_update(self, local_model, target_model, tau):
        """Soft update model parameters.
        θ_target = τ*θ_local + (1 - τ)*θ_target

        Params
        ======
            local_model: PyTorch model (weights will be copied from)
            target_model: PyTorch model (weights will be copied to)
            tau (float): interpolation parameter 
        """
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)

    def enable_lr_scheduling(self, step_size=1000, gamma=0.9):
        """Enable learning rate scheduling for adaptive learning rates.
        
        Params
        ======
            step_size (int): Period of learning rate decay
            gamma (float): Multiplicative factor of learning rate decay
        """
        from torch.optim.lr_scheduler import StepLR
        self.actor_schedulers = [optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma) 
                                  for optimizer in self.actor_optimizers]
        self.critic_scheduler = optim.lr_scheduler.StepLR(self.critic_optimizer, step_size=step_size, gamma=gamma)
    
    def step_lr_schedulers(self):
        """Step learning rate schedulers once per episode (call after each episode, only if learning occurred)."""
        # Only step schedulers if learning happened this episode (to avoid warning on first episodes)
        if self.episode_learning_count > 0:
            if self.actor_schedulers is not None:
                for scheduler in self.actor_schedulers:
                    scheduler.step()
            if self.critic_scheduler is not None:
                self.critic_scheduler.step()
            # Reset counter for next episode
            self.episode_learning_count = 0
    
    def save(self, filepath_prefix='checkpoint'):
        """Save model weights for all agents."""
        for i in range(self.num_agents):
            torch.save(self.actors_local[i].state_dict(), f'{filepath_prefix}_actor_{i}.pth')
        torch.save(self.critic_local.state_dict(), f'{filepath_prefix}_critic.pth')
        print(f"Models saved with prefix: {filepath_prefix}")

    def load(self, filepath_prefix='checkpoint'):
        """Load model weights for all agents."""
        for i in range(self.num_agents):
            self.actors_local[i].load_state_dict(torch.load(f'{filepath_prefix}_actor_{i}.pth', map_location=device))
            self.actors_target[i].load_state_dict(torch.load(f'{filepath_prefix}_actor_{i}.pth', map_location=device))
        self.critic_local.load_state_dict(torch.load(f'{filepath_prefix}_critic.pth', map_location=device))
        self.critic_target.load_state_dict(torch.load(f'{filepath_prefix}_critic.pth', map_location=device))
        print(f"Models loaded from prefix: {filepath_prefix}")

