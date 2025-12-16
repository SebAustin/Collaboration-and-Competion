"""
MAPPO (Multi-Agent Proximal Policy Optimization) Agent
Implements centralized training with decentralized execution for discrete action spaces.
Supports multiple agent types (e.g., goalies and strikers in soccer).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from collections import deque

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    """Actor (Policy) Network for discrete actions with batch normalization."""
    
    def __init__(self, state_size, action_size, seed=0, fc1_units=512, fc2_units=256, fc3_units=128):
        """Initialize parameters and build model.
        Params
        ======
            state_size (int): Dimension of each state
            action_size (int): Dimension of each action
            seed (int): Random seed
            fc1_units (int): Number of nodes in first hidden layer
            fc2_units (int): Number of nodes in second hidden layer
            fc3_units (int): Number of nodes in third hidden layer
        """
        super(Actor, self).__init__()
        torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.bn1 = nn.BatchNorm1d(fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.bn2 = nn.BatchNorm1d(fc2_units)
        self.fc3 = nn.Linear(fc2_units, fc3_units)
        self.bn3 = nn.BatchNorm1d(fc3_units)
        self.fc4 = nn.Linear(fc3_units, action_size)
        
    def forward(self, state):
        """Build an actor network that maps states -> action logits."""
        x = F.relu(self.bn1(self.fc1(state)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = F.relu(self.bn3(self.fc3(x)))
        action_logits = self.fc4(x)
        return action_logits
    
    def act(self, state):
        """Returns action, log_prob, and entropy for given state."""
        action_logits = self.forward(state)
        action_probs = F.softmax(action_logits, dim=-1)
        dist = Categorical(action_probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy


class CentralizedCritic(nn.Module):
    """Centralized Critic (Value) Network with batch normalization - uses global state information."""
    
    def __init__(self, global_state_size, seed=0, fc1_units=512, fc2_units=256, fc3_units=128):
        """Initialize parameters and build model.
        Params
        ======
            global_state_size (int): Dimension of concatenated global state
            seed (int): Random seed
            fc1_units (int): Number of nodes in first hidden layer
            fc2_units (int): Number of nodes in second hidden layer
            fc3_units (int): Number of nodes in third hidden layer
        """
        super(CentralizedCritic, self).__init__()
        torch.manual_seed(seed)
        self.fc1 = nn.Linear(global_state_size, fc1_units)
        self.bn1 = nn.BatchNorm1d(fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.bn2 = nn.BatchNorm1d(fc2_units)
        self.fc3 = nn.Linear(fc2_units, fc3_units)
        self.bn3 = nn.BatchNorm1d(fc3_units)
        self.fc4 = nn.Linear(fc3_units, 1)
        
    def forward(self, global_state):
        """Build a critic network that maps global states -> state values."""
        x = F.relu(self.bn1(self.fc1(global_state)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = F.relu(self.bn3(self.fc3(x)))
        value = self.fc4(x)
        return value


class MAPPOAgent:
    """Multi-Agent PPO Agent with centralized critics and shared policies per agent type."""
    
    def __init__(self, goalie_state_size, striker_state_size, goalie_action_size, striker_action_size,
                 num_goalies=2, num_strikers=2, actor_lr=3e-4, critic_lr=1e-3, gamma=0.99, gae_lambda=0.95,
                 epsilon=0.2, entropy_coef=0.01, value_coef=0.5, n_epochs=10, batch_size=64, seed=0):
        """Initialize MAPPO Agent.
        
        Params
        ======
            goalie_state_size (int): dimension of goalie state
            striker_state_size (int): dimension of striker state
            goalie_action_size (int): dimension of goalie action space
            striker_action_size (int): dimension of striker action space
            num_goalies (int): number of goalie agents
            num_strikers (int): number of striker agents
            actor_lr (float): learning rate for actor networks
            critic_lr (float): learning rate for critic networks (higher for faster value adaptation)
            gamma (float): discount factor
            gae_lambda (float): GAE lambda parameter
            epsilon (float): PPO clipping parameter
            entropy_coef (float): entropy bonus coefficient
            value_coef (float): value loss coefficient
            n_epochs (int): number of optimization epochs
            batch_size (int): minibatch size
            seed (int): random seed
        """
        self.goalie_state_size = goalie_state_size
        self.striker_state_size = striker_state_size
        self.goalie_action_size = goalie_action_size
        self.striker_action_size = striker_action_size
        self.num_goalies = num_goalies
        self.num_strikers = num_strikers
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.epsilon = epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        
        # Calculate global state size (concatenated states from all agents)
        self.global_state_size = goalie_state_size * num_goalies + striker_state_size * num_strikers
        
        # Actor networks (shared policies per agent type)
        self.goalie_actor = Actor(goalie_state_size, goalie_action_size, seed).to(device)
        self.striker_actor = Actor(striker_state_size, striker_action_size, seed + 1).to(device)
        
        # Centralized critics (one per agent type, using global state)
        self.goalie_critic = CentralizedCritic(self.global_state_size, seed).to(device)
        self.striker_critic = CentralizedCritic(self.global_state_size, seed + 1).to(device)
        
        # Optimizers with separate learning rates for actors and critics
        self.goalie_actor_optimizer = optim.Adam(self.goalie_actor.parameters(), lr=actor_lr)
        self.striker_actor_optimizer = optim.Adam(self.striker_actor.parameters(), lr=actor_lr)
        self.goalie_critic_optimizer = optim.Adam(self.goalie_critic.parameters(), lr=critic_lr)
        self.striker_critic_optimizer = optim.Adam(self.striker_critic.parameters(), lr=critic_lr)
        
        # Learning rate schedulers for adaptive learning
        self.goalie_actor_scheduler = optim.lr_scheduler.StepLR(
            self.goalie_actor_optimizer, step_size=500, gamma=0.95
        )
        self.striker_actor_scheduler = optim.lr_scheduler.StepLR(
            self.striker_actor_optimizer, step_size=500, gamma=0.95
        )
        self.goalie_critic_scheduler = optim.lr_scheduler.StepLR(
            self.goalie_critic_optimizer, step_size=500, gamma=0.95
        )
        self.striker_critic_scheduler = optim.lr_scheduler.StepLR(
            self.striker_critic_optimizer, step_size=500, gamma=0.95
        )
        
        # Rollout buffers per agent type
        self.reset_rollout()
        
    def reset_rollout(self):
        """Reset the rollout buffers."""
        # Goalie buffers
        self.goalie_states = []
        self.goalie_actions = []
        self.goalie_rewards = []
        self.goalie_log_probs = []
        self.goalie_values = []
        self.goalie_dones = []
        self.goalie_global_states = []  # Global state for centralized critic
        
        # Striker buffers
        self.striker_states = []
        self.striker_actions = []
        self.striker_rewards = []
        self.striker_log_probs = []
        self.striker_values = []
        self.striker_dones = []
        self.striker_global_states = []  # Global state for centralized critic
    
    def act(self, states, agent_type, eval_mode=False):
        """Returns actions for agents of given type.
        
        Params
        ======
            states (array_like): current states for agents of this type
            agent_type (str): 'goalie' or 'striker'
            eval_mode (bool): if True, select actions deterministically
        """
        states_tensor = torch.from_numpy(states).float().to(device)
        
        if agent_type == 'goalie':
            actor = self.goalie_actor
            critic = self.goalie_critic
        else:  # striker
            actor = self.striker_actor
            critic = self.striker_critic
        
        actor.eval()
        with torch.no_grad():
            if eval_mode:
                action_logits = actor(states_tensor)
                actions = torch.argmax(action_logits, dim=-1)
                log_probs = None
                values = None
            else:
                actions, log_probs, _ = actor.act(states_tensor)
                # Values will be computed in step() using global state
                # Return placeholder values (will be replaced in step())
                values = None
        
        actor.train()
        
        if eval_mode:
            return actions.cpu().numpy()
        else:
            # Return None for values - they will be computed in step() with global state
            return actions.cpu().numpy(), log_probs.cpu().numpy(), None
    
    def step(self, goalie_states, striker_states, goalie_actions, striker_actions,
             goalie_rewards, striker_rewards, goalie_log_probs, striker_log_probs,
             goalie_values, striker_values, goalie_dones, striker_dones,
             global_state):
        """Save experience in rollout buffers.
        
        Params
        ======
            goalie_states (array): goalie states
            striker_states (array): striker states
            goalie_actions (array): goalie actions
            striker_actions (array): striker actions
            goalie_rewards (array): goalie rewards
            striker_rewards (array): striker rewards
            goalie_log_probs (array): goalie log probabilities
            striker_log_probs (array): striker log probabilities
            goalie_values (array): goalie value estimates (ignored, recomputed from global_state)
            striker_values (array): striker value estimates (ignored, recomputed from global_state)
            goalie_dones (array): goalie done flags
            striker_dones (array): striker done flags
            global_state (array): concatenated global state for centralized critic
        """
        # Compute values using centralized critics with global state
        global_state_tensor = torch.from_numpy(global_state).float().to(device)
        # Add batch dimension if needed (BatchNorm expects at least 2D)
        if global_state_tensor.dim() == 1:
            global_state_tensor = global_state_tensor.unsqueeze(0)
        self.goalie_critic.eval()
        self.striker_critic.eval()
        with torch.no_grad():
            # Compute values for all goalies and strikers using global state
            goalie_value = self.goalie_critic(global_state_tensor).cpu().numpy().squeeze()
            striker_value = self.striker_critic(global_state_tensor).cpu().numpy().squeeze()
            # Expand to match number of agents
            goalie_values_computed = np.full(len(goalie_states), goalie_value)
            striker_values_computed = np.full(len(striker_states), striker_value)
        self.goalie_critic.train()
        self.striker_critic.train()
        
        # Store goalie experiences
        self.goalie_states.append(goalie_states)
        self.goalie_actions.append(goalie_actions)
        self.goalie_rewards.append(np.array(goalie_rewards))
        self.goalie_log_probs.append(goalie_log_probs)
        self.goalie_values.append(goalie_values_computed)
        self.goalie_dones.append(np.array(goalie_dones))
        self.goalie_global_states.append(global_state)
        
        # Store striker experiences
        self.striker_states.append(striker_states)
        self.striker_actions.append(striker_actions)
        self.striker_rewards.append(np.array(striker_rewards))
        self.striker_log_probs.append(striker_log_probs)
        self.striker_values.append(striker_values_computed)
        self.striker_dones.append(np.array(striker_dones))
        self.striker_global_states.append(global_state)
    
    def compute_gae(self, rewards, values, dones, next_value):
        """Compute Generalized Advantage Estimation (GAE).
        
        Params
        ======
            rewards (list): list of reward arrays
            values (list): list of value arrays
            dones (list): list of done arrays
            next_value (array): value estimate for next state
        """
        advantages = []
        gae = 0
        
        values_list = values + [next_value]
        
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values_list[t + 1] * (1 - dones[t]) - values_list[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        return advantages
    
    def learn(self, next_global_state):
        """Update policy and value parameters using MAPPO."""
        # Get final values for GAE computation using centralized critics
        next_global_state_tensor = torch.from_numpy(next_global_state).float().to(device)
        # Add batch dimension if needed (BatchNorm expects at least 2D)
        if next_global_state_tensor.dim() == 1:
            next_global_state_tensor = next_global_state_tensor.unsqueeze(0)
        # Set to eval mode for inference (BatchNorm needs this for batch_size=1)
        self.goalie_critic.eval()
        self.striker_critic.eval()
        with torch.no_grad():
            goalie_next_value_scalar = self.goalie_critic(next_global_state_tensor).cpu().numpy().squeeze()
            striker_next_value_scalar = self.striker_critic(next_global_state_tensor).cpu().numpy().squeeze()
        # Set back to train mode
        self.goalie_critic.train()
        self.striker_critic.train()
        
        # Expand next_value to match number of agents for GAE computation
        if len(self.goalie_values) > 0:
            num_goalies = len(self.goalie_values[0])
            goalie_next_value = np.full(num_goalies, goalie_next_value_scalar)
        else:
            goalie_next_value = np.array([goalie_next_value_scalar])
        
        if len(self.striker_values) > 0:
            num_strikers = len(self.striker_values[0])
            striker_next_value = np.full(num_strikers, striker_next_value_scalar)
        else:
            striker_next_value = np.array([striker_next_value_scalar])
        
        # Compute advantages for each agent type
        goalie_advantages = self.compute_gae(
            self.goalie_rewards, self.goalie_values, self.goalie_dones, goalie_next_value
        )
        striker_advantages = self.compute_gae(
            self.striker_rewards, self.striker_values, self.striker_dones, striker_next_value
        )
        
        # Convert to tensors and flatten
        goalie_states_tensor = torch.FloatTensor(np.array(self.goalie_states)).to(device)
        goalie_actions_tensor = torch.LongTensor(np.array(self.goalie_actions)).to(device)
        goalie_old_log_probs = torch.FloatTensor(np.array(self.goalie_log_probs)).to(device)
        goalie_advantages_tensor = torch.FloatTensor(np.array(goalie_advantages)).to(device)
        goalie_global_states_tensor = torch.FloatTensor(np.array(self.goalie_global_states)).to(device)
        # Expand global_state to match number of goalies per timestep before flattening
        # Shape: (T, 1344) -> (T, num_goalies, 1344)
        goalie_global_states_tensor = goalie_global_states_tensor.unsqueeze(1).expand(-1, goalie_states_tensor.shape[1], -1)
        goalie_returns = goalie_advantages_tensor + torch.FloatTensor(np.array(self.goalie_values)).to(device)
        
        striker_states_tensor = torch.FloatTensor(np.array(self.striker_states)).to(device)
        striker_actions_tensor = torch.LongTensor(np.array(self.striker_actions)).to(device)
        striker_old_log_probs = torch.FloatTensor(np.array(self.striker_log_probs)).to(device)
        striker_advantages_tensor = torch.FloatTensor(np.array(striker_advantages)).to(device)
        striker_global_states_tensor = torch.FloatTensor(np.array(self.striker_global_states)).to(device)
        # Expand global_state to match number of strikers per timestep before flattening
        # Shape: (T, 1344) -> (T, num_strikers, 1344)
        striker_global_states_tensor = striker_global_states_tensor.unsqueeze(1).expand(-1, striker_states_tensor.shape[1], -1)
        striker_returns = striker_advantages_tensor + torch.FloatTensor(np.array(self.striker_values)).to(device)
        
        # Normalize advantages
        goalie_advantages_tensor = (goalie_advantages_tensor - goalie_advantages_tensor.mean()) / (goalie_advantages_tensor.std() + 1e-8)
        striker_advantages_tensor = (striker_advantages_tensor - striker_advantages_tensor.mean()) / (striker_advantages_tensor.std() + 1e-8)
        
        # Flatten batch dimensions (timesteps * agents)
        goalie_num_samples = goalie_states_tensor.shape[0] * goalie_states_tensor.shape[1]
        striker_num_samples = striker_states_tensor.shape[0] * striker_states_tensor.shape[1]
        
        goalie_states_flat = goalie_states_tensor.view(goalie_num_samples, -1)
        goalie_actions_flat = goalie_actions_tensor.view(goalie_num_samples)
        goalie_old_log_probs_flat = goalie_old_log_probs.view(goalie_num_samples)
        goalie_advantages_flat = goalie_advantages_tensor.view(goalie_num_samples)
        goalie_returns_flat = goalie_returns.view(goalie_num_samples)
        goalie_global_states_flat = goalie_global_states_tensor.reshape(goalie_num_samples, -1)
        
        striker_states_flat = striker_states_tensor.view(striker_num_samples, -1)
        striker_actions_flat = striker_actions_tensor.view(striker_num_samples)
        striker_old_log_probs_flat = striker_old_log_probs.view(striker_num_samples)
        striker_advantages_flat = striker_advantages_tensor.view(striker_num_samples)
        striker_returns_flat = striker_returns.view(striker_num_samples)
        striker_global_states_flat = striker_global_states_tensor.reshape(striker_num_samples, -1)
        
        # Update goalie networks
        for _ in range(self.n_epochs):
            goalie_indices = np.random.permutation(goalie_num_samples)
            for start in range(0, goalie_num_samples, self.batch_size):
                end = min(start + self.batch_size, goalie_num_samples)
                batch_indices = goalie_indices[start:end]
                
                batch_states = goalie_states_flat[batch_indices]
                batch_actions = goalie_actions_flat[batch_indices]
                batch_old_log_probs = goalie_old_log_probs_flat[batch_indices]
                batch_advantages = goalie_advantages_flat[batch_indices]
                batch_returns = goalie_returns_flat[batch_indices]
                batch_global_states = goalie_global_states_flat[batch_indices]
                
                # Evaluate actions
                action_logits = self.goalie_actor(batch_states)
                action_probs = F.softmax(action_logits, dim=-1)
                dist = Categorical(action_probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                # Compute policy loss
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy
                
                # Compute value loss using centralized critic
                values = self.goalie_critic(batch_global_states).squeeze()
                critic_loss = F.mse_loss(values, batch_returns)
                
                # Update networks
                self.goalie_actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.goalie_actor.parameters(), 0.5)
                self.goalie_actor_optimizer.step()
                
                self.goalie_critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.goalie_critic.parameters(), 0.5)
                self.goalie_critic_optimizer.step()
        
        # Update striker networks
        for _ in range(self.n_epochs):
            striker_indices = np.random.permutation(striker_num_samples)
            for start in range(0, striker_num_samples, self.batch_size):
                end = min(start + self.batch_size, striker_num_samples)
                batch_indices = striker_indices[start:end]
                
                batch_states = striker_states_flat[batch_indices]
                batch_actions = striker_actions_flat[batch_indices]
                batch_old_log_probs = striker_old_log_probs_flat[batch_indices]
                batch_advantages = striker_advantages_flat[batch_indices]
                batch_returns = striker_returns_flat[batch_indices]
                batch_global_states = striker_global_states_flat[batch_indices]
                
                # Evaluate actions
                action_logits = self.striker_actor(batch_states)
                action_probs = F.softmax(action_logits, dim=-1)
                dist = Categorical(action_probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                # Compute policy loss
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy
                
                # Compute value loss using centralized critic
                values = self.striker_critic(batch_global_states).squeeze()
                critic_loss = F.mse_loss(values, batch_returns)
                
                # Update networks
                self.striker_actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.striker_actor.parameters(), 0.5)
                self.striker_actor_optimizer.step()
                
                self.striker_critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.striker_critic.parameters(), 0.5)
                self.striker_critic_optimizer.step()
        
        # Step learning rate schedulers after each learning update
        self.goalie_actor_scheduler.step()
        self.striker_actor_scheduler.step()
        self.goalie_critic_scheduler.step()
        self.striker_critic_scheduler.step()
        
        # Reset rollout buffers
        self.reset_rollout()
    
    def save(self, filepath_prefix='checkpoint'):
        """Save model weights."""
        torch.save(self.goalie_actor.state_dict(), f'{filepath_prefix}_goalie_actor.pth')
        torch.save(self.striker_actor.state_dict(), f'{filepath_prefix}_striker_actor.pth')
        torch.save(self.goalie_critic.state_dict(), f'{filepath_prefix}_goalie_critic.pth')
        torch.save(self.striker_critic.state_dict(), f'{filepath_prefix}_striker_critic.pth')
        print(f"Models saved with prefix: {filepath_prefix}")
    
    def load(self, filepath_prefix='checkpoint'):
        """Load model weights."""
        self.goalie_actor.load_state_dict(torch.load(f'{filepath_prefix}_goalie_actor.pth', map_location=device))
        self.striker_actor.load_state_dict(torch.load(f'{filepath_prefix}_striker_actor.pth', map_location=device))
        self.goalie_critic.load_state_dict(torch.load(f'{filepath_prefix}_goalie_critic.pth', map_location=device))
        self.striker_critic.load_state_dict(torch.load(f'{filepath_prefix}_striker_critic.pth', map_location=device))
        print(f"Models loaded from prefix: {filepath_prefix}")

