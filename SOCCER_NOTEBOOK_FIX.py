# Fixed MAPPOAgent initialization for Soccer notebook
# Copy this into Cell 11 of Soccer.ipynb, replacing the agent creation code

# CELL 11 - train_soccer function
def train_soccer(env, g_brain_name, s_brain_name, num_g_agents, num_s_agents, 
                 g_state_size, s_state_size, g_action_size, s_action_size,
                 n_episodes=5000, rollout_length=512, update_every=5, print_every=100):
    """Train MAPPO agents to play soccer.
    
    Params
    ======
        env: Unity environment
        g_brain_name (str): goalie brain name
        s_brain_name (str): striker brain name
        num_g_agents (int): number of goalie agents
        num_s_agents (int): number of striker agents
        g_state_size (int): goalie state size
        s_state_size (int): striker state size
        g_action_size (int): goalie action size
        s_action_size (int): striker action size
        n_episodes (int): maximum number of training episodes
        rollout_length (int): max steps before learning update
        update_every (int): update policy every N episodes
        print_every (int): print progress every N episodes
    """
    # Initialize MAPPO agent with ADVANCED IMPROVEMENTS
    agent = MAPPOAgent(
        goalie_state_size=g_state_size,
        striker_state_size=s_state_size,
        goalie_action_size=g_action_size,
        striker_action_size=s_action_size,
        num_goalies=num_g_agents,
        num_strikers=num_s_agents,
        actor_lr=3e-4,          # NEW: Separate actor learning rate
        critic_lr=1e-3,         # NEW: Higher critic learning rate (3.3x faster)
        gamma=0.99,
        gae_lambda=0.95,
        epsilon=0.15,           # UPDATED: More conservative (was 0.2)
        entropy_coef=0.05,      # UPDATED: More exploration (was 0.01)
        value_coef=0.5,
        n_epochs=10,            # UPDATED: More learning (was 4)
        batch_size=128,
        seed=0
    )
    
    # Score tracking
    g_scores_window = deque(maxlen=100)
    s_scores_window = deque(maxlen=100)
    all_g_scores = []
    all_s_scores = []
    
    best_g_score = -np.inf
    best_s_score = -np.inf
    
    episode = 0
    total_steps = 0
    
    while episode < n_episodes:
        # Reset environment
        env_info = env.reset(train_mode=True)
        g_states = env_info[g_brain_name].vector_observations
        s_states = env_info[s_brain_name].vector_observations
        g_episode_scores = np.zeros(num_g_agents)
        s_episode_scores = np.zeros(num_s_agents)
        
        # Collect experience for one episode
        while True:
            # Select actions using MAPPO agent
            g_actions, g_log_probs, g_values = agent.act(g_states, agent_type='goalie')
            s_actions, s_log_probs, s_values = agent.act(s_states, agent_type='striker')
            
            # Execute actions
            actions = dict(zip([g_brain_name, s_brain_name], [g_actions, s_actions]))
            env_info = env.step(actions)
            
            # Get next states and rewards
            g_next_states = env_info[g_brain_name].vector_observations
            s_next_states = env_info[s_brain_name].vector_observations
            g_rewards = env_info[g_brain_name].rewards
            s_rewards = env_info[s_brain_name].rewards
            g_dones = env_info[g_brain_name].local_done
            s_dones = env_info[s_brain_name].local_done
            
            # Create global state (concatenated states from all agents) for centralized critic
            global_state = np.concatenate([g_states.flatten(), s_states.flatten()])
            
            # Store experience in MAPPO agent (handles agent-type-specific rollouts)
            agent.step(
                goalie_states=g_states,
                striker_states=s_states,
                goalie_actions=g_actions,
                striker_actions=s_actions,
                goalie_rewards=g_rewards,
                striker_rewards=s_rewards,
                goalie_log_probs=g_log_probs,
                striker_log_probs=s_log_probs,
                goalie_values=None,  # Computed in step() using global_state
                striker_values=None,  # Computed in step() using global_state
                goalie_dones=g_dones,
                striker_dones=s_dones,
                global_state=global_state
            )
            
            # Update scores
            g_episode_scores += g_rewards
            s_episode_scores += s_rewards
            
            # Update states
            g_states = g_next_states
            s_states = s_next_states
            
            total_steps += 1
            
            # Check if episode is done
            done = np.any(g_dones) or np.any(s_dones)
            
            # Learn when rollout is full or episode ends
            if done or len(agent.goalie_states) >= rollout_length:
                if done:
                    # Reset environment for next episode
                    env_info = env.reset(train_mode=True)
                    g_states = env_info[g_brain_name].vector_observations
                    s_states = env_info[s_brain_name].vector_observations
                    next_global_state = np.concatenate([g_states.flatten(), s_states.flatten()])
                else:
                    next_global_state = np.concatenate([g_states.flatten(), s_states.flatten()])
                
                # UPDATED: Update policy every episode (was every N episodes)
                if (episode + 1) % 1 == 0:
                    agent.learn(next_global_state)
                break
        
        # Track scores
        g_mean_score = np.mean(g_episode_scores)
        s_mean_score = np.mean(s_episode_scores)
        g_scores_window.append(g_mean_score)
        s_scores_window.append(s_mean_score)
        all_g_scores.append(g_mean_score)
        all_s_scores.append(s_mean_score)
        
        episode += 1
        
        # Save best model
        if g_mean_score > best_g_score:
            best_g_score = g_mean_score
            agent.save('checkpoint_mappo')
        
        # Print progress
        if episode % print_every == 0:
            print(f'Episode {episode}\\t'
                  f'Goalie Avg: {np.mean(g_scores_window):.3f}\\t'
                  f'Striker Avg: {np.mean(s_scores_window):.3f}\\t'
                  f'Steps: {total_steps}')
    
    return all_g_scores, all_s_scores, agent


print("✅ Training function defined with ADVANCED IMPROVEMENTS!")
print("   - Batch Normalization in networks")
print("   - Separate learning rates (actor: 3e-4, critic: 1e-3)")
print("   - Learning rate scheduling (StepLR)")
print("   - More exploration (entropy: 0.05)")
print("   - More learning (epochs: 10)")
print("   - Update every episode")

