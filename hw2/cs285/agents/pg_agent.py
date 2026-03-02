from typing import Optional, Sequence
import numpy as np
import torch

from cs285.networks.policies import MLPPolicyPG
from cs285.networks.critics import ValueCritic
from cs285.infrastructure import pytorch_util as ptu
from torch import nn


class PGAgent(nn.Module):
    def __init__(
        self,
        ob_dim: int,
        ac_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        gamma: float,
        learning_rate: float,
        use_baseline: bool,
        use_reward_to_go: bool,
        baseline_learning_rate: Optional[float],
        baseline_gradient_steps: Optional[int],
        gae_lambda: Optional[float],
        normalize_advantages: bool,
    ):
        super().__init__()

        # create the actor (policy) network
        self.actor = MLPPolicyPG(
            ac_dim, ob_dim, discrete, n_layers, layer_size, learning_rate
        )

        # create the critic (baseline) network, if needed
        if use_baseline:
            self.critic = ValueCritic(
                ob_dim, n_layers, layer_size, baseline_learning_rate
            )
            self.baseline_gradient_steps = baseline_gradient_steps
        else:
            self.critic = None

        # other agent parameters
        self.gamma = gamma
        self.use_reward_to_go = use_reward_to_go
        self.gae_lambda = gae_lambda
        self.normalize_advantages = normalize_advantages

    def update(
        self,
        obs: Sequence[np.ndarray],
        actions: Sequence[np.ndarray],
        rewards: Sequence[np.ndarray],
        terminals: Sequence[np.ndarray],
    ) -> dict:
        """The train step for PG involves updating its actor using the given observations/actions and the calculated
        qvals/advantages that come from the seen rewards.

        Each input is a list of NumPy arrays, where each array corresponds to a single trajectory. The batch size is the
        total number of samples across all trajectories (i.e. the sum of the lengths of all the arrays).
        """

        # step 1: calculate Q values of each (s_t, a_t) point, using rewards (r_0, ..., r_t, ..., r_T)
        q_values: Sequence[np.ndarray] = self._calculate_q_vals(rewards)

        # Flatten the lists of arrays into single arrays for vectorized operations
        # Before: obs = [traj1_obs, traj2_obs, ...] where each is a separate array
        # After: obs = single array with all observations concatenated
        # This allows us to process the entire batch at once (more efficient!)
        obs = np.concatenate(obs)
        actions = np.concatenate(actions)
        rewards = np.concatenate(rewards)
        terminals = np.concatenate(terminals)
        q_values = np.concatenate(q_values)

        # step 2: calculate advantages from Q values
        advantages: np.ndarray = self._estimate_advantage(
            obs, rewards, q_values, terminals
        )

        # step 3: use all datapoints (s_t, a_t, adv_t) to update the PG actor/policy
        # Update the policy network using the computed advantages
        # This is where the policy gradient magic happens!
        # The actor learns: "take actions with high advantages more often"
        info: dict = self.actor.update(obs, actions, advantages)

        # step 4: if needed, use all datapoints (s_t, a_t, q_t) to update the PG critic/baseline
        if self.critic is not None:
            # Perform multiple gradient steps on the critic
            # Why multiple steps? The critic needs to "catch up" to the new data
            # We train it more than the actor to get good value estimates
            
            # Reshape q_values to (batch_size, 1) to match critic network output shape
            q_values_reshaped = q_values.reshape(-1, 1)
            
            critic_info: dict = {}
            for _ in range(self.baseline_gradient_steps):
                critic_update = self.critic.update(obs, q_values_reshaped)
                # Keep the loss from the last iteration for logging
                critic_info.update(critic_update)

            info.update(critic_info)

        return info

    def _calculate_q_vals(self, rewards: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        """Monte Carlo estimation of the Q function."""

        if not self.use_reward_to_go:
            # Case 1: in trajectory-based PG, we ignore the timestep and instead use the discounted return for the entire
            # trajectory at each point.
            # In other words: Q(s_t, a_t) = sum_{t'=0}^T gamma^t' r_{t'}
            # 
            # This is SIMPLER but has HIGHER VARIANCE
            # Why? We're crediting all actions equally for the entire trajectory outcome
            # 
            # Example: In a game, even the first move gets credit for the final score
            q_values = [self._discounted_return(r) for r in rewards]
        else:
            # Case 2: in reward-to-go PG, we only use the rewards after timestep t to estimate the Q-value for (s_t, a_t).
            # In other words: Q(s_t, a_t) = sum_{t'=t}^T gamma^(t'-t) * r_{t'}
            # 
            # This is MORE ACCURATE and has LOWER VARIANCE
            # Why? Actions only get credit for rewards that come AFTER them
            # 
            # Example: Early moves only get credit for what happens after them
            q_values = [self._discounted_reward_to_go(r) for r in rewards]

        return q_values

    def _estimate_advantage(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        q_values: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Computes advantages by (possibly) subtracting a value baseline from the estimated Q-values.

        Operates on flat 1D NumPy arrays.
        """
        if self.critic is None:
            # No baseline: advantages are just the Q-values
            # This is the simplest case but has HIGH VARIANCE
            # 
            # Why? Q-values can vary a lot even for similar states
            # The policy gradient will have high variance in its updates
            # 
            # Example: If Q-values are [100, 105, 98], the advantages are [100, 105, 98]
            # All positive → policy pushes all actions up (even the bad ones!)
            advantages = q_values
        else:
            # Use the critic (value network) as a baseline
            # The critic predicts: "What's the expected value from this state?"
            # 
            # This REDUCES VARIANCE because we're measuring relative performance
            # Advantage = "How much better is this action vs the average action?"
            # 
            # Convert observations to torch, run through critic, convert back
            values = self.critic.network(ptu.from_numpy(obs))
            values = ptu.to_numpy(values).squeeze()
            assert values.shape == q_values.shape

            if self.gae_lambda is None:
                # Simple advantage: A(s,a) = Q(s,a) - V(s)
                # 
                # Interpretation:
                # - Q(s,a) = actual return from taking action a
                # - V(s) = expected return (baseline)
                # - Advantage = how much better than expected
                # 
                # Example:
                # Q = [100, 105, 98], V = [102, 103, 97]
                # A = [-2, +2, +1]
                # Now we see: action 0 was WORSE than expected!
                advantages = q_values - values
            else:
                # Generalized Advantage Estimation (GAE)
                # This is an advanced technique that balances bias vs variance
                # 
                # GAE Formula:
                # A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
                # where δ_t = r_t + γV(s_{t+1}) - V(s_t)  (TD error)
                # 
                # Intuition:
                # - λ=0: A_t = δ_t (low variance, high bias - only 1-step ahead)
                # - λ=1: A_t = Q_t - V_t (high variance, low bias - full Monte Carlo)
                # - λ=0.95: balanced trade-off (common choice)
                batch_size = obs.shape[0]

                # HINT: append a dummy T+1 value for simpler recursive calculation
                values = np.append(values, [0])
                advantages = np.zeros(batch_size + 1)

                for i in reversed(range(batch_size)):
                    # Recursively compute advantage estimates starting from timestep T
                    # Working backwards from the end of the trajectory
                    
                    # Check if this is the last timestep in a trajectory
                    if terminals[i]:
                        # Episode ended: next state value is 0
                        next_value = 0
                    else:
                        # Episode continues: use the next state's value
                        next_value = values[i + 1]
                    
                    # Compute TD error: δ_t = r_t + γV(s_{t+1}) - V(s_t)
                    # This measures: "Was this state better or worse than we expected?"
                    delta = rewards[i] + self.gamma * next_value - values[i]
                    
                    # Recursive GAE formula: A_t = δ_t + (γλ)A_{t+1}
                    # If terminal, advantage is just the TD error (no future)
                    if terminals[i]:
                        advantages[i] = delta
                    else:
                        advantages[i] = delta + self.gamma * self.gae_lambda * advantages[i + 1]

                # remove dummy advantage
                advantages = advantages[:-1]

        # Normalize advantages to have mean=0 and std=1
        # This is a common trick to stabilize training
        # 
        # Why normalize?
        # - Makes learning rate more consistent across different reward scales
        # - Prevents one trajectory with huge rewards from dominating
        # - Helps the optimizer converge faster
        # 
        # Example: advantages = [100, 105, 95] → normalized = [-0.7, +0.7, -0.7]
        if self.normalize_advantages:
            advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
            # Note: +1e-8 prevents division by zero if all advantages are the same

        return advantages

    def _discounted_return(self, rewards: Sequence[float]) -> Sequence[float]:
        """
        Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns
        a list where each index t contains sum_{t'=0}^T gamma^t' r_{t'}

        Note that all entries of the output list should be the exact same because each sum is from 0 to T (and doesn't
        involve t)!
        
        Example:
            rewards = [1, 2, 3], gamma = 0.9
            return = 1 + 0.9*2 + 0.81*3 = 1 + 1.8 + 2.43 = 5.23
            output = [5.23, 5.23, 5.23]  (same for all timesteps!)
            
        Why? In trajectory-based PG, we use the TOTAL trajectory return
        as the Q-value for every state in that trajectory.
        """
        # Calculate the discounted sum: r_0 + gamma*r_1 + gamma^2*r_2 + ...
        total_return = 0
        for t, reward in enumerate(rewards):
            total_return += (self.gamma ** t) * reward
        
        # Return a list where every entry is the same total return
        return [total_return] * len(rewards)


    def _discounted_reward_to_go(self, rewards: Sequence[float]) -> Sequence[float]:
        """
        Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns a list where the entry
        in each index t' is sum_{t'=t}^T gamma^(t'-t) * r_{t'}.
        
        This is the "reward-to-go" - only future rewards from timestep t onwards.
        
        Example:
            rewards = [1, 2, 3], gamma = 0.9
            
            t=0: Q[0] = 1 + 0.9*2 + 0.81*3 = 5.23
            t=1: Q[1] = 2 + 0.9*3 = 4.7
            t=2: Q[2] = 3
            
            output = [5.23, 4.7, 3]
        
        Why? This is more accurate! The Q-value at time t should only
        depend on rewards from t onwards, not past rewards.
        
        Efficient implementation: Work backwards from the end!
        """
        n = len(rewards)
        q_values = np.zeros(n)
        
        # Start from the last timestep and work backwards
        # This is more efficient than recomputing sums
        q_values[-1] = rewards[-1]  # Last timestep: only its own reward
        
        for t in reversed(range(n - 1)):
            # Q[t] = r[t] + gamma * Q[t+1]
            # This recursively builds up: r[t] + gamma*r[t+1] + gamma^2*r[t+2] + ...
            q_values[t] = rewards[t] + self.gamma * q_values[t + 1]
        
        return q_values
