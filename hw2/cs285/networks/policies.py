import itertools
from torch import nn
from torch.nn import functional as F
from torch import optim

import numpy as np
import torch
from torch import distributions

from cs285.infrastructure import pytorch_util as ptu


class MLPPolicy(nn.Module):
    """Base MLP policy, which can take an observation and output a distribution over actions.

    This class should implement the `forward` and `get_action` methods. The `update` method should be written in the
    subclasses, since the policy update rule differs for different algorithms.
    """

    def __init__(
        self,
        ac_dim: int,
        ob_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        if discrete:
            self.logits_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            parameters = self.logits_net.parameters()
        else:
            self.mean_net = ptu.build_mlp(
                input_size=ob_dim,
                output_size=ac_dim,
                n_layers=n_layers,
                size=layer_size,
            ).to(ptu.device)
            self.logstd = nn.Parameter(
                torch.zeros(ac_dim, dtype=torch.float32, device=ptu.device)
            )
            parameters = itertools.chain([self.logstd], self.mean_net.parameters())

        self.optimizer = optim.Adam(
            parameters,
            learning_rate,
        )

        self.discrete = discrete

    @torch.no_grad()
    def get_action(self, obs: np.ndarray) -> np.ndarray:
        """
        Takes a single observation (as a numpy array) and returns a single action.
        
        This is used during **rollout collection** (sampling trajectories).
        @torch.no_grad() means we don't compute gradients here - we're just doing inference.
        
        Args:
            obs: Single observation as numpy array
                 Shape: (ob_dim,) for one timestep
        
        Returns:
            action: Single action as numpy array
                    Shape: (ac_dim,)
        
        Example:
            obs = [x=5.2, y=3.1]  (robot position)
            → policy forward pass → distribution over actions
            → sample from distribution → action = [0.7, -0.3]  (velocity command)
        """
        # Convert numpy to torch tensor (compatible with GPU)
        obs = ptu.from_numpy(obs)
        
        # Get action distribution from forward pass
        # Returns either Categorical (discrete) or Normal (continuous)
        dist = self.forward(obs)
        
        # Sample action from distribution
        # This is STOCHASTIC - same observation can produce different actions
        # (Good for exploration during training)
        action = dist.sample()
        
        # Convert back to numpy (for environment)
        action = ptu.to_numpy(action)

        return action

    def forward(self, obs: torch.FloatTensor):
        """
        Forward pass that converts observations to action distributions.
        
        This returns a DISTRIBUTION, not a single action. Why?
        - During training: we need probabilities to compute loss
        - Distributions give us .log_prob() for the policy gradient formula
        - Distributions give us .sample() for exploration
        
        We have TWO paths based on action space type:
        """
        if self.discrete:
            # DISCRETE ACTION SPACE (e.g., {Up, Down, Left, Right})
            # ────────────────────────────────────────────────────
            # 1. Network outputs logits (unnormalized scores for each action)
            #    logits shape: (batch_size, num_actions)
            #    Example: logits = [2.1, 0.5, -1.3]  (for 3 actions)
            #    Interpretation:
            #    - Action 0 has score 2.1 (good!)
            #    - Action 1 has score 0.5 (okay)
            #    - Action 2 has score -1.3 (bad!)
            #
            # 2. Categorical distribution converts logits → probabilities
            #    Probabilities: [0.75, 0.20, 0.05]
            #    Via softmax: P(action_i) = exp(logits_i) / sum(exp(logits))
            logits = self.logits_net(obs)
            return distributions.Categorical(logits=logits)
        else:
            # CONTINUOUS ACTION SPACE (e.g., joint angles, velocities)

            # 1. Network outputs mean action
            #    mean shape: (batch_size, action_dim)
            #    Example: mean = [0.5, -0.3]  (for 2D continuous control)
            #
            # 2. Learn standard deviation (logstd) as network parameter
            #    logstd starts at 0 → std = exp(0) = 1
            #    The network learns how confident it should be
            #    Higher std = more exploration
            #    Lower std = more confident
            #
            # 3. Normal distribution represents continuous action space
            #    Normal(mean=0.5, std=0.8) can sample: 0.3, 0.7, 0.2, etc.
            mean = self.mean_net(obs)
            std = torch.exp(self.logstd)
            return distributions.Normal(mean, std)
        return None

    def update(self, obs: np.ndarray, actions: np.ndarray, *args, **kwargs) -> dict:
        """Performs one iteration of gradient descent on the provided batch of data."""
        raise NotImplementedError


class MLPPolicyPG(MLPPolicy):
    """Policy subclass for the policy gradient algorithm."""

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
    ) -> dict:
        """
        Policy Gradient Actor Update - The CORE of policy gradient algorithms!
        
        Goal: Make good actions MORE likely and bad actions LESS likely
        
        The Policy Gradient Formula:
        ∇J(θ) = E[∇ log π(a|s) * A(s,a)]
        
        Where:
        - ∇ log π(a|s) = gradient of log probability of action a in state s
        - A(s,a) = advantage (how much better is this action than average?)
        - E[] = expected value over batch
        
        Intuition: If advantage is positive → increase log prob of this action 
                   If advantage is negative → decrease log prob of this action 
        
        Why log probabilities?
        - log is monotonic: maximizing log(p) is same as maximizing p
        - But log is numerically stable and differentiable
        - log(0.9) is way different from log(0.1) - captures gradient info
        """
        obs = ptu.from_numpy(obs)
        actions = ptu.from_numpy(actions)
        advantages = ptu.from_numpy(advantages)

        # Get action distribution from policy for observed states
        # This is critical: we're evaluating the actions we ACTUALLY took
        dist = self.forward(obs)
        
        # Compute log probabilities of the actions that were taken
        # log_probs shape: (batch_size,)
        # Example: if action had 80% probability → log_prob ≈ -0.22
        log_probs = dist.log_prob(actions)
        
        # For continuous actions (Normal distribution), log_prob returns per-dimension
        # We need to sum across action dimensions to get scalar log prob per sample
        if not self.discrete:
            log_probs = log_probs.sum(dim=-1)
        
        # Policy Gradient Loss
        # ────────────────────
        # loss = -E[log_prob * advantage]
        #
        # Why the NEGATIVE sign?
        # PyTorch optimizers minimize loss, but we want to maximize:
        #   E[log_prob * advantage]
        # So we negate it to minimize the negative (= maximize the positive)
        #
        # Example calculation:
        # Batch: [(state1, action1, adv1=+5), (state2, action2, adv2=-2)]
        # log_probs: [-0.1, -0.3]
        # loss = -mean([-0.1*5 + -0.3*(-2)])
        #      = -mean([-0.5 + 0.6])
        #      = -mean([0.1])
        #      = -0.1
        #
        # Gradient descent will DECREASE this negative value (= increase positive gradient)
        loss = -(log_probs * advantages).mean()
        
        # Standard PyTorch training loop:
        self.optimizer.zero_grad()  # Clear old gradients
        loss.backward()              # Compute gradients
        self.optimizer.step()        # Update weights

        return {
            "Actor Loss": ptu.to_numpy(loss),
        }
