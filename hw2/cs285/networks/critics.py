import itertools
from torch import nn
from torch.nn import functional as F
from torch import optim

import numpy as np
import torch
from torch import distributions

from cs285.infrastructure import pytorch_util as ptu


class ValueCritic(nn.Module):
    """Value network, which takes an observation and outputs a value for that observation."""

    def __init__(
        self,
        ob_dim: int,
        n_layers: int,
        layer_size: int,
        learning_rate: float,
    ):
        super().__init__()

        self.network = ptu.build_mlp(
            input_size=ob_dim,
            output_size=1,
            n_layers=n_layers,
            size=layer_size,
        ).to(ptu.device)

        self.optimizer = optim.Adam(
            self.network.parameters(),
            learning_rate,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the critic network.
        
        The critic takes an observation and predicts how "good" that state is.
        Think of it as predicting: "If I'm in this state, how much total reward 
        can I expect to get from now until the episode ends?"
        
        Args:
            obs: Current observation/state (torch.Tensor)
        
        Returns:
            Value estimate (scalar per observation)
        
        Example:
            obs = [position=5, velocity=2]
            output = 150.5  (expected future reward from this state)
        """
        return self.network(obs)
        

    def update(self, obs: np.ndarray, q_values: np.ndarray) -> dict:
        """
        Update the critic network using gradient descent.
        
        This is the **training step** for the critic. We're teaching it to predict
        accurate value estimates by comparing predictions vs ground truth (q_values).
        
        Args:
            obs: Observations from trajectories (numpy array)
            q_values: Target values = sum of future rewards (numpy array)
                      These are the "labels" we're training towards
        
        How it works:
            1. Forward pass: predict values for observations
            2. Calculate error: MSE between predictions and targets
            3. Backward pass: compute gradients showing how to improve
            4. Optimizer step: update network weights to reduce error
        
        Real analogy:
            - You're learning to estimate house prices
            - obs = house features (size, location, etc.)
            - q_values = actual house prices (ground truth)
            - The network learns: features → price prediction
        
        Returns:
            Dictionary with loss for logging
        """
        obs = ptu.from_numpy(obs)
        q_values = ptu.from_numpy(q_values)

        # Forward pass: get value predictions for all observations
        # predictions shape: (batch_size, 1)
        predictions = self.forward(obs)
        
        # Calculate loss: Mean Squared Error
        # Loss = average of (prediction - target)^2 for all samples
        # Lower loss = better predictions
        # MSE is common for value estimation (similar to regression)
        loss = F.mse_loss(predictions, q_values)
        
        # Backward pass: compute gradients
        # Zero old gradients from previous step
        self.optimizer.zero_grad()
        # Compute how much each weight affects the loss
        loss.backward()
        # Take a step: update weights using gradient descent
        # weights = weights - learning_rate * gradients
        self.optimizer.step()

        return {
            "Baseline Loss": ptu.to_numpy(loss),
        }