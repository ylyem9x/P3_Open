"""Probabilistic Propagation Actor Network"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional

from rl_p3.modules.probabilistic_layers import ProbabilisticLinear, ProbabilisticELU


class ProbabilisticActor(nn.Module):
    """Probabilistic Propagation Actor Network
    
    Propagates input means and variances through the network using moment matching.
    
    When input variance is small (less than var_threshold), variance propagation is skipped to reduce computation.
    """
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list, 
                 activation: str = "elu", var_threshold: float = 1e-6):
        super().__init__()
        self.var_threshold = var_threshold
        self.activation = activation
        
        # Build probabilistic layers
        layers = []
        prev_dim = input_dim
        for dim in hidden_dims:
            layers.append(ProbabilisticLinear(prev_dim, dim))
            if activation == "elu":
                layers.append(ProbabilisticELU())
            else:
                raise NotImplementedError(f"Probabilistic activation {activation} not implemented")
            prev_dim = dim
        layers.append(ProbabilisticLinear(prev_dim, output_dim))
        self.layers = nn.ModuleList(layers)

    def forward(self, mu: torch.Tensor, var: Optional[torch.Tensor] = None, 
                propagate_var: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass
        
        Args:
            mu: Input mean [batch, input_dim]
            var: Input variance [batch, input_dim], use zero variance if None
            propagate_var: Whether to propagate variance. Should be set to False when sample_times > 1,
                          using deterministic forward propagation (Monte Carlo sampling replaces variance propagation)
        
        Returns:
            mu_out: Output mean [batch, output_dim]
            var_out: Output variance [batch, output_dim]
        """
        # Deterministic path: when variance propagation is not needed (Monte Carlo mode with sample_times > 1)
        if var is None or not propagate_var:
            for layer in self.layers:
                if isinstance(layer, ProbabilisticLinear):
                    mu = torch.nn.functional.linear(mu, layer.weight, layer.bias)
                elif isinstance(layer, ProbabilisticELU):
                    mu = torch.nn.functional.elu(mu, alpha=layer.alpha)
                else:
                    mu = layer(mu)
            return mu, torch.zeros_like(mu)
        
        # Full probabilistic propagation path (used when sample_times = 1)
        for layer in self.layers:
            mu, var = layer(mu, var)
        return mu, var

    def __getitem__(self, idx):
        return self.layers[idx]

    def __len__(self):
        return len(self.layers)

