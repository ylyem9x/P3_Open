"""概率传播 Actor 网络"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional

from rl_p3.modules.probabilistic_layers import ProbabilisticLinear, ProbabilisticELU


class ProbabilisticActor(nn.Module):
    """概率传播 Actor 网络
    
    使用矩匹配（moment matching）通过网络传播输入的均值和方差。
    
    当输入方差很小时（小于 var_threshold），跳过方差传播以减少计算量。
    """
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list, 
                 activation: str = "elu", var_threshold: float = 1e-6):
        super().__init__()
        self.var_threshold = var_threshold
        self.activation = activation
        
        # 构建概率传播层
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
        """前向传播
        
        Args:
            mu: 输入均值 [batch, input_dim]
            var: 输入方差 [batch, input_dim]，如果为 None 则使用零方差
            propagate_var: 是否传播方差。当 sample_times > 1 时应设为 False，
                          此时使用确定性前向传播（蒙特卡洛采样替代方差传播）
        
        Returns:
            mu_out: 输出均值 [batch, output_dim]
            var_out: 输出方差 [batch, output_dim]
        """
        # 确定性路径：当不需要传播方差时（sample_times > 1 的蒙特卡洛模式）
        if var is None or not propagate_var:
            for layer in self.layers:
                if isinstance(layer, ProbabilisticLinear):
                    mu = torch.nn.functional.linear(mu, layer.weight, layer.bias)
                elif isinstance(layer, ProbabilisticELU):
                    mu = torch.nn.functional.elu(mu, alpha=layer.alpha)
            return mu, torch.zeros_like(mu)
        
        # 完整的概率传播路径（sample_times = 1 时使用）
        for layer in self.layers:
            mu, var = layer(mu, var)
        return mu, var

    def __getitem__(self, idx):
        return self.layers[idx]

    def __len__(self):
        return len(self.layers)

