"""概率传播 Actor 网络及 GMM 方差拆解工具"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional

from rl_p3.modules.probabilistic_layers import ProbabilisticLinear, ProbabilisticELU


class ProbabilisticActor(nn.Module):
    """概率传播 Actor 网络
    
    使用矩匹配（moment matching）通过网络传播输入的均值和方差。
    支持 GMM 模式下对多个子高斯分别进行矩传播。
    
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

    def forward(self, mu: torch.Tensor, var: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """前向传播
        
        Args:
            mu: 输入均值 [batch, input_dim]
            var: 输入方差 [batch, input_dim]，如果为 None 则使用零方差
        
        Returns:
            mu_out: 输出均值 [batch, output_dim]
            var_out: 输出方差 [batch, output_dim]
        """
        # 快速路径：当方差为 None 或足够小时，跳过方差传播
        if var is None or var.max().item() < self.var_threshold:
            # 直接使用 layers 的权重进行确定性前向传播
            for layer in self.layers:
                if isinstance(layer, ProbabilisticLinear):
                    mu = torch.nn.functional.linear(mu, layer.weight, layer.bias)
                elif isinstance(layer, ProbabilisticELU):
                    mu = torch.nn.functional.elu(mu, alpha=layer.alpha)
            return mu, torch.zeros_like(mu)
        
        # 完整的概率传播路径
        for layer in self.layers:
            mu, var = layer(mu, var)
        return mu, var

    def __getitem__(self, idx):
        return self.layers[idx]

    def __len__(self):
        return len(self.layers)


def generate_gmm_centers(
    mu: torch.Tensor, 
    var: torch.Tensor, 
    K: int, 
    lambda_ratio: float = 0.8
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    生成 GMM 的 K 个子高斯中心点和子方差
    
    基于全方差公式：Var_total = Var_between + Var_within
    - Var_between = lambda * Var_total (位置散布)
    - Var_within = (1 - lambda) * Var_total (子高斯方差)
    
    采样点经过正交化处理，确保：
    - 均值为 0
    - 方差为 1（在每个维度上）
    
    这样混合后的分布能精确还原原始分布的前二阶矩。
    
    Args:
        mu: [batch, dim] 原始 latent 均值
        var: [batch, dim] 原始 latent 方差 (对角协方差，已是 sigma^2 而非 logvar)
        K: 子高斯数量
        lambda_ratio: 位置散布占总方差的比例，默认 0.8
    
    Returns:
        mu_k: [batch * K, dim] K 个子高斯中心
        var_sub: [batch, dim] 子高斯方差 (所有子高斯共享同一方差)
    """
    batch, dim = mu.shape
    device = mu.device
    dtype = mu.dtype
    
    # Step 1: 生成标准采样点
    eps = torch.randn(K, dim, device=device, dtype=dtype)
    
    # Step 2: 正交化 - 零均值、单位方差
    # 减去均值使得样本均值为 0
    eps = eps - eps.mean(dim=0, keepdim=True)
    # 除以标准差使得样本方差为 1
    eps_std = eps.std(dim=0, keepdim=True).clamp(min=1e-6)
    eps = eps / eps_std
    
    # Step 3: 计算位置散布标准差
    # spread_std = sqrt(lambda * var)
    spread_std = torch.sqrt(lambda_ratio * var)  # [batch, dim]
    
    # Step 4: 生成 K 个子高斯中心
    # mu_k = mu + eps * spread_std
    mu_expanded = mu.unsqueeze(1).expand(-1, K, -1)  # [batch, K, dim]
    eps_expanded = eps.unsqueeze(0).expand(batch, -1, -1)  # [batch, K, dim]
    spread_expanded = spread_std.unsqueeze(1).expand(-1, K, -1)  # [batch, K, dim]
    
    mu_k = mu_expanded + eps_expanded * spread_expanded  # [batch, K, dim]
    mu_k = mu_k.reshape(batch * K, dim)  # [batch * K, dim]
    
    # Step 5: 计算子高斯方差
    var_sub = (1 - lambda_ratio) * var  # [batch, dim]
    
    return mu_k, var_sub
