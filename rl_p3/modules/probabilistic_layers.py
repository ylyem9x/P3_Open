import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ProbabilisticLinear(nn.Module):
    """
    Linear layer that propagates mean and variance.
    Assumes independent inputs (diagonal covariance).
    """
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, mu, var):
        """
        Args:
            mu: Mean of input distribution [batch_size, in_features]
            var: Variance of input distribution [batch_size, in_features]
        Returns:
            mu_out: Mean of output distribution [batch_size, out_features]
            var_out: Variance of output distribution [batch_size, out_features]
        """
        # Mean propagation: E[Wx + b] = W E[x] + b
        mu_out = F.linear(mu, self.weight, self.bias)
        
        # Variance propagation: Var[Wx + b] = W^2 Var[x] (assuming independence)
        weight_sq = self.weight.pow(2)
        var_out = F.linear(var, weight_sq, None)
        
        return mu_out, var_out

    def extra_repr(self) -> str:
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias is not None
        )


class ProbabilisticELU(nn.Module):
    """
    ELU activation that propagates mean and variance analytically.
    f(x) = x if x > 0 else alpha * (exp(x) - 1)
    """
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, mu, var):
        """
        Args:
            mu: Mean of input distribution
            var: Variance of input distribution
        Returns:
            mu_out: Mean of output distribution
            var_out: Variance of output distribution
        """
        original_dtype = mu.dtype
        
        var = var.clamp(min=1e-6, max=10.0)
        std = torch.sqrt(var)
        
        mu = mu.clamp(-20.0, 20.0)
        
        beta = mu / std
        beta = beta.clamp(-20.0, 20.0)
        
        # PDF and CDF values at boundary
        pdf_beta = (1.0 / math.sqrt(2 * math.pi)) * torch.exp(-0.5 * beta**2)
        cdf_beta = 0.5 * (1 + torch.erf(beta / math.sqrt(2)))
        
        cdf_beta = cdf_beta.clamp(1e-10, 1.0 - 1e-10)
        cdf_neg_beta = 1.0 - cdf_beta
        
        # --- Mean Calculation ---
        mean_lin = mu * cdf_beta + std * pdf_beta
        
        # E[exp(x) | x <= 0] * P(x <= 0)
        arg_1 = (-beta - std).clamp(-30.0, 30.0)
        log_cdf_1 = torch.special.log_ndtr(arg_1)
        
        exp_arg_1 = (mu + 0.5 * var + log_cdf_1).clamp(-40.0, 40.0)
        term_exp_1 = torch.exp(exp_arg_1)
        
        mean_exp = self.alpha * (term_exp_1 - cdf_neg_beta)
        
        mu_out = mean_lin + mean_exp
        
        # --- Variance Calculation ---
        sec_mom_lin = (mu**2 + var) * cdf_beta + mu * std * pdf_beta
        
        # E[exp(2x) | x <= 0] * P(x <= 0)
        arg_2 = (-beta - 2 * std).clamp(-30.0, 30.0)
        log_cdf_2 = torch.special.log_ndtr(arg_2)
        
        exp_arg_2 = (2 * mu + 2 * var + log_cdf_2).clamp(-40.0, 40.0)
        term1 = torch.exp(exp_arg_2)
        
        term2 = -2 * term_exp_1
        term3 = cdf_neg_beta
        
        sec_mom_exp = self.alpha**2 * (term1 + term2 + term3)
        
        sec_mom_out = sec_mom_lin + sec_mom_exp
        
        var_out = (sec_mom_out - mu_out**2).clamp(min=1e-6)
        
        return mu_out, var_out
