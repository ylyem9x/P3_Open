"""
VAE Encoder and Decoder Modules

Contains:
- ScanCNNEncoder / ScanCNNDecoder: CNN Encoder/Decoder for scan_dot height map
- ScanMLPEncoder / ScanMLPDecoder: MLP Encoder/Decoder for scan_dot
- ObsMLPEncoder / ObsMLPDecoder: MLP Encoder/Decoder for obs_his
"""
from __future__ import annotations

import torch
import torch.nn as nn

from rl_p3.networks import MLP


def get_activation(name: str):
    """Get activation function"""
    activations = {
        "elu": nn.ELU(),
        "relu": nn.ReLU(),
        "leaky_relu": nn.LeakyReLU(0.1),
        "tanh": nn.Tanh(),
        "selu": nn.SELU(),
    }
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}. Available: {list(activations.keys())}")
    return activations[name]


def compute_same_padding(kernel_size: int, stride: int = 1) -> int:
    """Calculate padding required to maintain dimensions (or scale by stride)"""
    return (kernel_size - 1) // 2


def compute_conv_output_size(input_size: int, kernel_size: int, stride: int, padding: int) -> int:
    """Calculate convolution output size"""
    return (input_size + 2 * padding - kernel_size) // stride + 1


class ScanCNNEncoder(nn.Module):
    """
    CNN Encoder: Process scan_dot height map
    
    Network Structure:
        Input [B, 1, H, W]
        -> Conv2d -> BN -> Act  (Repeat N layers)
        -> Flatten
        -> FC -> Act -> FC_mu, FC_logvar
        Output: mu, logvar [B, latent_dim]
    """
    def __init__(
        self,
        scan_height: int = 17,
        scan_width: int = 11,
        latent_dim: int = 20,
        cnn_channels: list = [16, 32],      # Output channels per layer
        cnn_kernel_sizes: list = [5, 5],    # Kernel size per layer
        cnn_strides: list = [1, 1],         # Stride per layer
        cnn_activation: str = "elu",        # CNN activation function
        fc_hidden_dim: int = 256,           # FC intermediate layer dimension
    ):
        super().__init__()
        self.scan_height = scan_height
        self.scan_width = scan_width
        self.latent_dim = latent_dim
        
        # === Build CNN Layers ===
        # Format: Conv -> BN -> Activation
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.activation = get_activation(cnn_activation)
        
        in_channels = 1
        h, w = scan_height, scan_width
        
        for out_channels, kernel_size, stride in zip(cnn_channels, cnn_kernel_sizes, cnn_strides):
            padding = compute_same_padding(kernel_size, stride)
            self.convs.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
            self.bns.append(nn.BatchNorm2d(out_channels))
            # Update dimensions
            h = compute_conv_output_size(h, kernel_size, stride, padding)
            w = compute_conv_output_size(w, kernel_size, stride, padding)
            in_channels = out_channels
        
        # === Build FC Layers ===
        cnn_flat_dim = in_channels * h * w
        self.fc_hidden = nn.Linear(cnn_flat_dim, fc_hidden_dim)
        self.fc_mu = nn.Linear(fc_hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(fc_hidden_dim, latent_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        for conv in self.convs:
            nn.init.orthogonal_(conv.weight, gain=0.1)
            nn.init.zeros_(conv.bias)
        nn.init.orthogonal_(self.fc_hidden.weight, gain=0.1)
        nn.init.zeros_(self.fc_hidden.bias)
        nn.init.orthogonal_(self.fc_mu.weight, gain=0.01)
        nn.init.zeros_(self.fc_mu.bias)
        nn.init.orthogonal_(self.fc_logvar.weight, gain=0.01)
        nn.init.constant_(self.fc_logvar.bias, -1.0)
    
    def forward(self, scan_dot: torch.Tensor):
        """
        Args:
            scan_dot: [batch, scan_height * scan_width]
        Returns:
            mu, logvar: [batch, latent_dim]
        """
        batch_size = scan_dot.shape[0]
        x = scan_dot.view(batch_size, 1, self.scan_height, self.scan_width)
        
        # CNN: Conv -> BN -> Activation
        for conv, bn in zip(self.convs, self.bns):
            x = self.activation(bn(conv(x)))
        
        # Flatten -> FC
        x = x.view(batch_size, -1)
        x = self.activation(self.fc_hidden(x))
        
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x).clamp(-5.0, 5.0)
        
        return mu, logvar


class ScanCNNDecoder(nn.Module):
    """
    CNN Decoder: Reconstruct scan_dot height map
    
    Network Structure:
        Input [B, input_dim]
        -> FC -> Act -> FC -> Act
        -> Reshape [B, C, H', W']
        -> DeConv2d -> BN -> Act  (Repeat N layers, last layer has no BN/Act)
        Output: [B, scan_height * scan_width]
    """
    def __init__(
        self,
        input_dim: int,  # esti_dim + total_latent_dim (+ action_dim if use_action)
        scan_height: int = 17,
        scan_width: int = 11,
        cnn_channels: list = [16, 32],      # Encoder output channels (used in reverse)
        cnn_kernel_sizes: list = [5, 5],    # Kernel size per layer
        cnn_strides: list = [1, 1],         # Stride per layer
        cnn_activation: str = "elu",        # CNN activation function
        fc_hidden_dim: int = 256,           # FC intermediate layer dimension
    ):
        super().__init__()
        self.scan_height = scan_height
        self.scan_width = scan_width
        self.activation = get_activation(cnn_activation)
        
        # Calculate Encoder layer sizes (large to small)
        # layer_sizes[i] = (h, w) is the input size for the i-th Conv layer
        layer_sizes = [(scan_height, scan_width)]
        h, w = scan_height, scan_width
        for kernel_size, stride in zip(cnn_kernel_sizes, cnn_strides):
            padding = compute_same_padding(kernel_size, stride)
            h = compute_conv_output_size(h, kernel_size, stride, padding)
            w = compute_conv_output_size(w, kernel_size, stride, padding)
            layer_sizes.append((h, w))
        
        # Encoder final output size
        self.inner_h = layer_sizes[-1][0]
        self.inner_w = layer_sizes[-1][1]
        self.inner_channels = cnn_channels[-1]
        
        # === Build FC Layers ===
        cnn_flat_dim = self.inner_channels * self.inner_h * self.inner_w
        self.fc1 = nn.Linear(input_dim, fc_hidden_dim)
        self.fc2 = nn.Linear(fc_hidden_dim, cnn_flat_dim)
        
        # === Build DeConv Layers (Reverse) ===
        # Decoder needs to recover from layer_sizes[-1] to layer_sizes[0]
        # Reverse traversal: cn -> ... -> c1 -> 1
        self.deconvs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        reversed_channels = list(reversed(cnn_channels))  # [cn, ..., c1]
        reversed_kernels = list(reversed(cnn_kernel_sizes))
        reversed_strides = list(reversed(cnn_strides))
        reversed_sizes = list(reversed(layer_sizes))  # [inner, ..., original]
        
        in_channels = reversed_channels[0]
        for i, (out_channels, kernel_size, stride) in enumerate(
            zip(reversed_channels[1:] + [1], reversed_kernels, reversed_strides)
        ):
            padding = compute_same_padding(kernel_size, stride)
            
            # Current layer input size and target output size
            cur_h, cur_w = reversed_sizes[i]
            target_h, target_w = reversed_sizes[i + 1]
            
            # Calculate output_padding to match target size
            # ConvTranspose2d: out = (in - 1) * stride - 2 * padding + kernel_size + output_padding
            out_h = (cur_h - 1) * stride - 2 * padding + kernel_size
            out_w = (cur_w - 1) * stride - 2 * padding + kernel_size
            output_padding_h = target_h - out_h
            output_padding_w = target_w - out_w
            
            # output_padding must be in [0, stride-1]
            output_padding_h = max(0, min(output_padding_h, stride - 1))
            output_padding_w = max(0, min(output_padding_w, stride - 1))
            
            self.deconvs.append(nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size, stride, padding, 
                output_padding=(output_padding_h, output_padding_w)
            ))
            if out_channels != 1:  # No BN for last layer
                self.bns.append(nn.BatchNorm2d(out_channels))
            in_channels = out_channels
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.orthogonal_(self.fc1.weight, gain=0.1)
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.1)
        nn.init.zeros_(self.fc2.bias)
        for deconv in self.deconvs:
            nn.init.orthogonal_(deconv.weight, gain=0.1)
            nn.init.zeros_(deconv.bias)
    
    def forward(self, z: torch.Tensor):
        """
        Args:
            z: [batch, input_dim]
        Returns:
            scan_recon: [batch, scan_height * scan_width]
        """
        batch_size = z.shape[0]
        
        # FC: input -> hidden -> cnn_flat
        x = self.activation(self.fc1(z))
        x = self.activation(self.fc2(x))
        
        # Reshape to [B, C, H, W]
        x = x.view(batch_size, self.inner_channels, self.inner_h, self.inner_w)
        
        # DeConv: (DeConv -> BN -> Act) ... -> DeConv (No BN/Act for last layer)
        for i, deconv in enumerate(self.deconvs):
            x = deconv(x)
            if i < len(self.bns):  # Not the last layer
                x = self.activation(self.bns[i](x))
        
        # Flatten
        x = x.view(batch_size, -1)
        return x


class ScanMLPEncoder(nn.Module):
    """
    MLP Encoder: Process scan_dot
    
    Consistent interface with ScanCNNEncoder, using MLP instead of CNN.
    """
    def __init__(
        self,
        scan_height: int = 17,
        scan_width: int = 11,
        latent_dim: int = 20,
        hidden_dims: list = [256, 256],
        activation: str = "elu",
    ):
        super().__init__()
        self.scan_height = scan_height
        self.scan_width = scan_width
        self.latent_dim = latent_dim
        
        input_dim = scan_height * scan_width
        # MLP output mu + logvar
        output_dim = latent_dim * 2
        self.mlp = MLP(input_dim, output_dim, hidden_dims, activation)
    
    def forward(self, scan_dot: torch.Tensor):
        """
        Args:
            scan_dot: [batch, scan_height * scan_width]
        Returns:
            mu, logvar: [batch, latent_dim]
        """
        output = self.mlp(scan_dot)
        mu = output[:, :self.latent_dim]
        logvar = output[:, self.latent_dim:].clamp(-5.0, 5.0)
        return mu, logvar


class ScanMLPDecoder(nn.Module):
    """
    MLP Decoder: Reconstruct scan_dot
    
    Consistent interface with ScanCNNDecoder, using MLP instead of CNN.
    """
    def __init__(
        self,
        input_dim: int,  # scan_latent_dim (or more if use_full_decoder_input)
        scan_height: int = 17,
        scan_width: int = 11,
        hidden_dims: list = [256, 256],
        activation: str = "elu",
    ):
        super().__init__()
        self.scan_height = scan_height
        self.scan_width = scan_width
        
        output_dim = scan_height * scan_width
        self.mlp = MLP(input_dim, output_dim, hidden_dims, activation)
    
    def forward(self, z: torch.Tensor):
        """
        Args:
            z: [batch, input_dim]
        Returns:
            scan_recon: [batch, scan_height * scan_width]
        """
        return self.mlp(z)


class ObsMLPEncoder(nn.Module):
    """MLP Encoder: Process obs_his"""
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        esti_dim: int,
        hidden_dims: list = [256, 256],
        activation: str = "elu",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.esti_dim = esti_dim
        
        # MLP output esti + mu + logvar
        output_dim = esti_dim + latent_dim * 2
        self.mlp = MLP(input_dim, output_dim, hidden_dims, activation)
    
    def forward(self, obs_his: torch.Tensor):
        """
        Args:
            obs_his: [batch, obs_his_dim]
        Returns:
            esti: [batch, esti_dim]
            mu: [batch, latent_dim]
            logvar: [batch, latent_dim]
        """
        output = self.mlp(obs_his)
        esti = output[:, :self.esti_dim]
        mu = output[:, self.esti_dim:self.esti_dim + self.latent_dim]
        logvar = output[:, self.esti_dim + self.latent_dim:]
        # Clamp logvar to prevent numerical issues
        logvar = logvar.clamp(-5.0, 5.0)
        return esti, mu, logvar


class ObsMLPDecoder(nn.Module):
    """MLP Decoder: Reconstruct obs"""
    def __init__(
        self,
        input_dim: int,  # esti_dim + total_latent_dim (+ action_dim if use_action)
        output_dim: int,  # obs_recon_dim
        hidden_dims: list = [256, 256],
        activation: str = "elu",
    ):
        super().__init__()
        self.mlp = MLP(input_dim, output_dim, hidden_dims, activation)
    
    def forward(self, z: torch.Tensor):
        """
        Args:
            z: [batch, input_dim]
        Returns:
            obs_recon: [batch, output_dim]
        """
        return self.mlp(z)
