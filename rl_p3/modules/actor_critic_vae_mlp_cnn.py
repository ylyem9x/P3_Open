from __future__ import annotations

import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch.distributions import Normal
from typing import Optional

from rl_p3.networks import MLP, EmpiricalNormalization
from rl_p3.modules.probabilistic_actor import ProbabilisticActor, generate_gmm_centers

def get_activation(name: str):
    """获取激活函数"""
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
    """计算保持维度（或按stride缩放）所需的padding"""
    return (kernel_size - 1) // 2


def compute_conv_output_size(input_size: int, kernel_size: int, stride: int, padding: int) -> int:
    """计算卷积输出尺寸"""
    return (input_size + 2 * padding - kernel_size) // stride + 1


class ScanCNNEncoder(nn.Module):
    """
    CNN 编码器：处理 scan_dot 高度图
    
    网络结构：
        Input [B, 1, H, W]
        -> Conv2d -> BN -> Act  (重复 N 层)
        -> Flatten
        -> FC -> Act -> FC_mu, FC_logvar
        Output: mu, logvar [B, latent_dim]
    """
    def __init__(
        self,
        scan_height: int = 17,
        scan_width: int = 11,
        latent_dim: int = 20,
        cnn_channels: list = [16, 32],      # 每层输出通道数，长度=层数
        cnn_kernel_sizes: list = [5, 5],    # 每层卷积核大小
        cnn_strides: list = [1, 1],         # 每层步长
        cnn_activation: str = "elu",        # CNN 激活函数
        fc_hidden_dim: int = 256,           # FC 中间层维度
    ):
        super().__init__()
        self.scan_height = scan_height
        self.scan_width = scan_width
        self.latent_dim = latent_dim
        
        # === 构建 CNN 层 ===
        # 格式：Conv -> BN -> Activation
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.activation = get_activation(cnn_activation)
        
        in_channels = 1
        h, w = scan_height, scan_width
        
        for out_channels, kernel_size, stride in zip(cnn_channels, cnn_kernel_sizes, cnn_strides):
            padding = compute_same_padding(kernel_size, stride)
            self.convs.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
            self.bns.append(nn.BatchNorm2d(out_channels))
            # 更新尺寸
            h = compute_conv_output_size(h, kernel_size, stride, padding)
            w = compute_conv_output_size(w, kernel_size, stride, padding)
            in_channels = out_channels
        
        # === 构建 FC 层 ===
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
    CNN 解码器：重构 scan_dot 高度图
    
    网络结构：
        Input [B, input_dim]
        -> FC -> Act -> FC -> Act
        -> Reshape [B, C, H', W']
        -> DeConv2d -> BN -> Act  (重复 N 层，最后一层无 BN/Act)
        Output: [B, scan_height * scan_width]
    """
    def __init__(
        self,
        input_dim: int,  # esti_dim + total_latent_dim (+ action_dim if use_action)
        scan_height: int = 17,
        scan_width: int = 11,
        cnn_channels: list = [16, 32],      # Encoder 的输出通道（反向使用）
        cnn_kernel_sizes: list = [5, 5],    # 每层卷积核大小
        cnn_strides: list = [1, 1],         # 每层步长
        cnn_activation: str = "elu",        # CNN 激活函数
        fc_hidden_dim: int = 256,           # FC 中间层维度
    ):
        super().__init__()
        self.scan_height = scan_height
        self.scan_width = scan_width
        self.activation = get_activation(cnn_activation)
        
        # 计算 Encoder 各层的尺寸（从大到小）
        # layer_sizes[i] = (h, w) 是第 i 层 Conv 输入的尺寸
        layer_sizes = [(scan_height, scan_width)]
        h, w = scan_height, scan_width
        for kernel_size, stride in zip(cnn_kernel_sizes, cnn_strides):
            padding = compute_same_padding(kernel_size, stride)
            h = compute_conv_output_size(h, kernel_size, stride, padding)
            w = compute_conv_output_size(w, kernel_size, stride, padding)
            layer_sizes.append((h, w))
        
        # Encoder 最终输出尺寸
        self.inner_h = layer_sizes[-1][0]
        self.inner_w = layer_sizes[-1][1]
        self.inner_channels = cnn_channels[-1]
        
        # === 构建 FC 层 ===
        cnn_flat_dim = self.inner_channels * self.inner_h * self.inner_w
        self.fc1 = nn.Linear(input_dim, fc_hidden_dim)
        self.fc2 = nn.Linear(fc_hidden_dim, cnn_flat_dim)
        
        # === 构建 DeConv 层（反向） ===
        # Decoder 需要从 layer_sizes[-1] 恢复到 layer_sizes[0]
        # 反向遍历: cn -> ... -> c1 -> 1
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
            
            # 当前层输入尺寸和目标输出尺寸
            cur_h, cur_w = reversed_sizes[i]
            target_h, target_w = reversed_sizes[i + 1]
            
            # 计算 output_padding 使得反卷积输出正好等于目标尺寸
            # ConvTranspose2d: out = (in - 1) * stride - 2 * padding + kernel_size + output_padding
            out_h = (cur_h - 1) * stride - 2 * padding + kernel_size
            out_w = (cur_w - 1) * stride - 2 * padding + kernel_size
            output_padding_h = target_h - out_h
            output_padding_w = target_w - out_w
            
            # output_padding 必须在 [0, stride-1] 范围内
            output_padding_h = max(0, min(output_padding_h, stride - 1))
            output_padding_w = max(0, min(output_padding_w, stride - 1))
            
            self.deconvs.append(nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size, stride, padding, 
                output_padding=(output_padding_h, output_padding_w)
            ))
            if out_channels != 1:  # 最后一层不加 BN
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
        
        # DeConv: (DeConv -> BN -> Act) ... -> DeConv (最后一层无BN/Act)
        for i, deconv in enumerate(self.deconvs):
            x = deconv(x)
            if i < len(self.bns):  # 不是最后一层
                x = self.activation(self.bns[i](x))
        
        # Flatten
        x = x.view(batch_size, -1)
        return x


class ScanMLPEncoder(nn.Module):
    """
    MLP 编码器：处理 scan_dot
    
    与 ScanCNNEncoder 接口一致，使用 MLP 替代 CNN 进行编码。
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
        # MLP 输出 mu + logvar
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
    MLP 解码器：重构 scan_dot
    
    与 ScanCNNDecoder 接口一致，使用 MLP 替代 CNN 进行解码。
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
    """MLP 编码器：处理 obs_his"""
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
        
        # MLP 输出 esti + mu + logvar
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
    """MLP 解码器：重构 obs"""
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


class ActorCriticVAEMlpCnn(nn.Module):
    """
    MLP + CNN 混合 VAE 的 Actor-Critic 网络
    - MLP Encoder/Decoder 处理 obs_his
    - CNN Encoder/Decoder 处理 scan_dot (17x11 高度图)
    """
    is_recurrent = False

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        # MLP Encoder 参数 (处理 obs_his)
        obs_encoder_input_dim=480,  # obs_his dimension (96*5)
        obs_latent_dim=20,          # obs latent dimension
        obs_recon_dim=96,           # next_obs dimension
        esti_dim=3,
        obs_encoder_hidden_dims=[256, 256],
        obs_decoder_hidden_dims=[256, 256],
        # Scan Encoder/Decoder 参数 (处理 scan_dot)
        scan_height=17,
        scan_width=11,
        scan_latent_dim=20,
        scan_encoder_type="cnn",         # "cnn" 或 "mlp"
        scan_mlp_hidden_dims=[256, 256], # MLP 模式的隐藏层配置
        scan_decoder_use_full_input=False, # scan decoder 是否使用完整输入（esti + all_latent + action）
        cnn_channels=[16, 32],           # CNN 每层输出通道数，长度=层数
        cnn_kernel_sizes=[5, 5],         # CNN 每层卷积核大小
        cnn_strides=[1, 1],              # CNN 每层步长
        cnn_activation="elu",            # CNN 激活函数
        cnn_fc_hidden_dim=256,           # CNN FC 中间层维度
        # 其他 VAE 参数
        action_clip=10.0,
        std_max=-1.0,
        sample_times=20,
        beta=0.1,
        use_action_in_decoder=False,
        init_noise_std=1.0,
        free_bits=0,
        img_coef=0,
        noise_std_type: str = "scalar",
        probabilistic_actor: bool = False,
        prob_beta: float = 1.0,
        # GMM 参数 (仅 gmm_k > 1 且 probabilistic_actor = True 时生效)
        gmm_k: int = 1,               # GMM 子高斯数量
        gmm_lambda: float = 0.8,      # 方差拆分比例：位置散布占比
        beta_annealing: bool = False,
        beta_cycle: int = 4,
        beta_ratio: float = 0.5,
        beta_start: float = 0.0,
        beta_stop: float = 0.1,
        max_iterations: int = 10000,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCriticVAEMlpCnn.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        # 保存参数
        self.obs_groups = obs_groups
        self.esti_dim = esti_dim
        self.obs_latent_dim = obs_latent_dim
        self.scan_latent_dim = scan_latent_dim
        self.latent_dim = obs_latent_dim + scan_latent_dim  # 合并后的 latent 维度
        self.scan_height = scan_height
        self.scan_width = scan_width
        self.action_clip = action_clip
        self.std_max = std_max
        self.sample_times = sample_times
        self.beta = beta
        self.use_action_in_decoder = use_action_in_decoder
        self.scan_decoder_use_full_input = scan_decoder_use_full_input
        self.free_bits = free_bits
        self.img_coef = img_coef
        self.num_actions = num_actions

        # 获取观测维度
        num_actor_obs = 0
        for obs_group in obs_groups["policy"]:
            assert len(obs[obs_group].shape) == 2, "The ActorCritic module only supports 1D observations."
            num_actor_obs += obs[obs_group].shape[-1]
        num_critic_obs = 0
        for obs_group in obs_groups["critic"]:
            assert len(obs[obs_group].shape) == 2, "The ActorCritic module only supports 1D observations."
            num_critic_obs += obs[obs_group].shape[-1]

        # === 构建 Encoder ===
        # MLP Encoder (obs_his -> esti + obs_latent)
        self.obs_encoder = ObsMLPEncoder(
            input_dim=obs_encoder_input_dim,
            latent_dim=obs_latent_dim,
            esti_dim=esti_dim,
            hidden_dims=obs_encoder_hidden_dims,
            activation=activation,
        )
        
        # Scan Encoder (scan_dot -> scan_latent)
        # 根据 scan_encoder_type 创建 CNN 或 MLP 编码器
        if scan_encoder_type == "cnn" or scan_encoder_type == "CNN":
            self.scan_encoder = ScanCNNEncoder(
                scan_height=scan_height,
                scan_width=scan_width,
                latent_dim=scan_latent_dim,
                cnn_channels=cnn_channels,
                cnn_kernel_sizes=cnn_kernel_sizes,
                cnn_strides=cnn_strides,
                cnn_activation=cnn_activation,
                fc_hidden_dim=cnn_fc_hidden_dim,
            )
        else:  # mlp
            self.scan_encoder = ScanMLPEncoder(
                scan_height=scan_height,
                scan_width=scan_width,
                latent_dim=scan_latent_dim,
                hidden_dims=scan_mlp_hidden_dims,
                activation=activation,
            )

        # === 构建 Decoder ===
        # obs_decoder 使用完整输入：esti + all_latent + action
        obs_decoder_input_dim = esti_dim + self.latent_dim + (num_actions if use_action_in_decoder else 0)
        
        # scan_decoder 默认只使用 scan_latent，可切换为完整输入
        if scan_decoder_use_full_input:
            scan_decoder_input_dim = obs_decoder_input_dim  # 与 obs_decoder 一致
        else:
            scan_decoder_input_dim = scan_latent_dim  # 只用 scan_latent
        
        # MLP Decoder (latent -> obs_recon)
        self.obs_decoder = ObsMLPDecoder(
            input_dim=obs_decoder_input_dim,
            output_dim=obs_recon_dim,
            hidden_dims=obs_decoder_hidden_dims,
            activation=activation,
        )
        
        # Scan Decoder (scan_latent -> scan_dot_recon)
        # 根据 scan_encoder_type 创建 CNN 或 MLP 解码器
        if scan_encoder_type == "cnn":
            self.scan_decoder = ScanCNNDecoder(
                input_dim=scan_decoder_input_dim,
                scan_height=scan_height,
                scan_width=scan_width,
                cnn_channels=cnn_channels,
                cnn_kernel_sizes=cnn_kernel_sizes,
                cnn_strides=cnn_strides,
                cnn_activation=cnn_activation,
                fc_hidden_dim=cnn_fc_hidden_dim,
            )
        else:  # mlp
            self.scan_decoder = ScanMLPDecoder(
                input_dim=scan_decoder_input_dim,
                scan_height=scan_height,
                scan_width=scan_width,
                hidden_dims=scan_mlp_hidden_dims[::-1],
                activation=activation,
            )

        # === 构建 Actor ===
        self.probabilistic_actor = probabilistic_actor
        self.prob_beta = prob_beta
        self.gmm_k = gmm_k
        self.gmm_lambda = gmm_lambda
        actor_input_dim = num_actor_obs + esti_dim + self.latent_dim
        if self.probabilistic_actor:
            self.actor = ProbabilisticActor(actor_input_dim, num_actions, actor_hidden_dims, activation)
        else:
            self.actor = MLP(actor_input_dim, num_actions, actor_hidden_dims, activation)
        
        # Actor 观测归一化
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.actor_obs_normalizer = EmpiricalNormalization(num_actor_obs)
        else:
            self.actor_obs_normalizer = torch.nn.Identity()

        # === 构建 Critic ===
        self.critic = MLP(num_critic_obs, 1, critic_hidden_dims, activation)
        
        # Critic 观测归一化
        self.critic_obs_normalization = critic_obs_normalization
        if critic_obs_normalization:
            self.critic_obs_normalizer = EmpiricalNormalization(num_critic_obs)
        else:
            self.critic_obs_normalizer = torch.nn.Identity()

        # === Action Noise ===
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # === Cyclical Annealing ===
        self.beta_annealing = beta_annealing
        self.beta_cycle = beta_cycle
        self.beta_ratio = beta_ratio
        self.beta_start = beta_start
        self.beta_stop = beta_stop
        self.max_iterations = max_iterations
        self.iter_count = 0

        # === Action Distribution ===
        self.distribution = None
        Normal.set_default_validate_args(False)
        
        # === 兼容 ppo.py 的 encoder/decoder 属性 ===
        # ppo.py 需要 policy.encoder 和 policy.decoder 来创建 VAE 优化器
        self.encoder = nn.ModuleList([self.obs_encoder, self.scan_encoder])
        self.decoder = nn.ModuleList([self.obs_decoder, self.scan_decoder])
        
        # === 初始化 latent 变量 ===
        # 这些变量将在 forward 或 compute_estimation_loss 中被设置
        self.esti = None
        self.obs_latent_mu = None
        self.obs_latent_logvar = None
        self.scan_latent_mu = None
        self.scan_latent_logvar = None
        self.latent_mu = None
        self.latent_var = None
        self.latent = None
        self.a_mean = None
        self.a_std = None

    def reset(self, dones=None):
        pass

    def _encode(self, obs):
        """
        编码 obs_his 和 scan_dot 到 latent 空间
        Returns:
            esti: [batch, esti_dim]
            obs_latent_mu, obs_latent_logvar: [batch, obs_latent_dim]
            scan_latent_mu, scan_latent_logvar: [batch, scan_latent_dim]
        """
        obs_his = obs["obs_his"]
        scan_dot = obs["scan_dot"]
        
        # MLP Encoder
        esti, obs_latent_mu, obs_latent_logvar = self.obs_encoder(obs_his)
        obs_latent_logvar = obs_latent_logvar.clamp(-5.0, 5.0)
        
        # CNN Encoder
        scan_latent_mu, scan_latent_logvar = self.scan_encoder(scan_dot)
        scan_latent_logvar = scan_latent_logvar.clamp(-5.0, 5.0)
        
        return esti, obs_latent_mu, obs_latent_logvar, scan_latent_mu, scan_latent_logvar

    def _merge_latent(self, obs_latent, scan_latent):
        """合并两个 latent"""
        return torch.cat([obs_latent, scan_latent], dim=-1)

    def forward(self, obs, action):
        """
        给定 obs 和 action，蒙特卡洛计算概率
        """
        sample_times = self.sample_times
        
        # 编码
        esti, obs_mu, obs_logvar, scan_mu, scan_logvar = self._encode(obs)
        
        # 保存用于后续计算
        self.esti = esti
        self.obs_latent_mu = obs_mu
        self.obs_latent_logvar = obs_logvar
        self.scan_latent_mu = scan_mu
        self.scan_latent_logvar = scan_logvar
        
        # 合并 latent mu 和 logvar
        self.latent_mu = self._merge_latent(obs_mu, scan_mu)
        self.latent_var = self._merge_latent(obs_logvar, scan_logvar)
        
        if sample_times > 1:
            # 采样 sample_times 次计算蒙特卡洛概率（无论是否 probabilistic_actor）
            latent_mu = expand_shape(self.latent_mu, sample_times)
            latent_var = expand_shape(self.latent_var, sample_times)
            esti = expand_shape(self.esti, sample_times)
            actor_obs = expand_shape(self.get_actor_obs(obs), sample_times)
            action_expanded = expand_shape(action, sample_times)
            
            # 采样 latent 并前向传播
            self.latent = reparameterize(latent_mu, latent_var)
            input_tensor = torch.cat([actor_obs, esti, self.latent], dim=1).detach()
            if self.probabilistic_actor:
                # ProbabilisticActor 返回 (mean, var)，此处只用 mean，忽略 var
                action_means, _ = self.actor(input_tensor, torch.zeros_like(input_tensor))
            else:
                action_means = self.actor.forward(input_tensor)
            self.action_means = action_means.clip(-self.action_clip, self.action_clip)
            shape = self.action_means.shape[1]
            self.update_distribution(self.action_means)
            
            # 计算混合高斯均值和方差
            self.a_mean = torch.mean(self.distribution.mean.reshape(-1, sample_times, shape), dim=1)
            var = torch.mean((self.distribution.stddev**2 + self.distribution.mean**2).reshape(-1, sample_times, shape), dim=1) - self.a_mean**2
            var = torch.clamp(var, min=1e-6)
            self.a_std = torch.sqrt(var)
            
            # 计算采样的对数概率
            log_prob_sampled_actions = self.distribution.log_prob(action_expanded).reshape(-1, sample_times, shape)
            log_prob_sampled = torch.sum(log_prob_sampled_actions, dim=2)
            prob_offset = -torch.max(log_prob_sampled, dim=1, keepdim=True).values
            prob_sampled = torch.exp(log_prob_sampled + prob_offset)
            prob = torch.mean(prob_sampled, dim=1)
            log_prob = torch.log(prob) - prob_offset.squeeze(1)
            
        elif self.probabilistic_actor:
            # Probabilistic Actor Mode
            # 根据 gmm_k 选择单一矩传播模式或 GMM + 矩传播模式
            obs_actor = self.get_actor_obs(obs)
            
            if self.gmm_k > 1:
                # === GMM + ProbabilisticActor 模式 ===
                # Step 1: 生成 K 个子高斯中心
                K = self.gmm_k
                batch = self.latent_mu.shape[0]
                action_dim = self.num_actions
                
                # 将 logvar 转换为 var
                latent_var = torch.exp(self.latent_var)  # [batch, latent_dim]
                
                # 使用 GMM 拆解
                mu_k, var_sub = generate_gmm_centers(
                    self.latent_mu, latent_var, K, self.gmm_lambda
                )  # mu_k: [batch * K, latent_dim], var_sub: [batch, latent_dim]
                
                # Step 2: 扩展其他输入到 batch * K
                obs_mu_actor = obs_actor.unsqueeze(1).expand(-1, K, -1).reshape(batch * K, -1)
                obs_var_actor = torch.zeros_like(obs_mu_actor)
                
                esti_mu = self.esti.unsqueeze(1).expand(-1, K, -1).reshape(batch * K, -1)
                esti_var = torch.zeros_like(esti_mu)
                
                var_sub_expanded = var_sub.unsqueeze(1).expand(-1, K, -1).reshape(batch * K, -1)
                
                # Step 3: 构造输入并通过 ProbabilisticActor
                input_mu = torch.cat([obs_mu_actor, esti_mu, mu_k], dim=1).detach()
                input_var = torch.cat([obs_var_actor, esti_var, var_sub_expanded], dim=1).detach()
                
                action_mean_k_flat, action_var_k_flat = self.actor(input_mu, input_var)
                action_mean_k_flat = action_mean_k_flat.clip(-self.action_clip, self.action_clip)
                
                # 加上学习的噪声标准差
                if self.std_max > 0.01:
                    std_learn = self.std.clamp(min=1e-6, max=self.std_max)
                else:
                    std_learn = self.std.clamp(min=1e-6)
                
                # 每个子高斯的总方差 = 传播方差 + 学习噪声方差
                total_var_k_flat = action_var_k_flat + std_learn ** 2  # [batch * K, action_dim]
                total_std_k_flat = torch.sqrt(total_var_k_flat.clamp(min=1e-6))
                
                # Step 4: 扩展 action 到 batch * K 并分别计算 log_prob
                action_expanded = action.unsqueeze(1).expand(-1, K, -1).reshape(batch * K, -1)  # [batch * K, action_dim]
                
                # 为每个子高斯创建分布并计算 log_prob
                distributions_k = Normal(action_mean_k_flat, total_std_k_flat)
                log_prob_k_per_dim = distributions_k.log_prob(action_expanded)  # [batch * K, action_dim]
                log_prob_k = log_prob_k_per_dim.sum(dim=1)  # [batch * K]
                log_prob_k = log_prob_k.reshape(batch, K)  # [batch, K]
                
                # Step 5: 按方差倒数加权平均 log_prob
                # 权重: w_k ∝ 1 / total_var_k (方差越小，权重越大)
                total_var_k = total_var_k_flat.reshape(batch, K, action_dim)  # [batch, K, action_dim]
                # 使用各维度方差之和作为权重基准
                var_sum_k = total_var_k.sum(dim=2)  # [batch, K]
                weights_k = 1.0 / var_sum_k.clamp(min=1e-6)  # [batch, K]
                weights_k = weights_k / weights_k.sum(dim=1, keepdim=True)  # 归一化 [batch, K]
                
                # 加权平均 log_prob
                log_prob = (weights_k * log_prob_k).sum(dim=1)  # [batch]
                
                # Step 6: 计算混合后的均值和方差（用于 act/entropy 等）
                action_mean_k = action_mean_k_flat.reshape(batch, K, action_dim)  # [batch, K, action_dim]
                action_var_k = total_var_k  # [batch, K, action_dim]
                
                # 加权均值: sum(w_k * mu_k)
                weights_expanded = weights_k.unsqueeze(2)  # [batch, K, 1]
                self.a_mean = (weights_expanded * action_mean_k).sum(dim=1)  # [batch, action_dim]
                
                # 加权方差: E[Var] + Var[E]
                within_var = (weights_expanded * action_var_k).sum(dim=1)  # [batch, action_dim]
                mean_diff_sq = (action_mean_k - self.a_mean.unsqueeze(1)) ** 2  # [batch, K, action_dim]
                between_var = (weights_expanded * mean_diff_sq).sum(dim=1)  # [batch, action_dim]
                total_var = within_var + between_var
                self.a_std = torch.sqrt(total_var.clamp(min=1e-6))
                
                # 保存混合后的分布（用于 entropy 等）
                self.distribution = Normal(self.a_mean, self.a_std)
                self.action_means = self.a_mean
                
                # 直接返回，跳过后面的 log_prob 计算
                return log_prob
                
            else:
                # === 原有的单一矩传播模式 (gmm_k=1) ===
                obs_mu_actor = obs_actor
                obs_var_actor = torch.zeros_like(obs_mu_actor)
                
                esti_mu = self.esti
                esti_var = torch.zeros_like(esti_mu)
                
                latent_sigma_sq = torch.exp(self.latent_var)
                
                input_mu = torch.cat([obs_mu_actor, esti_mu, self.latent_mu], dim=1).detach()
                input_var = torch.cat([obs_var_actor, esti_var, latent_sigma_sq], dim=1).detach()
                
                action_mean, action_prop_var = self.actor(input_mu, input_var)
                self.action_means = action_mean.clip(-self.action_clip, self.action_clip)
                
                if self.std_max > 0.01:
                    std_learn = self.std.clamp(min=1e-6, max=self.std_max)
                else:
                    std_learn = self.std.clamp(min=1e-6)
                
                total_var = self.prob_beta*action_prop_var + std_learn**2
                total_std = torch.sqrt(total_var)
                
                self.distribution = Normal(self.action_means, total_std)
                self.a_mean = self.action_means
                self.a_std = total_std
            
            log_prob_sampled_actions = self.distribution.log_prob(action)
            log_prob = torch.sum(log_prob_sampled_actions, dim=1)
            
        else:
            self.latent = reparameterize(self.latent_mu, self.latent_var)
            input_tensor = torch.cat([self.get_actor_obs(obs), self.esti, self.latent], dim=1).detach()
            self.a_mean = self.actor.forward(input_tensor).clip(-self.action_clip, self.action_clip)
            self.update_distribution(self.a_mean)
            self.a_std = self.distribution.stddev
            log_prob_sampled_actions = self.distribution.log_prob(action)
            log_prob = torch.sum(log_prob_sampled_actions, dim=1)
            
        return log_prob

    @property
    def action_mean(self):
        return self.a_mean

    @property
    def action_std(self):
        return self.a_std

    @property
    def entropy(self):
        if self.std_max > 0.01:
            std = self.std.clamp(min=1e-6, max=self.std_max)
        else:
            std = self.std.clamp(min=1e-6)
        entropy = (0.5 + 0.5 * math.log(2 * math.pi) + torch.log(std)).sum()
        return entropy

    def update_distribution(self, mean):
        if self.std_max > 0.01:
            std = self.std.clamp(min=1e-6, max=self.std_max)
        else:
            std = self.std.clamp(min=1e-6)
        self.distribution = Normal(mean, mean * 0. + std)

    def act(self, obs, sample_latent: bool = False, **kwargs):
        """
        Args:
            obs: 观测字典
            sample_latent: 是否对 latent 进行采样（用于 plot 时获取多样化的 action）
                          训练时应为 False，plot 时设为 True
        """
        esti, obs_mu, obs_logvar, scan_mu, scan_logvar = self._encode(obs)
        
        obs_logvar = obs_logvar.clamp(-5.0, 5.0)
        scan_logvar = scan_logvar.clamp(-5.0, 5.0)
        latent_mu = self._merge_latent(obs_mu, scan_mu)
        latent_var = self._merge_latent(obs_logvar, scan_logvar)
        
        # 保存 latent 参数供 plot 使用
        self.latent_mu = latent_mu
        self.latent_var = latent_var
        
        if self.probabilistic_actor:
            obs_actor = self.get_actor_obs(obs)
            obs_actor = self.actor_obs_normalizer(obs_actor)
            
            if sample_latent:
                # Plot 模式: 采样 latent，使用普通 MLP 前向
                latent = reparameterize(latent_mu, latent_var).detach()
                input_tensor = torch.cat([obs_actor, esti, latent], dim=1).detach()
                # 使用 actor 的第一个输出（mu），忽略 var
                action_mean, _ = self.actor(input_tensor, torch.zeros_like(input_tensor))
            else:
                # 训练模式: 使用概率传播
                obs_mu_actor = obs_actor
                obs_var_actor = torch.zeros_like(obs_mu_actor)
                esti_mu = esti
                esti_var = torch.zeros_like(esti_mu)
                latent_sigma_sq = torch.exp(latent_var)
                
                input_mu = torch.cat([obs_mu_actor, esti_mu, latent_mu], dim=1).detach()
                input_var = torch.cat([obs_var_actor, esti_var, latent_sigma_sq], dim=1).detach()
                action_mean, action_prop_var = self.actor(input_mu, input_var)
                self.action_prop_var = action_prop_var
            
            if self.std_max > 0.01:
                std_learn = self.std.clamp(min=1e-6, max=self.std_max)
            else:
                std_learn = self.std.clamp(min=1e-6)
            
            if sample_latent:
                self.distribution = Normal(action_mean, action_mean * 0. + std_learn)
            else:
                total_var = action_prop_var + std_learn**2
                total_std = torch.sqrt(total_var)
                self.distribution = Normal(action_mean, total_std)

            return self.distribution.sample().detach().clip(-self.action_clip, self.action_clip), action_mean.detach().clip(-self.action_clip, self.action_clip)
        else:
            latent = reparameterize(latent_mu, latent_var).detach()
            obs_actor = self.get_actor_obs(obs)
            obs_actor = self.actor_obs_normalizer(obs_actor)
            input_tensor = torch.cat([obs_actor, esti, latent], dim=1).detach()
            action_mean = self.actor.forward(input_tensor)
            self.update_distribution(action_mean)
            return self.distribution.sample().detach().clip(-self.action_clip, self.action_clip), action_mean.detach().clip(-self.action_clip, self.action_clip)

    def act_inference(self, obs):
        esti, obs_mu, obs_logvar, scan_mu, scan_logvar = self._encode(obs)
        
        latent_mu = self._merge_latent(obs_mu, scan_mu)
        latent_var = self._merge_latent(obs_logvar, scan_logvar)
        
        if self.probabilistic_actor:
            obs_actor = self.get_actor_obs(obs)
            obs_actor = self.actor_obs_normalizer(obs_actor)
            obs_mu_actor = obs_actor
            obs_var_actor = torch.zeros_like(obs_mu_actor)
            
            esti_mu = esti
            esti_var = torch.zeros_like(esti_mu)
            
            latent_sigma_sq = torch.exp(latent_var)
            
            input_mu = torch.cat([obs_mu_actor, esti_mu, latent_mu], dim=1).detach()
            input_var = torch.cat([obs_var_actor, esti_var, latent_sigma_sq], dim=1).detach()
            
            action_mean, _ = self.actor(input_mu, input_var)
            
            # 重构 scan_dot
            if self.scan_decoder_use_full_input:
                if self.use_action_in_decoder:
                    scan_decoder_input = torch.cat([esti, latent_mu, action_mean], dim=1)
                else:
                    scan_decoder_input = torch.cat([esti, latent_mu], dim=1)
            else:
                scan_decoder_input = scan_mu  # 只用 scan_latent_mu
            scan_recon = self.scan_decoder(scan_decoder_input)
            
            return action_mean, scan_recon
        else:
            obs_actor = self.get_actor_obs(obs)
            obs_actor = self.actor_obs_normalizer(obs_actor)
            input_tensor = torch.cat([obs_actor, esti, latent_mu], dim=1).detach()
            action = self.actor(input_tensor)
            
            # 重构 scan_dot
            if self.scan_decoder_use_full_input:
                if self.use_action_in_decoder:
                    scan_decoder_input = torch.cat([esti, latent_mu, action], dim=1)
                else:
                    scan_decoder_input = torch.cat([esti, latent_mu], dim=1)
            else:
                scan_decoder_input = scan_mu  # 只用 scan_latent_mu
            scan_recon = self.scan_decoder(scan_decoder_input)
            
            return action, scan_recon

    def evaluate(self, obs, **kwargs):
        obs_critic = self.get_critic_obs(obs)
        obs_critic = self.critic_obs_normalizer(obs_critic)
        return self.critic(obs_critic)

    def get_actor_obs(self, obs):
        obs_list = []
        for obs_group in self.obs_groups["policy"]:
            obs_list.append(obs[obs_group])
        return torch.cat(obs_list, dim=-1)

    def get_critic_obs(self, obs):
        obs_list = []
        for obs_group in self.obs_groups["critic"]:
            obs_list.append(obs[obs_group])
        return torch.cat(obs_list, dim=-1)

    def update_normalization(self, obs):
        if self.actor_obs_normalization:
            actor_obs = self.get_actor_obs(obs)
            self.actor_obs_normalizer.update(actor_obs)
        if self.critic_obs_normalization:
            critic_obs = self.get_critic_obs(obs)
            self.critic_obs_normalizer.update(critic_obs)

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True

    def compute_estimation_loss(self, recon_data, vel, obs_dict=None, action=None):
        """
        计算 VAE 重构损失
        recon_data: [batch, obs_recon_dim + scan_dim] (next_obs + scan_dot)
        """
        if obs_dict is not None:
            esti, obs_mu, obs_logvar, scan_mu, scan_logvar = self._encode(obs_dict)
            obs_logvar = obs_logvar.clamp(-5.0, 5.0)
            scan_logvar = scan_logvar.clamp(-5.0, 5.0)
            
            # 更新 self 变量，确保 KL 损失计算使用正确的值
            self.esti = esti
            self.obs_latent_mu = obs_mu
            self.obs_latent_logvar = obs_logvar
            self.scan_latent_mu = scan_mu
            self.scan_latent_logvar = scan_logvar
            
            obs_latent = reparameterize(obs_mu, obs_logvar)
            scan_latent = reparameterize(scan_mu, scan_logvar)
            if self.scan_decoder_use_full_input:
                latent = self._merge_latent(obs_latent, scan_latent)
            else:
                latent = self._merge_latent(obs_latent, scan_latent.detach())
            latent_mu = self._merge_latent(obs_mu, scan_mu)
            latent_var = self._merge_latent(obs_logvar, scan_logvar)
        else:
            esti = self.esti
            obs_latent = reparameterize(self.obs_latent_mu, self.obs_latent_logvar)
            scan_latent = reparameterize(self.scan_latent_mu, self.scan_latent_logvar)
            if self.scan_decoder_use_full_input:
                latent = self._merge_latent(obs_latent, scan_latent)
            else:
                latent = self._merge_latent(obs_latent, scan_latent.detach())
            latent_mu = self.latent_mu
            latent_var = self.latent_var
        
        # 分离目标数据
        scan_dim = self.scan_height * self.scan_width
        target_obs = recon_data[:, :-scan_dim]  # next_obs
        target_scan = recon_data[:, -scan_dim:]  # scan_dot
        
        # Body velocity estimation loss
        est_loss = functional.mse_loss(vel, esti, reduction="none").mean(-1).clamp(0, 1.0)
        
        # obs_decoder 输入：esti + all_latent (+ action)
        if self.use_action_in_decoder:
            obs_decoder_input = torch.cat([esti, latent, action], dim=1)
        else:
            obs_decoder_input = torch.cat([esti, latent], dim=1)
        
        # scan_decoder 输入：根据配置决定
        if self.scan_decoder_use_full_input:
            # 使用完整输入（与 obs_decoder 一致）
            scan_decoder_input = obs_decoder_input
        else:
            # 只使用 scan_latent
            scan_decoder_input = scan_latent
        
        # MLP Decoder: 重构 obs
        recons_obs = self.obs_decoder(obs_decoder_input)
        obs_recons_loss = functional.mse_loss(recons_obs, target_obs, reduction="none").mean(-1).clamp(0, 1.0)
        
        # Scan Decoder: 重构 scan_dot
        recons_scan = self.scan_decoder(scan_decoder_input)
        scan_recons_loss = functional.mse_loss(recons_scan, target_scan, reduction="none").mean(-1).clamp(0, 1.0)
        
        # 合并重构损失
        recons_loss = obs_recons_loss + scan_recons_loss

        # KL divergence
        # 分别计算两个 latent 的 KL (使用已更新的 self 变量)
        obs_kld = -0.5 * torch.mean(1 + self.obs_latent_logvar - self.obs_latent_mu**2 - self.obs_latent_logvar.exp(), dim=1)
        scan_kld = -0.5 * torch.mean(1 + self.scan_latent_logvar - self.scan_latent_mu**2 - self.scan_latent_logvar.exp(), dim=1)
        kld_loss = (obs_kld + scan_kld) / 2
        kld_loss = torch.clamp_min(kld_loss, self.free_bits)

        # 图像梯度损失（针对 scan_dot）
        image_dim = scan_dim
        recons_image = recons_scan
        obs_image = target_scan
        
        batch_size = recons_image.shape[0]
        recons_image_2d = recons_image.view(batch_size, self.scan_height, self.scan_width)
        obs_image_2d = obs_image.view(batch_size, self.scan_height, self.scan_width)
        
        def compute_image_grad_loss(recons_img, target_img):
            recons_grad_x = recons_img[:, :, 1:] - recons_img[:, :, :-1]
            target_grad_x = target_img[:, :, 1:] - target_img[:, :, :-1]
            recons_grad_y = recons_img[:, 1:, :] - recons_img[:, :-1, :]
            target_grad_y = target_img[:, 1:, :] - target_img[:, :-1, :]
            grad_loss_x = functional.mse_loss(recons_grad_x, target_grad_x, reduction="none").mean((-1, -2))
            grad_loss_y = functional.mse_loss(recons_grad_y, target_grad_y, reduction="none").mean((-1, -2))
            return (grad_loss_x + grad_loss_y) / 2
        
        image_grad_loss = compute_image_grad_loss(recons_image_2d, obs_image_2d)
        image_grad_loss = image_grad_loss.clamp(0, 1.0)

        # Update beta if annealing is enabled
        current_beta = self.beta
        if self.beta_annealing:
            current_beta = self._compute_beta()
            self.iter_count += 1

        loss = recons_loss.mean(-1) + est_loss.mean(-1) + current_beta * kld_loss.mean(-1) + self.img_coef * image_grad_loss.mean(-1)
        
        return {
            "loss": loss,
            "recon_loss": recons_loss,
            "obs_recon_loss": obs_recons_loss,    # 独立的 obs 重构损失
            "scan_recon_loss": scan_recons_loss,  # 独立的 scan 重构损失
            "esti_loss": est_loss,
            "kld_loss": kld_loss,
            "edge_loss": image_grad_loss,
            "beta": current_beta,
        }

    def _compute_beta(self):
        if self.beta_cycle == 0:
            return self.beta_stop
            
        cycle_len = self.max_iterations / self.beta_cycle
        current_cycle_progress = (self.iter_count % cycle_len) / cycle_len
        
        if current_cycle_progress < self.beta_ratio:
            beta = self.beta_start + (self.beta_stop - self.beta_start) * (current_cycle_progress / self.beta_ratio)
        else:
            beta = self.beta_stop
            
        return beta


def expand_shape(tensor: torch.Tensor, times):
    shape = tensor.shape[1]
    return tensor.unsqueeze(1).expand(-1, times, -1).reshape(-1, shape)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    :param mu: (Tensor) Mean of the latent Gaussian
    :param logvar: (Tensor) Log variance of the latent Gaussian
    :return: eps * std + mu
    """
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return eps * std + mu
