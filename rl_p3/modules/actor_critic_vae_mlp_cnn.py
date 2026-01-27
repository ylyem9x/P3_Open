from __future__ import annotations

import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch.distributions import Normal
from typing import Optional

from rl_p3.networks import MLP, EmpiricalNormalization
from rl_p3.modules.probabilistic_actor import ProbabilisticActor
from rl_p3.modules.vae_encoders_decoders import (
    ScanCNNEncoder,
    ScanCNNDecoder,
    ScanMLPEncoder,
    ScanMLPDecoder,
    ObsMLPEncoder,
    ObsMLPDecoder,
)


class ActorCriticVAEMlpCnn(nn.Module):
    """
    Actor-Critic network with MLP + CNN hybrid VAE
    - MLP Encoder/Decoder processes obs_his
    - CNN Encoder/Decoder processes scan_dot (17x11 height map)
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
        # MLP Encoder Parameters (Process obs_his)
        obs_encoder_input_dim=480,  # obs_his dimension (96*5)
        obs_latent_dim=20,          # obs latent dimension
        obs_recon_dim=96,           # next_obs dimension
        esti_dim=3,
        obs_encoder_hidden_dims=[256, 256],
        obs_decoder_hidden_dims=[256, 256],
        # Scan Encoder/Decoder Parameters (Process scan_dot)
        scan_height=17,
        scan_width=11,
        scan_latent_dim=20,
        scan_encoder_type="cnn",         # "cnn" or "mlp"
        scan_mlp_hidden_dims=[256, 256], # Hidden layer config for MLP mode
        scan_decoder_use_full_input=False, # Whether scan decoder uses full input (esti + all_latent + action)
        cnn_channels=[16, 32],           # Output channels per CNN layer
        cnn_kernel_sizes=[5, 5],         # Kernel size per CNN layer
        cnn_strides=[1, 1],              # Stride per CNN layer
        cnn_activation="elu",            # CNN activation function
        cnn_fc_hidden_dim=256,           # CNN FC intermediate layer dimension
        # Other VAE Parameters
        action_clip=10.0,
        std_max=-1.0,
        sample_times=20,
        beta=0.1,
        use_action_in_decoder=False,
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        probabilistic_actor: bool = False,
        prob_beta: float = 1.0,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCriticVAEMlpCnn.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        # Save parameters
        self.obs_groups = obs_groups
        self.esti_dim = esti_dim
        self.obs_latent_dim = obs_latent_dim
        self.scan_latent_dim = scan_latent_dim
        self.latent_dim = obs_latent_dim + scan_latent_dim  # Merged latent dimension
        self.scan_height = scan_height
        self.scan_width = scan_width
        self.action_clip = action_clip
        self.std_max = std_max
        self.sample_times = sample_times
        self.beta = beta
        self.use_action_in_decoder = use_action_in_decoder
        self.scan_decoder_use_full_input = scan_decoder_use_full_input
        self.num_actions = num_actions

        # Get observation dimensions
        num_actor_obs = 0
        for obs_group in obs_groups["policy"]:
            assert len(obs[obs_group].shape) == 2, "The ActorCritic module only supports 1D observations."
            num_actor_obs += obs[obs_group].shape[-1]
        num_critic_obs = 0
        for obs_group in obs_groups["critic"]:
            assert len(obs[obs_group].shape) == 2, "The ActorCritic module only supports 1D observations."
            num_critic_obs += obs[obs_group].shape[-1]

        # === Build Encoder ===
        # MLP Encoder (obs_his -> esti + obs_latent)
        self.obs_encoder = ObsMLPEncoder(
            input_dim=obs_encoder_input_dim,
            latent_dim=obs_latent_dim,
            esti_dim=esti_dim,
            hidden_dims=obs_encoder_hidden_dims,
            activation=activation,
        )
        
        # Scan Encoder (scan_dot -> scan_latent)
        # Create CNN or MLP encoder based on scan_encoder_type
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

        # === Build Decoder ===
        # obs_decoder uses full input: esti + all_latent + action
        obs_decoder_input_dim = esti_dim + self.latent_dim + (num_actions if use_action_in_decoder else 0)
        
        # scan_decoder defaults to using only scan_latent, can switch to full input
        if scan_decoder_use_full_input:
            scan_decoder_input_dim = obs_decoder_input_dim  # Consistent with obs_decoder
        else:
            scan_decoder_input_dim = scan_latent_dim  # Only use scan_latent
        
        # MLP Decoder (latent -> obs_recon)
        self.obs_decoder = ObsMLPDecoder(
            input_dim=obs_decoder_input_dim,
            output_dim=obs_recon_dim,
            hidden_dims=obs_decoder_hidden_dims,
            activation=activation,
        )
        
        # Scan Decoder (scan_latent -> scan_dot_recon)
        # Create CNN or MLP decoder based on scan_encoder_type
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

        # === Build Actor ===
        self.probabilistic_actor = probabilistic_actor
        self.prob_beta = prob_beta
        actor_input_dim = num_actor_obs + esti_dim + self.latent_dim
        if self.probabilistic_actor:
            self.actor = ProbabilisticActor(actor_input_dim, num_actions, actor_hidden_dims, activation)
        else:
            self.actor = MLP(actor_input_dim, num_actions, actor_hidden_dims, activation)
        
        # Actor Observation Normalization
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.actor_obs_normalizer = EmpiricalNormalization(num_actor_obs)
        else:
            self.actor_obs_normalizer = torch.nn.Identity()

        # === Build Critic ===
        self.critic = MLP(num_critic_obs, 1, critic_hidden_dims, activation)
        
        # Critic Observation Normalization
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


        # === Action Distribution ===
        self.distribution = None
        Normal.set_default_validate_args(False)
        
        # === Compatibility with ppo.py encoder/decoder attributes ===
        # ppo.py needs policy.encoder and policy.decoder to create VAE optimizer
        self.encoder = nn.ModuleList([self.obs_encoder, self.scan_encoder])
        self.decoder = nn.ModuleList([self.obs_decoder, self.scan_decoder])
        
        # === Initialize Latent Variables ===
        # These variables will be set in forward or compute_estimation_loss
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
        Encode obs_his and scan_dot to latent space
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
        """Merge two latents"""
        return torch.cat([obs_latent, scan_latent], dim=-1)

    def forward(self, obs, action):
        """
        Compute probability using Monte Carlo given obs and action
        """
        sample_times = self.sample_times
        
        # Encode
        esti, obs_mu, obs_logvar, scan_mu, scan_logvar = self._encode(obs)
        
        # Save for later calculation
        self.esti = esti
        self.obs_latent_mu = obs_mu
        self.obs_latent_logvar = obs_logvar
        self.scan_latent_mu = scan_mu
        self.scan_latent_logvar = scan_logvar
        
        # Merge latent mu and logvar
        self.latent_mu = self._merge_latent(obs_mu, scan_mu)
        self.latent_var = self._merge_latent(obs_logvar, scan_logvar)
        
        if sample_times > 1:
            # Sample sample_times times to calculate Monte Carlo probability (regardless of probabilistic_actor)
            latent_mu = expand_shape(self.latent_mu, sample_times)
            latent_var = expand_shape(self.latent_var, sample_times)
            esti = expand_shape(self.esti, sample_times)
            actor_obs = expand_shape(self.get_actor_obs(obs), sample_times)
            action_expanded = expand_shape(action, sample_times)
            
            # Sample latent and forward pass
            self.latent = reparameterize(latent_mu, latent_var)
            input_tensor = torch.cat([actor_obs, esti, self.latent], dim=1).detach()
            if self.probabilistic_actor:
                # Use Monte Carlo sampling when sample_times > 1, do not propagate variance
                action_means, _ = self.actor(input_tensor, None, propagate_var=False)
            else:
                action_means = self.actor.forward(input_tensor)
            self.action_means = action_means.clip(-self.action_clip, self.action_clip)
            shape = self.action_means.shape[1]
            self.update_distribution(self.action_means)
            
            # Calculate Gaussian mixture mean and variance
            self.a_mean = torch.mean(self.distribution.mean.reshape(-1, sample_times, shape), dim=1)
            var = torch.mean((self.distribution.stddev**2 + self.distribution.mean**2).reshape(-1, sample_times, shape), dim=1) - self.a_mean**2
            var = torch.clamp(var, min=1e-6)
            self.a_std = torch.sqrt(var)
            
            # Calculate log probability of sampled actions
            log_prob_sampled_actions = self.distribution.log_prob(action_expanded).reshape(-1, sample_times, shape)
            log_prob_sampled = torch.sum(log_prob_sampled_actions, dim=2)
            prob_offset = -torch.max(log_prob_sampled, dim=1, keepdim=True).values
            prob_sampled = torch.exp(log_prob_sampled + prob_offset)
            prob = torch.mean(prob_sampled, dim=1)
            log_prob = torch.log(prob) - prob_offset.squeeze(1)
            
        elif self.probabilistic_actor:
            obs_actor = self.get_actor_obs(obs)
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
            obs: Observation dict
            sample_latent: Whether to sample latent (for diverse actions when plotting)
                          Should be False during training, True during plotting
        """
        esti, obs_mu, obs_logvar, scan_mu, scan_logvar = self._encode(obs)
        
        obs_logvar = obs_logvar.clamp(-5.0, 5.0)
        scan_logvar = scan_logvar.clamp(-5.0, 5.0)
        latent_mu = self._merge_latent(obs_mu, scan_mu)
        latent_var = self._merge_latent(obs_logvar, scan_logvar)
        
        # Save latent params for plotting
        self.latent_mu = latent_mu
        self.latent_var = latent_var
        
        if self.probabilistic_actor:
            obs_actor = self.get_actor_obs(obs)
            obs_actor = self.actor_obs_normalizer(obs_actor)
            
            if sample_latent:
                # Plot mode: sample latent, use normal MLP forward
                latent = reparameterize(latent_mu, latent_var).detach()
                input_tensor = torch.cat([obs_actor, esti, latent], dim=1).detach()
                # Deterministic forward without spreading variance
                action_mean, _ = self.actor(input_tensor, None, propagate_var=False)
            else:
                # Training mode: use probabilistic propagation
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
            
            input_mu = torch.cat([obs_actor, esti, latent_mu], dim=1).detach()
            
            # Inference mode does not propagate variance
            action_mean, _ = self.actor(input_mu, None, propagate_var=False)
            
            # Reconstruct scan_dot
            if self.scan_decoder_use_full_input:
                if self.use_action_in_decoder:
                    scan_decoder_input = torch.cat([esti, latent_mu, action_mean], dim=1)
                else:
                    scan_decoder_input = torch.cat([esti, latent_mu], dim=1)
            else:
                scan_decoder_input = scan_mu  # Only use scan_latent_mu
            scan_recon = self.scan_decoder(scan_decoder_input)
            
            return action_mean, scan_recon
        else:
            obs_actor = self.get_actor_obs(obs)
            obs_actor = self.actor_obs_normalizer(obs_actor)
            input_tensor = torch.cat([obs_actor, esti, latent_mu], dim=1).detach()
            action = self.actor(input_tensor)
            
            # Reconstruct scan_dot
            if self.scan_decoder_use_full_input:
                if self.use_action_in_decoder:
                    scan_decoder_input = torch.cat([esti, latent_mu, action], dim=1)
                else:
                    scan_decoder_input = torch.cat([esti, latent_mu], dim=1)
            else:
                scan_decoder_input = scan_mu  # Only use scan_latent_mu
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
        Calculate VAE reconstruction loss
        recon_data: [batch, obs_recon_dim + scan_dim] (next_obs + scan_dot)
        """
        if obs_dict is not None:
            esti, obs_mu, obs_logvar, scan_mu, scan_logvar = self._encode(obs_dict)
            obs_logvar = obs_logvar.clamp(-5.0, 5.0)
            scan_logvar = scan_logvar.clamp(-5.0, 5.0)
            
            # Update self variables to ensure KL loss calculation uses correct values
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
        
        # Separate target data
        scan_dim = self.scan_height * self.scan_width
        target_obs = recon_data[:, :-scan_dim]  # next_obs
        target_scan = recon_data[:, -scan_dim:]  # scan_dot
        
        # Body velocity estimation loss
        est_loss = functional.mse_loss(vel, esti, reduction="none").mean(-1).clamp(0, 1.0)
        
        # obs_decoder input: esti + all_latent (+ action)
        if self.use_action_in_decoder:
            obs_decoder_input = torch.cat([esti, latent, action], dim=1)
        else:
            obs_decoder_input = torch.cat([esti, latent], dim=1)
        
        # scan_decoder input: depends on config
        if self.scan_decoder_use_full_input:
            # Use full input (consistent with obs_decoder)
            scan_decoder_input = obs_decoder_input
        else:
            # Only use scan_latent
            scan_decoder_input = scan_latent
        
        # MLP Decoder: Reconstruct obs
        recons_obs = self.obs_decoder(obs_decoder_input)
        obs_recons_loss = functional.mse_loss(recons_obs, target_obs, reduction="none").mean(-1).clamp(0, 1.0)
        
        # Scan Decoder: Reconstruct scan_dot
        recons_scan = self.scan_decoder(scan_decoder_input)
        scan_recons_loss = functional.mse_loss(recons_scan, target_scan, reduction="none").mean(-1).clamp(0, 1.0)
        
        # Combine reconstruction loss
        recons_loss = obs_recons_loss + scan_recons_loss

        # KL divergence
        # Calculate KL for both latents separately (using updated self variables)
        obs_kld = -0.5 * torch.mean(1 + self.obs_latent_logvar - self.obs_latent_mu**2 - self.obs_latent_logvar.exp(), dim=1)
        scan_kld = -0.5 * torch.mean(1 + self.scan_latent_logvar - self.scan_latent_mu**2 - self.scan_latent_logvar.exp(), dim=1)
        kld_loss = (obs_kld + scan_kld) / 2

        loss = recons_loss.mean(-1) + est_loss.mean(-1) + self.beta * kld_loss.mean(-1)
        
        return {
            "loss": loss,
            "recon_loss": recons_loss,
            "obs_recon_loss": obs_recons_loss,    # Independent obs recon loss
            "scan_recon_loss": scan_recons_loss,  # Independent scan recon loss
            "esti_loss": est_loss,
            "kld_loss": kld_loss,
        }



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
