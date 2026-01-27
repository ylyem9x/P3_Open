# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg
from source.g1_locomotion.g1_locomotion.tasks.manager_based.g1_locomotion.mdp.symmetry import g1_29dof as g1

@configclass
class VAEMlpCnnActorCriticCfg:
    """MLP + CNN 混合 VAE 的配置"""
    class_name="ActorCriticVAEMlpCnn"
    init_noise_std=1.0
    actor_obs_normalization=False
    critic_obs_normalization=False
    actor_hidden_dims=[512, 256, 128]
    critic_hidden_dims=[512, 256, 128]
    activation="elu"
    
    # MLP Encoder 参数 (处理 obs_his)
    obs_encoder_input_dim=96*5     # obs_his 维度
    obs_latent_dim=10              # obs latent 维度
    obs_recon_dim=96               # next_obs 重构维度
    esti_dim=3                     # body velocity 估计维度
    obs_encoder_hidden_dims=[256, 256]
    obs_decoder_hidden_dims=[256, 256]
    
    # Scan Encoder/Decoder 参数 (处理 scan_dot 高度图)
    scan_height=25
    scan_width=17
    scan_latent_dim=100                     # scan latent 维度
    scan_encoder_type="cnn"                # "cnn" 或 "mlp"
    scan_mlp_hidden_dims=[256, 256, 256]        # MLP 模式的隐藏层配置
    scan_decoder_use_full_input=False      # scan decoder 是否使用完整输入（esti + all_latent + action）
    # CNN 参数（仅 scan_encoder_type="cnn" 时生效）
    # 数组长度 = CNN 层数，数组元素依次对应每层参数
    cnn_channels=[4, 8]                   # 每层输出通道数
    cnn_kernel_sizes=[3, 3]                # 每层卷积核大小
    cnn_strides=[2, 2]                     # 每层步长 (1=保持维度, >1=下采样)
    cnn_activation="elu"                   # CNN 激活函数
    cnn_fc_hidden_dim=128                  # CNN FC 中间层维度
    
    # 其他 VAE 参数
    action_clip = 20.0
    std_max = -1.0
    sample_times = 1
    beta = 0.2
    use_action_in_decoder = True
    free_bits = 0.0
    img_coef = 0.0
    probabilistic_actor = True
    prob_beta = 1.0
    # GMM 参数 (仅 gmm_k > 1 且 probabilistic_actor = True 时生效)
    gmm_k = 1                     # GMM 子高斯数量
    gmm_lambda = 0.85             # 方差拆分比例：位置散布占比
    
    # Cyclical Annealing Parameters
    beta_annealing = False
    beta_cycle = 10
    beta_ratio = 0.5
    beta_start = 0.05
    beta_stop = 0.1
    max_iterations = 10000 * 5

@configclass
class G1P3PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    experiment_name = "g1_CNN"
    policy = VAEMlpCnnActorCriticCfg()
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5e-4,   # 1.0e-3
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.02,
        max_grad_norm=1.0,
    )
    load_run = "test"
    load_checkpoint = "model_15000.pt"