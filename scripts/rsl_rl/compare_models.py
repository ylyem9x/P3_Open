# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
比较两个模型在相同 obs 下的分布差异
用法: 先运行仿真获取 obs，然后分别加载两个模型绘图，最后拼接在一起
"""

from plot import *
import argparse
import sys
import os

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Compare two model checkpoints with same obs.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--checkpoint1", type=str, required=True, help="Path to first checkpoint")
parser.add_argument("--checkpoint2", type=str, required=True, help="Path to second checkpoint")
parser.add_argument("--output_path", type=str, default="logs/compare", help="Output path for the combined figure")
parser.add_argument("--action_id", type=int, nargs=2, default=[4, 5], help="Action dimensions to plot")
parser.add_argument("--times", type=int, default=3000, help="Number of samples for each model")
parser.add_argument("--env_id", type=int, default=1, help="Environment ID to extract obs from")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")

# append RSL-RL cli arguments
parser.add_argument("--policy_type", type=str, default="vae_mlp_cnn", 
                    choices=["vae_mlp_cnn", "spr", "ae", "simple"],
                    help="Policy type: vae_mlp_cnn, spr, ae, or simple")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from torch.distributions import Normal

from rl_p3.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import source.g1_locomotion.g1_locomotion.tasks  # noqa: F401


def _extract_single_obs(obs_dict: dict, idx: int = 0) -> dict:
    """从 obs_dict 提取单个样本"""
    return {k: v[[idx]].clone().detach() for k, v in obs_dict.items()}


def _expand_obs(one_obs: dict, times: int) -> dict:
    """将单个 obs 扩展为 batch"""
    return {k: v.expand(times, -1).clone() for k, v in one_obs.items()}


def _sample_actions_batch(actor_critic, one_obs: dict, times: int = 3000):
    """通过扩展 batch 维度并行采样"""
    batch_obs = _expand_obs(one_obs, times)
    _, action_means = actor_critic.act(batch_obs, sample_latent=True)
    
    if hasattr(actor_critic, 'std'):
        std = actor_critic.std.clamp(min=1e-6)
    else:
        std = torch.ones(action_means.shape[-1], device=action_means.device) * 0.1
    
    return action_means, std


def get_scatter_data(actor_critic, one_obs: dict, action_id: list, times: int = 3000):
    """
    获取两种分布的散点数据
    
    Returns:
        means_sampled: 采样 latent 得到的 action mean
        means_prop: 概率传播分布采样的结果 (如果有)
    """
    # 蓝色散点：采样 latent 得到的多样化 action mean
    action_means_sampled, _ = _sample_actions_batch(actor_critic, one_obs, times)
    means_sampled = action_means_sampled[:, action_id].detach().cpu().numpy()
    
    # 红色散点：概率传播的 action_mean + action_prop_var 分布采样
    _, action_mean_prop = actor_critic.act(one_obs, sample_latent=False)
    
    if hasattr(actor_critic, 'action_prop_var') and actor_critic.action_prop_var is not None:
        action_prop_var = actor_critic.action_prop_var
        action_prop_std = torch.sqrt(action_prop_var)
        
        dist = Normal(action_mean_prop, action_prop_std)
        samples_prop = dist.sample((times,)).squeeze(1)
        means_prop = samples_prop[:, action_id].detach().cpu().numpy()
    else:
        means_prop = None
        print("[Warning] action_prop_var not found, skipping propagated distribution plot")
    
    return means_sampled, means_prop


def load_model_and_get_policy(env, agent_cfg, checkpoint_path):
    """加载模型并获取 policy"""
    print(f"[INFO]: Loading model checkpoint from: {checkpoint_path}")
    
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    
    runner.load(checkpoint_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic
    
    return policy, policy_nn, runner


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Compare two models with the same observation."""
    
    # 根据 policy_type 覆盖 agent_cfg.policy
    from source.g1_locomotion.g1_locomotion.tasks.manager_based.g1_locomotion.agents.ame_rsl_rl_ppo_cfg import (
        VAEMlpCnnActorCriticCfg, SPRActorCriticCfg, AEActorCriticCfg, SimpleActorCriticCfg
    )
    policy_type_map = {
        "vae_mlp_cnn": VAEMlpCnnActorCriticCfg(),
        "spr": SPRActorCriticCfg(),
        "ae": AEActorCriticCfg(),
        "simple": SimpleActorCriticCfg(),
    }
    agent_cfg.policy = policy_type_map[args_cli.policy_type]
    print(f"[INFO] Using policy type: {args_cli.policy_type} -> {agent_cfg.policy.class_name}")
    
    # override configurations
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # 获取初始 obs
    obs = env.get_observations()
    one_obs = _extract_single_obs(obs, args_cli.env_id)
    print(f"[INFO] Extracted obs from env_id={args_cli.env_id}")

    # 获取 checkpoint 路径
    checkpoint1_path = retrieve_file_path(args_cli.checkpoint1)
    checkpoint2_path = retrieve_file_path(args_cli.checkpoint2)
    
    # 从路径提取模型名称作为标签
    label1 = os.path.basename(args_cli.checkpoint1).replace('.pt', '')
    label2 = os.path.basename(args_cli.checkpoint2).replace('.pt', '')

    # 加载第一个模型并获取数据
    policy1, policy_nn1, runner1 = load_model_and_get_policy(env, agent_cfg, checkpoint1_path)
    with torch.inference_mode():
        means_sampled1, means_prop1 = get_scatter_data(
            policy_nn1, one_obs, args_cli.action_id, args_cli.times
        )

    # 加载第二个模型并获取数据  
    policy2, policy_nn2, runner2 = load_model_and_get_policy(env, agent_cfg, checkpoint2_path)
    with torch.inference_mode():
        means_sampled2, means_prop2 = get_scatter_data(
            policy_nn2, one_obs, args_cli.action_id, args_cli.times
        )

    # 绘制对比图
    plt.rcParams.update({'font.size': 18})
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))  # 缩窄一点: 宽度从 20 改为 10
    
    # 第一个子图: Model 1
    ax1 = axes[0]
    ax1.scatter(means_sampled1[:, 0], means_sampled1[:, 1], alpha=0.5, s=10, c='blue', label='Sampled Latent')
    if means_prop1 is not None:
        ax1.scatter(means_prop1[:, 0], means_prop1[:, 1], alpha=0.5, s=10, c='red', label='Propagated Var')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_xlabel(f'Action dim {args_cli.action_id[0]}')
    ax1.set_ylabel(f'Action dim {args_cli.action_id[1]}')
    ax1.set_title(label1)
    ax1.legend(fontsize=12)
    
    # 第二个子图: Model 2
    ax2 = axes[1]
    ax2.scatter(means_sampled2[:, 0], means_sampled2[:, 1], alpha=0.5, s=10, c='blue', label='Sampled Latent')
    if means_prop2 is not None:
        ax2.scatter(means_prop2[:, 0], means_prop2[:, 1], alpha=0.5, s=10, c='red', label='Propagated Var')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.set_xlabel(f'Action dim {args_cli.action_id[0]}')
    ax2.set_ylabel(f'Action dim {args_cli.action_id[1]}')
    ax2.set_title(label2)
    ax2.legend(fontsize=12)
    
    plt.tight_layout()
    
    # 保存图像
    output_dir = args_cli.output_path
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_file = os.path.join(output_dir, f'{label1}_vs_{label2}_compare.pdf')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"[INFO] Figure saved to: {output_file}")
    
    # 同时保存 PNG 格式
    output_file_png = os.path.join(output_dir, f'{label1}_vs_{label2}_compare.png')
    plt.savefig(output_file_png, dpi=300, bbox_inches='tight')
    print(f"[INFO] Figure saved to: {output_file_png}")
    
    plt.close()
    
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
