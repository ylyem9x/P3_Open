# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import os

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))  # 获取项目根目录
sys.path.insert(0, project_root)

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent with RSL-RL.")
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
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--visualize_scan", action="store_true", default=False, help="Visualize scan dots.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import time
import torch

from rl_p3.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_yaw
import isaaclab.sim as sim_utils

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import source.g1_locomotion.tasks  # noqa: F401

def create_scan_visualizer() -> VisualizationMarkers:
    """Create visualization markers for scan dots."""
    marker_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/scanMarkers",
        markers={
            "scan_point": sim_utils.SphereCfg(
                radius=0.03,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            ),
        },
    )
    return VisualizationMarkers(marker_cfg)


def visualize_scan_dots(obs: dict, env, scan_visualizer: VisualizationMarkers) -> None:
    """
    从观测中提取 scan_dot 数据，转换到世界坐标系并可视化。
    
    Args:
        obs: 包含 "scan_dot" 键的观测字典
        env: 包装后的环境（RslRlVecEnvWrapper）
        scan_visualizer: 可视化标记器
    """
    if "scan_dot" not in obs:
        return
    
    scan_t = obs["scan_dot"]
    
    # get robot world pose
    robot_data = env.unwrapped.scene[SceneEntityCfg("robot").name].data
    robot_pos_w = robot_data.root_pos_w  # [num_envs, 3]
    robot_rot_w = robot_data.root_quat_w  # [num_envs, 4] in xyzw format
    
    # rebuild Z coordinate: z_world = -scan_dot/10 - offset
    z_world = -scan_t / 10 - 0.81
    
    # build XY grid to match sensor mode
    if scan_t.dim() != 2:
        raise RuntimeError(f"Unexpected scan_dot shape: {scan_t.shape}")
    
    num_envs, num_points = scan_t.shape
    
    resolution = 0.05
    size_x, size_y = 1.2, 0.8
    offset = 0.2
    x = torch.arange(
        start=-size_x / 2 + offset, 
        end=size_x / 2 + offset + 1.0e-9, 
        step=resolution, 
        device=scan_t.device, 
        dtype=scan_t.dtype
    )
    y = torch.arange(
        start=-size_y / 2, 
        end=size_y / 2 + 1.0e-9, 
        step=resolution, 
        device=scan_t.device, 
        dtype=scan_t.dtype
    )
    grid_x, grid_y = torch.meshgrid(x, y, indexing="xy")
    
    grid_xy = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=-1)  # [N, 2]
    grid_xy_t = grid_xy.unsqueeze(0).repeat(num_envs, 1, 1)  # [num_envs, N, 2]
    
    # XY in robot frame, Z in world frame
    scan_in_robot_frame = torch.stack([grid_xy_t[..., 0], grid_xy_t[..., 1], z_world], dim=-1)
    
    # flatten for batch processing
    N, B, _ = scan_in_robot_frame.shape
    quat_expanded = robot_rot_w.unsqueeze(1).expand(N, B, 4).reshape(N * B, 4).to(torch.float)
    points_reshaped = scan_in_robot_frame.reshape(N * B, 3)
    
    # apply rotation: convert from robot frame to world frame
    points_rotated = quat_apply_yaw(quat_expanded, points_reshaped)
    points_rotated = points_rotated.reshape(N, B, 3)
    
    # translate to world frame: add robot position
    scan_world = points_rotated + robot_pos_w.unsqueeze(1)
    
    marker_positions = scan_world.reshape(-1, 3).float()
    scan_visualizer.visualize(marker_positions, marker_indices=None)

@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    # export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt
    # create scan visualizer if needed
    scan_visualizer = create_scan_visualizer()
    print("[INFO] Scan visualization enabled.")

    # reset environment
    obs = env.get_observations()
    timestep = 0

    # main simulation loop
    while simulation_app.is_running():
        start_time = time.time()
        timestep += 1
        
        with torch.inference_mode():
            actions, _ = policy(obs)
            
            # visualize scan dots (if enabled)
            if args_cli.visualize_scan:
                visualize_scan_dots(obs, env, scan_visualizer)
            
            obs, _, _, _ = env.step(actions)
        
        if args_cli.video and timestep >= args_cli.video_length:
            break
        
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
