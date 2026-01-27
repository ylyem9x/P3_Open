from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from isaaclab.sensors import ContactSensor

def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def ray_hits_s(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Get the 3D coordinates of scan points in the sensor's local coordinate 
    frame.

    This function converts the ray hit points from world coordinates to
    sensor-local coordinates. The returned coordinates represent the relative
    positions of scan points w.r.t. the sensor frame.

    Args:
        env: The environment containing the sensor.
        sensor_cfg: The SceneEntity configuration for the sensor.

    Returns:
        A flattened tensor containing the 3D coordinates of scan points in 
        sensor frame. The original shape (N, B, 3) is flattened to (N*B*3,) 
        for compatibility with other observation terms.
    """
    
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    relative_pos_w = sensor.data.ray_hits_w - sensor.data.pos_w.unsqueeze(1)
    sensor_quat = sensor.data.quat_w  # (N, 4)
    N, B, _ = relative_pos_w.shape
   
    # Handle different sensor alignments
    alignment = getattr(sensor.cfg, "ray_alignment", "base")
    if alignment == "yaw":
        sensor_quat = yaw_quat(sensor_quat)

    sensor_quat_expanded = (sensor_quat.unsqueeze(1).expand(N, B, 4).reshape(N*B, 4)).to(torch.float)
    relative_pos_w_reshaped = relative_pos_w.reshape(N*B, 3)
    sensor_coords = quat_apply_inverse(sensor_quat_expanded, relative_pos_w_reshaped)
    sensor_coords = sensor_coords.reshape(N, B, 3)

    # print("ray_hits_s:", torch.round(sensor_coords * 100) / 100)
    # print(sensor_coords.reshape(N, B*3))

    if torch.isnan(sensor_coords).any() or torch.isinf(sensor_coords).any():
        print(f"Warning: ray_hits_s contains NaN or Inf: {sensor_coords}")
        sensor_coords = torch.nan_to_num(sensor_coords)
        
    return sensor_coords.reshape(N, B*3)


def elevation_map(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, noise: bool = False) -> torch.Tensor:
    
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    relative_pos_w = sensor.data.ray_hits_w - sensor.data.pos_w.unsqueeze(1)
    sensor_quat = sensor.data.quat_w  # (N, 4)
    N, B, _ = relative_pos_w.shape
   
    # Handle different sensor alignments
    alignment = getattr(sensor.cfg, "ray_alignment", "base")
    if alignment == "yaw":
        sensor_quat = yaw_quat(sensor_quat)

    sensor_quat_expanded = (sensor_quat.unsqueeze(1).expand(N, B, 4).reshape(N*B, 4)).to(torch.float)
    relative_pos_w_reshaped = relative_pos_w.reshape(N*B, 3)
    sensor_coords = quat_apply_inverse(sensor_quat_expanded, relative_pos_w_reshaped)
    sensor_coords = sensor_coords.reshape(N, B, 3)

    if torch.isnan(sensor_coords).any() or torch.isinf(sensor_coords).any():
        print(f"Warning: elevation_map contains NaN or Inf: {sensor_coords}")
        sensor_coords = torch.nan_to_num(sensor_coords)

    if noise:
        # Add Gaussian noise to each height value
        height_noise = torch.randn_like(sensor_coords[..., 2]) * 0.03 # std dev of 3 cm
        sensor_coords[..., 2] += height_noise  
        # Add a global offset noise to simulate sensor initialization error
        offset_noise = (torch.rand(N, 1, device=env.device) * 0.1 - 0.05)   # Uniform noise between -5cm and 5cm
        sensor_coords[..., 2] += offset_noise
        
    # Clip height values
    sensor_coords[..., 2] = torch.clamp(sensor_coords[..., 2], min=-1.2, max=0.0)

    # --- Randomly shift the map selection window ---
    # shift the window up/down and left/right
    sensor_coords = sensor_coords.reshape(N, 23, 35, 3)
    resolution = 0.05
    if noise:
        # Vertical shift (up or down by one grid cell)
        # dx = torch.randint(-1, 2, (1,)).item() # -1, 0, or 1
        # dy = torch.randint(-1, 2, (1,)).item() # -1, 0, or 1
        dx = 0
        dy = 0
        col_start = 1 + dx
        col_end = 34 + dx
        row_start = 1 + dy
        row_end = 22 + dy
        # Adjust coordinates for the shift
        sensor_coords[..., 0] -= dx * resolution
        sensor_coords[..., 1] -= dy * resolution
    else:
        # Default: no vertical shift
        col_start, col_end = 1, 34
        row_start, row_end = 1, 22 
    # Apply the calculated crop
    sensor_coords = sensor_coords[:, row_start:row_end, col_start:col_end, :]
        
    return sensor_coords.reshape(N, 21*33*3)
    # return sensor_coords.reshape(N, B*3)

def obs_feet_air_time(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    return torch.cat([air_time, contact_time], dim=-1)

def obs_action_mean(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    if not hasattr(env.action_manager, "_action_mean"):
        print("[WARNING]:Action_mean not found!")
        return env.action_manager.action
    action_mean = env.action_manager._action_mean * (~env.termination_manager.dones).unsqueeze(-1)
    return action_mean