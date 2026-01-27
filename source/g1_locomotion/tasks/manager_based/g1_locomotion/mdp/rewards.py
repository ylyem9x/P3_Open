from __future__ import annotations

import torch
from typing import TYPE_CHECKING
import math

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.warp import raycast_mesh

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

"""
Joint penalties.
"""


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize the energy used by the robot's joints."""
    asset: Articulation = env.scene[asset_cfg.name]

    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def stand_still(
    env: ManagerBasedRLEnv, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]

    reward = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    return reward * (cmd_norm < 0.1)


"""
Robot.
"""


def orientation_l2(
    env: ManagerBasedRLEnv, desired_gravity: list[float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward the agent for aligning its gravity with the desired gravity vector using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    desired_gravity = torch.tensor(desired_gravity, device=env.device)
    cos_dist = torch.sum(asset.data.projected_gravity_b * desired_gravity, dim=-1)  # cosine distance
    normalized = 0.5 * cos_dist + 0.5  # map from [-1, 1] to [0, 1]
    return torch.square(normalized)


def upward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize z-axis base linear velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(1 - asset.data.projected_gravity_b[:, 2])
    return reward


def joint_position_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, stand_still_scale: float, velocity_threshold: float
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command("base_velocity"), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    reward = torch.linalg.norm((asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return torch.where(torch.logical_or(cmd > 0.0, body_vel > velocity_threshold), reward, stand_still_scale * reward)


"""
Feet rewards.
"""


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    # Penalize feet hitting vertical surfaces
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward


def feet_height_body(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footpos_translated = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_pos_w[:, :].unsqueeze(1)
    footpos_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    cur_footvel_translated = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w[
        :, :
    ].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        footpos_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footpos_translated[:, i, :]
        )
        footvel_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footvel_translated[:, i, :]
        )
    foot_z_target_error = torch.square(footpos_in_body_frame[:, :, 2] - target_height).view(env.num_envs, -1)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(footvel_in_body_frame[:, :, :2], dim=2))
    reward = torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1)
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def foot_clearance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def feet_too_near(
    env: ManagerBasedRLEnv, threshold: float = 0.2, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_scan_flatness(
    env: ManagerBasedRLEnv,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
    contact_sensor_cfg: SceneEntityCfg,
    left_body_id: int = 0,
    right_body_id: int = 1,
    height_threshold: float = 0.01,
) -> torch.Tensor:
    """Penalize landing feet on uneven terrain (based on under-foot RayCaster scan).

    Reads height measurements from left/right foot RayCasters. Calculates absolute error
    of each scan point relative to the median/max. If error > threshold, a penalty of 1/num_points is applied.
    Computed only when foot is in contact. Returns average for both feet.

    Args:
        left_sensor_cfg: Left foot RayCaster config and body id
        right_sensor_cfg: Right foot RayCaster config and body id
        contact_sensor_cfg: Contact sensor config (to check if foot is grounded)
        left_body_id: Body ID of left foot in contact sensor
        right_body_id: Body ID of right foot in contact sensor
        height_threshold: Height error threshold (m). Penalty if error exceeds this.

    Returns:
        Tensor of shape (num_envs,): Unevenness penalty per environment
    """
    from isaaclab.sensors import RayCaster

    # Get contact sensor
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    
    total_reward = torch.zeros(env.num_envs, device=env.device)
    num_feet = 0

    sensor_body_pairs = [
        (left_sensor_cfg, left_body_id),
        (right_sensor_cfg, right_body_id),
    ]

    for sensor_cfg, body_id in sensor_body_pairs:
        sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
        
        # Check if foot is in contact
        is_contact = contact_sensor.data.current_contact_time[:, body_id] > 0  # (num_envs,)
        
        # Get ray hit heights (num_envs, num_rays)
        heights = sensor.data.ray_hits_w[..., 2]
        
        # Filter invalid data (inf means miss)
        valid_mask = ~torch.isinf(heights)
        
        # Calculate max height per env
        # Replace invalid with nan so nanmedian/max ignores them
        heights_for_max = torch.where(valid_mask, heights, torch.nan)
        max_heights = torch.max(heights_for_max[valid_mask], dim=-1).values  # (num_envs,)
        
        # Calculate absolute error for each point relative to max
        height_errors = torch.abs(heights - max_heights.unsqueeze(-1))
        
        # Count ratio of points where error > threshold (only valid points)
        unflat_points = (height_errors > height_threshold) & valid_mask
        num_valid_points = (valid_mask.sum(dim=-1).float() -1).clamp(min=1)  # Avoid div by zero
        unflat_ratio = unflat_points.sum(dim=-1).float() / num_valid_points
        
        # Only reward/penalize when in contact
        total_reward += torch.where(is_contact, unflat_ratio, torch.zeros_like(unflat_ratio))
        num_feet += 1

    # Average over feet
    return total_reward / max(num_feet, 1)


def feet_contact_flatness(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    patch_radius: float = 0.05,
    num_ring_samples: int = 8,
    max_height_variation: float = 0.02,
    reward_when_flat: float = 1.0,
    require_contact: bool = True,
) -> torch.Tensor:
    """Reward feet landing on locally flat terrain.

    For each contact point reported by the ContactSensor this term samples heights around a
    circular ring of radius `patch_radius` using the environment's ground mesh (via raycast_mesh)
    and computes the height variation. If the max variation on the ring is below
    `max_height_variation` the contact is considered flat.

    Args:
        sensor_cfg: SceneEntityCfg pointing to a ContactSensor configured with
            `track_contact_points=True` and a suitable `filter_prim_paths_expr` (e.g. ground).
        patch_radius: Radius around the contact point to sample for flatness (meters).
        num_ring_samples: Number of samples around the ring to query heights.
        max_height_variation: Maximum allowed height difference (m) to be considered flat.
        reward_when_flat: Reward scalar to give when the patch is flat.
        require_contact: If True, only evaluate patches when a contact was reported.

    Returns:
        Tensor of shape (num_envs,) with the flatness reward per environment.
    """
    # get contact sensor
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # check configuration
    if not contact_sensor.cfg.track_contact_points:
        raise RuntimeError("ContactSensor must have track_contact_points=True to use feet_contact_flatness")

    # contact positions: (N_envs, num_bodies, num_filters, 3)
    contact_pos = contact_sensor.data.contact_pos_w
    if contact_pos is None:
        # nothing to do
        return torch.zeros(env.num_envs, device=env.device)

    # select bodies we want to consider
    body_ids = sensor_cfg.body_ids
    # build ring offsets around origin in local XY plane
    angles = torch.linspace(0, 2 * math.pi, num_ring_samples + 1, device=env.device)[:-1]
    ring_offsets = torch.stack([torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)], dim=-1)
    ring_offsets = ring_offsets * patch_radius  # (num_ring_samples, 3)

    # flatten env/body/filter dims to build ray starts
    # We'll cast vertical rays downward from a height above the contact point
    hits_per_env = torch.zeros(env.num_envs, device=env.device)

    # iterate over bodies configured in sensor_cfg
    for i, bid in enumerate(body_ids):
        # contact positions for this body: (N_envs, num_filters, 3)
        pos = contact_pos[:, i, :, :]
        # if no filters (empty filter list) contact_pos might be empty; skip
        if pos.numel() == 0:
            continue

        # For each filter index choose the first non-nan contact (avg provided by sensor might be nan when no contact)
        # pos shape: (N_envs, num_filters, 3) -> pick mean along filter dim ignoring nan
        pos_mean = torch.nanmean(pos, dim=1)  # (N_envs, 3)

        # if require_contact: only evaluate where current_contact_time>0
        if require_contact:
            is_contact = contact_sensor.data.current_contact_time[:, bid] > 0
        else:
            is_contact = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

        # prepare ray starts and directions for the ring samples
        # we cast rays from above: start_height = pos_mean.z + 0.2
        start_height = pos_mean[:, 2] + 0.2
        # ray starts shape (num_envs * num_ring_samples, 3)
        # repeat pos_mean for ring samples and add ring offsets in world XY using identity (we assume offsets small)
        starts = pos_mean.unsqueeze(1).repeat(1, num_ring_samples, 1) + ring_offsets.unsqueeze(0)
        starts[..., 2] = start_height.unsqueeze(1)
        starts_flat = starts.view(-1, 3)

        # ray directions: straight down
        dirs = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(starts_flat.shape[0], 1)

        # perform raycast against terrain mesh used by height_scanner in the scene if available
        # fallback: use first mesh prim path of any RayCaster sensor in the scene
        mesh = None
        # try to find a RayCaster named 'height_scanner' as in env config
        if "height_scanner" in env.scene.sensors:
            from isaaclab.sensors.ray_caster.ray_caster import RayCaster

            rc: RayCaster = env.scene.sensors["height_scanner"]
            mesh = rc.meshes.get(rc.cfg.mesh_prim_paths[0], None)
        else:
            # fallback: try to find any RayCaster sensor
            for name, s in env.scene.sensors.items():
                if s.__class__.__name__.lower().startswith("raycaster"):
                    rc = s
                    mesh = getattr(rc, "meshes", {}).get(rc.cfg.mesh_prim_paths[0], None)
                    if mesh is not None:
                        break

        if mesh is None:
            # cannot perform sampling without mesh
            continue

        # run raycast_mesh (warp) - note: raycast_mesh expects tensors on mesh device, helper will handle conversion
        ray_hits, _, _, _ = raycast_mesh(starts_flat.unsqueeze(0), dirs.unsqueeze(0), mesh, max_dist=1.0)
        # ray_hits shape -> (1, N_rays, 3) because we passed batched inputs in many sensors style; reshape to (-1,3)
        ray_hits = ray_hits.view(-1, 3).to(env.device)

        # compute height differences
        # reshape to (num_envs, num_ring_samples, 3)
        ray_hits_per_env = ray_hits.view(env.num_envs, num_ring_samples, 3)
        # mask inf hits (missed rays)
        valid_mask = ~torch.isinf(ray_hits_per_env[..., 2])
        # compute max-min height among valid samples
        heights = ray_hits_per_env[..., 2]
        # when no valid samples, consider non-flat (height diff large)
        max_h = torch.where(valid_mask, heights, torch.full_like(heights, -1e6)).amax(dim=1)
        min_h = torch.where(valid_mask, heights, torch.full_like(heights, 1e6)).amin(dim=1)
        height_diff = max_h - min_h

        flat = (height_diff <= max_height_variation) & is_contact
        hits_per_env += flat.float() * reward_when_flat

    # normalize reward by number of bodies considered to keep magnitude stable
    num_bodies = max(1, len(body_ids))
    return hits_per_env / num_bodies


def feet_contact_without_cmd(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"
) -> torch.Tensor:
    """
    Reward for feet contact when the command is zero.
    """
    # asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    command_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    reward = torch.sum(is_contact, dim=-1).float()
    return reward * (command_norm < 0.1)


def air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize variance in the amount of time each foot spends in the air/on the ground relative to each other"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    # compute the reward
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1
    )


"""
Feet Gait rewards.
"""


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name=None,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold
        reward += ~(is_stance ^ is_contact[:, i])

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > 0.1
    return reward


"""
Other rewards.
"""


def joint_mirror(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        # Cache joint positions for all pairs
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair] for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    # Iterate over all joint pairs
    for joint_pair in env.joint_mirror_joints_cache:
        # Calculate the difference for each pair and add to the total reward
        reward += torch.sum(
            torch.square(asset.data.joint_pos[:, joint_pair[0][0]] - asset.data.joint_pos[:, joint_pair[1][0]]),
            dim=-1,
        )
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    return reward


def joint_coordination_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, coord_joints: list[list[str]], coord_signs: list[list[float]] = None) -> torch.Tensor:
    """Reward for coordinated movement between different joints (based on relative position and signs)
    
    Args:
        coord_joints: List of joint pairs to coordinate, e.g. [["left_hip_pitch_joint", "right_shoulder_pitch_joint"]]
        coord_signs: Signs for each joint pair, e.g. [[1.0, -1.0]] means first joint positive should match second joint negative
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    
    if not hasattr(env, "joint_coord_joints_cache") or env.joint_coord_joints_cache is None:
        # Cache joint positions for all pairs
        env.joint_coord_joints_cache = [
            [asset.find_joints(joint_name)[0] for joint_name in joint_pair] for joint_pair in coord_joints
        ]
    
    # Default signs (positive correlation)
    if coord_signs is None:
        coord_signs = [[1.0, 1.0]] * len(coord_joints)
    
    reward = torch.zeros(env.num_envs, device=env.device)
    
    # Iterate over all joint pairs
    for i, joint_indices in enumerate(env.joint_coord_joints_cache):
        # Get joint indices for the pair
        joint1_idx = joint_indices[0][0]  # First joint's first index
        joint2_idx = joint_indices[1][0]  # Second joint's first index
        
        # Get relative joint positions (relative to default)
        joint1_rel = asset.data.joint_pos[:, joint1_idx] - asset.data.default_joint_pos[:, joint1_idx]
        joint2_rel = asset.data.joint_pos[:, joint2_idx] - asset.data.default_joint_pos[:, joint2_idx]
        
        # Apply coordination signs
        joint1_signed = joint1_rel * coord_signs[i][0]
        joint2_signed = joint2_rel * coord_signs[i][1]
        
        # Calculate coordination error
        coord_error = torch.square(joint1_signed - joint2_signed)
        reward += coord_error
    
    reward *= 1 / len(coord_joints) if len(coord_joints) > 0 else 0
    return reward


# vel 
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

def track_lin_and_ang_vel_exp(
    env, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) in the gravity aligned robot frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return torch.exp(-lin_vel_error - ang_vel_error / std**2)

def feet_air_time_positive_abs(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.where(reward < threshold, reward, threshold-reward).clip(-threshold,threshold)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward

def action_rate_l2_clip(env: ManagerBasedRLEnv, clip = -1.0) -> torch.Tensor:
    """Penalize the rate of change of the actions using L2 squared kernel."""
    if clip > 0:
        return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1).clip(-clip,clip)
    else:
        return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)