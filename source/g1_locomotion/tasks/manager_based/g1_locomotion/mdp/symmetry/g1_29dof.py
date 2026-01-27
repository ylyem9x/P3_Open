# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Functions to specify the symmetry in the observation and action space for G1 29DOF."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# specify the functions that are available for import
__all__ = ["compute_symmetric_states"]


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    """Augments the given observations and actions by applying symmetry transformations.

    This function creates augmented versions of the provided observations and actions by applying
    two symmetrical transformations: original and left-right. The symmetry transformation is 
    beneficial for reinforcement learning tasks by providing additional diverse data without 
    requiring additional data collection.

    Args:
        env: The environment instance.
        obs: The original observation tensor dictionary. Defaults to None.
        actions: The original actions tensor. Defaults to None.

    Returns:
        Augmented observations and actions tensors, or None if the respective input was None.
    """

    # observations
    if obs is not None:
        batch_size = obs.batch_size[0]
        # since we have 2 different symmetries (original + left-right), we need to augment the batch size by 2
        obs_aug = obs.repeat(2)

        # policy observation group
        # -- original
        obs_aug["policy"][:batch_size] = obs["policy"][:]
        # -- left-right
        obs_aug["policy"][batch_size : 2 * batch_size] = _transform_policy_obs_left_right(env.unwrapped, obs["policy"])
    else:
        obs_aug = None

    # actions
    if actions is not None:
        # Handle case where actions might be a tuple (unpack if needed)
        if isinstance(actions, tuple):
            # Take the first element which should be the actual actions tensor
            actions = actions[0]
        
        # Verify we have a valid tensor
        if actions is not None and torch.is_tensor(actions) and len(actions.shape) >= 2:
            batch_size = actions.shape[0]
            # since we have 2 different symmetries, we need to augment the batch size by 2
            actions_aug = torch.zeros(batch_size * 2, actions.shape[1], device=actions.device)
            # -- original
            actions_aug[:batch_size] = actions[:]
            # -- left-right
            actions_aug[batch_size : 2 * batch_size] = _transform_actions_left_right(actions)
        else:
            actions_aug = None
    else:
        actions_aug = None

    return obs_aug, actions_aug


"""
Symmetry functions for observations.
"""


def _transform_policy_obs_left_right(env: ManagerBasedRLEnv, obs: torch.Tensor) -> torch.Tensor:
    """Apply a left-right symmetry transformation to the observation tensor.

    This function modifies the given observation tensor by applying transformations
    that represent a symmetry with respect to the left-right axis. This includes
    negating certain components of the linear and angular velocities, projected gravity,
    velocity commands, and flipping the joint positions, joint velocities, and last actions
    for the G1 humanoid robot. Additionally, if height-scan data is present, it is flipped
    along the relevant dimension.

    Args:
        env: The environment instance from which the observation is obtained.
        obs: The observation tensor to be transformed.

    Returns:
        The transformed observation tensor with left-right symmetry applied.
    """
    # copy observation tensor
    obs = obs.clone()
    device = obs.device
    
    # # Observation structure for G1 29DOF:
    # # 0-2: base_lin_vel (3)
    # # 3-5: base_ang_vel (3)
    # # 6-8: projected_gravity (3)
    # # 9-11: velocity_commands (3)
    # # 12-40: joint_pos (29)
    # # 41-69: joint_vel (29)
    # # 70-98: actions (29)
    # # 99-285: height_scan (187)
    
    # # Transform velocity components
    # # lin vel: flip y component (left-right axis)
    # obs[:, :3] = obs[:, :3] * torch.tensor([1, -1, 1], device=device)
    # # ang vel: flip x and z components
    # obs[:, 3:6] = obs[:, 3:6] * torch.tensor([-1, 1, -1], device=device)
    # # projected gravity: flip y component
    # obs[:, 6:9] = obs[:, 6:9] * torch.tensor([1, -1, 1], device=device)
    # # velocity command: flip y (lateral) and yaw (angular z) components
    # obs[:, 9:12] = obs[:, 9:12] * torch.tensor([1, -1, -1], device=device)
    
    # # Transform joint-related data
    # # joint pos
    # obs[:, 12:41] = _switch_g1_joints_left_right(obs[:, 12:41])
    # # joint vel
    # obs[:, 41:70] = _switch_g1_joints_left_right(obs[:, 41:70])
    # # last actions
    # obs[:, 70:99] = _switch_g1_joints_left_right(obs[:, 70:99])

    # # Transform height scan if present
    # # note: this is hard-coded for grid-pattern of ordering "xy" and size (1.6, 1.0)
    # # height_scan is 11x17 grid, apply left-right symmetry to z-coordinate
    # if "height_scan" in env.observation_manager.active_terms["policy"]:
    #     height_scan = obs[:, 99:660].view(-1, 11, 17, 3)  # Reshape to (batch, grid_x, grid_y, 3)
    #     # Only flip the z-coordinate for left-right symmetry along the x-axis
    #     height_scan[..., 2] = height_scan[..., 2].flip(dims=[1])  # Flip z along the x-axis (grid height)
    #     obs[:, 99:660] = height_scan.view(-1, 11 * 17 * 3)  # Flatten back to original shape


    # differAC
    # Transform velocity components
    # ang vel: flip x and z components
    obs[:, :3] = obs[:, :3] * torch.tensor([-1, 1, -1], device=device)
    # projected gravity: flip y component
    obs[:, 3:6] = obs[:, 3:6] * torch.tensor([1, -1, 1], device=device)
    # velocity command: flip y (lateral) and yaw (angular z) components
    obs[:, 6:9] = obs[:, 6:9] * torch.tensor([1, -1, -1], device=device)
    
    # Transform joint-related data
    # joint pos
    obs[:, 9:38] = _switch_g1_joints_left_right(obs[:, 9:38])
    # joint vel
    obs[:, 38:67] = _switch_g1_joints_left_right(obs[:, 38:67])
    # last actions
    obs[:, 67:96] = _switch_g1_joints_left_right(obs[:, 67:96])

    # Transform height scan if present
    # note: this is hard-coded for grid-pattern of ordering "xy" and size (1.6, 1.0)
    # height_scan is 11x17 grid, apply left-right symmetry to z-coordinate
    if "height_scan" in env.observation_manager.active_terms["policy"]:
        height_scan = obs[:, 96:657].view(-1, 11, 17, 3)  # Reshape to (batch, grid_x, grid_y, 3)
        # Only flip the z-coordinate for left-right symmetry along the x-axis
        height_scan[..., 2] = height_scan[..., 2].flip(dims=[1])  # Flip z along the x-axis (grid height)
        obs[:, 96:657] = height_scan.view(-1, 11 * 17 * 3)  # Flatten back to original shape

    return obs


"""
Symmetry functions for actions.
"""


def _transform_actions_left_right(actions: torch.Tensor) -> torch.Tensor:
    """Applies a left-right symmetry transformation to the actions tensor.

    This function modifies the given actions tensor by applying transformations
    that represent a symmetry with respect to the left-right axis. This includes
    flipping the joint actions for the G1 humanoid robot.

    Args:
        actions: The actions tensor to be transformed.

    Returns:
        The transformed actions tensor with left-right symmetry applied.
    """
    actions = actions.clone()
    actions[:] = _switch_g1_joints_left_right(actions[:])
    return actions


"""
Helper functions for symmetry.

G1 29DOF joint ordering:
[
    'left_hip_pitch_joint',       # 0
    'left_hip_roll_joint',        # 1
    'left_hip_yaw_joint',         # 2
    'left_knee_joint',            # 3
    'left_ankle_pitch_joint',     # 4
    'left_ankle_roll_joint',      # 5
    'right_hip_pitch_joint',      # 6
    'right_hip_roll_joint',       # 7
    'right_hip_yaw_joint',        # 8
    'right_knee_joint',           # 9
    'right_ankle_pitch_joint',    # 10
    'right_ankle_roll_joint',     # 11
    'waist_yaw_joint',            # 12
    'waist_roll_joint',           # 13
    'waist_pitch_joint',          # 14
    'left_shoulder_pitch_joint',  # 15
    'left_shoulder_roll_joint',   # 16
    'left_shoulder_yaw_joint',    # 17
    'left_elbow_joint',           # 18
    'left_wrist_roll_joint',      # 19
    'left_wrist_pitch_joint',     # 20
    'left_wrist_yaw_joint',       # 21
    'right_shoulder_pitch_joint', # 22
    'right_shoulder_roll_joint',  # 23
    'right_shoulder_yaw_joint',   # 24
    'right_elbow_joint',          # 25
    'right_wrist_roll_joint',     # 26
    'right_wrist_pitch_joint',    # 27
    'right_wrist_yaw_joint',      # 28
]

Left-Right symmetry mapping:
- Left leg <-> Right leg: [0-5] <-> [6-11]
- Left arm <-> Right arm: [15-21] <-> [22-28]
- Waist joints [12-14] remain unchanged but may need sign flips
"""


def _switch_g1_joints_left_right(joint_data: torch.Tensor) -> torch.Tensor:
    """Applies a left-right symmetry transformation to the joint data tensor."""
    joint_data_switched = torch.zeros_like(joint_data)
    
    # Left leg -> Right leg position
    # left_hip_pitch (0) -> right_hip_pitch (6)
    # left_hip_roll (1) -> right_hip_roll (7) [flip sign for roll]
    # left_hip_yaw (2) -> right_hip_yaw (8) [flip sign for yaw]
    # left_knee (3) -> right_knee (9)
    # left_ankle_pitch (4) -> right_ankle_pitch (10)
    # left_ankle_roll (5) -> right_ankle_roll (11) [flip sign for roll]
    joint_data_switched[..., [6, 7, 8, 9, 10, 11]] = joint_data[..., [0, 1, 2, 3, 4, 5]]
    
    # Right leg -> Left leg position
    joint_data_switched[..., [0, 1, 2, 3, 4, 5]] = joint_data[..., [6, 7, 8, 9, 10, 11]]
    
    # Waist joints - keep original position but flip signs for roll and yaw
    # waist_yaw (12) -> flip sign
    # waist_roll (13) -> flip sign
    # waist_pitch (14) -> keep same
    joint_data_switched[..., 12] = -joint_data[..., 12]  # waist_yaw
    joint_data_switched[..., 13] = -joint_data[..., 13]  # waist_roll
    joint_data_switched[..., 14] = joint_data[..., 14]   # waist_pitch
    
    # Left arm -> Right arm position
    # left_shoulder_pitch (15) -> right_shoulder_pitch (22)
    # left_shoulder_roll (16) -> right_shoulder_roll (23) [flip sign for roll]
    # left_shoulder_yaw (17) -> right_shoulder_yaw (24) [flip sign for yaw]
    # left_elbow (18) -> right_elbow (25)
    # left_wrist_roll (19) -> right_wrist_roll (26) [flip sign for roll]
    # left_wrist_pitch (20) -> right_wrist_pitch (27)
    # left_wrist_yaw (21) -> right_wrist_yaw (28) [flip sign for yaw]
    joint_data_switched[..., [22, 23, 24, 25, 26, 27, 28]] = joint_data[..., [15, 16, 17, 18, 19, 20, 21]]
    
    # Right arm -> Left arm position
    joint_data_switched[..., [15, 16, 17, 18, 19, 20, 21]] = joint_data[..., [22, 23, 24, 25, 26, 27, 28]]
    
    # Flip signs for roll and yaw joints to maintain proper symmetry
    # Hip roll joints: left (1) and right (7)
    joint_data_switched[..., [1, 7]] *= -1.0
    # Hip yaw joints: left (2) and right (8)
    joint_data_switched[..., [2, 8]] *= -1.0
    # Ankle roll joints: left (5) and right (11)
    joint_data_switched[..., [5, 11]] *= -1.0
    
    # Shoulder roll joints: left (16) and right (23)
    joint_data_switched[..., [16, 23]] *= -1.0
    # Shoulder yaw joints: left (17) and right (24)
    joint_data_switched[..., [17, 24]] *= -1.0
    # Wrist roll joints: left (19) and right (26)
    joint_data_switched[..., [19, 26]] *= -1.0
    # Wrist yaw joints: left (21) and right (28)
    joint_data_switched[..., [21, 28]] *= -1.0
    
    return joint_data_switched
