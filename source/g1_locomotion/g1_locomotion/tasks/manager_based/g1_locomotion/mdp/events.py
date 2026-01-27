from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def reset_root_state_uniform_with_terrain_awareness(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    cardinal_yaw_terrain_types: list[int] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset the asset root state with terrain-aware yaw configuration.

    For environments on specified terrain types (cardinal_yaw_terrain_types), the robot
    is reset with yaw=0 and pose_range for y is ignored (set to 0). For other terrains,
    the standard uniform reset is used.

    Args:
        env: The environment instance.
        env_ids: The environment indices to reset.
        pose_range: Dictionary of pose ranges. For cardinal terrains, only 'x' is used.
        velocity_range: Dictionary of velocity ranges.
        cardinal_yaw_terrain_types: List of terrain type indices that require cardinal yaw (0 degrees).
            If None, all terrains use standard uniform reset.
        asset_cfg: The asset configuration. Defaults to SceneEntityCfg("robot").
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    # get default root state
    root_states = asset.data.default_root_state[env_ids].clone()

    # determine which envs are on cardinal terrains
    if cardinal_yaw_terrain_types is not None and hasattr(env.scene, "terrain") and env.scene.terrain is not None:
        terrain_types = env.scene.terrain.terrain_types[env_ids]
        cardinal_types_tensor = torch.tensor(cardinal_yaw_terrain_types, device=asset.device)
        is_cardinal = torch.isin(terrain_types, cardinal_types_tensor)
    else:
        is_cardinal = torch.zeros(len(env_ids), dtype=torch.bool, device=asset.device)

    # prepare random samples
    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    # for cardinal terrains: y=0, yaw=0
    rand_samples[is_cardinal, 1] = 0.0  # y = 0
    rand_samples[is_cardinal, 5] = 0.0  # yaw = 0

    # compute positions and orientations
    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + rand_samples[:, 0:3]
    orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)

    # velocities
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)
    velocities = root_states[:, 7:13] + rand_samples

    # set into the physics simulation
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)


def get_terrain_type_indices_by_name(
    terrain_generator_cfg,
    terrain_names: list[str],
) -> list[int]:
    """Get terrain type indices (column indices) from terrain names.

    This function calculates which column indices correspond to the specified terrain names
    based on the sub_terrains configuration and their proportions.

    Args:
        terrain_generator_cfg: The terrain generator configuration.
        terrain_names: List of terrain names to find indices for.

    Returns:
        List of column indices corresponding to the specified terrain names.
    """
    if terrain_generator_cfg is None or not hasattr(terrain_generator_cfg, "sub_terrains"):
        return []

    sub_terrains = terrain_generator_cfg.sub_terrains
    num_cols = terrain_generator_cfg.num_cols

    # calculate normalized proportions
    proportions = [cfg.proportion for cfg in sub_terrains.values()]
    total_proportion = sum(proportions)
    normalized_proportions = [p / total_proportion for p in proportions]

    # calculate cumulative proportions to determine column boundaries
    cumulative = 0.0
    terrain_col_ranges = {}  # terrain_name -> (start_col, end_col)
    terrain_names_list = list(sub_terrains.keys())

    for i, (name, prop) in enumerate(zip(terrain_names_list, normalized_proportions)):
        start_col = int(cumulative * num_cols)
        cumulative += prop
        end_col = int(cumulative * num_cols)
        terrain_col_ranges[name] = (start_col, end_col)

    # find column indices for requested terrain names
    result_indices = []
    for name in terrain_names:
        if name in terrain_col_ranges:
            start_col, end_col = terrain_col_ranges[name]
            result_indices.extend(range(start_col, end_col))

    return sorted(set(result_indices))
