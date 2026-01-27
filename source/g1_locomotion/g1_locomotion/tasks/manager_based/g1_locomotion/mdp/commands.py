from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class TerrainAwareVelocityCommand(UniformVelocityCommand):
    """Velocity command generator that sets heading=0 for specified terrain types.

    For environments on the specified terrain types (cardinal_heading_terrain_types),
    the heading target is set to 0. For other terrains, the standard uniform heading
    sampling is used.
    """

    cfg: "TerrainAwareVelocityCommandCfg"
    """The configuration of the command generator."""

    def __init__(self, cfg: "TerrainAwareVelocityCommandCfg", env: ManagerBasedEnv):
        """Initialize the command generator.

        Args:
            cfg: The configuration of the command generator.
            env: The environment.
        """
        super().__init__(cfg, env)
        # store terrain reference
        self._terrain = env.scene.terrain if hasattr(env.scene, "terrain") else None

    def _resample_command(self, env_ids: Sequence[int]):
        """Resample the velocity command with terrain-aware heading and yaw velocity.

        For environments on cardinal terrain types:
        - heading is set to 0
        - yaw velocity (ang_vel_z) is set to 0
        For other environments, standard uniform sampling is used.
        """
        # call parent to do the standard sampling
        super()._resample_command(env_ids)

        # check if terrain is available and cardinal terrain types are specified
        if (
            self._terrain is not None
            and self.cfg.cardinal_heading_terrain_types is not None
            and len(self.cfg.cardinal_heading_terrain_types) > 0
        ):
            # get terrain types for the environments
            if isinstance(env_ids, torch.Tensor):
                env_ids_tensor = env_ids.to(device=self.device, dtype=torch.long)
            else:
                env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            terrain_types = self._terrain.terrain_types[env_ids_tensor]

            # determine which envs are on cardinal terrains
            cardinal_types_tensor = torch.tensor(
                self.cfg.cardinal_heading_terrain_types, device=self.device, dtype=torch.long
            )
            is_cardinal = torch.isin(terrain_types, cardinal_types_tensor)

            # for cardinal terrains, set yaw velocity to 0 and heading to 0
            if is_cardinal.any():
                cardinal_indices = env_ids_tensor[is_cardinal]
                # set yaw velocity (ang_vel_z) to 0
                self.vel_command_b[cardinal_indices, 2] = 0.0
                # set heading target to 0 (if heading command is enabled)
                if self.cfg.heading_command:
                    self.heading_target[cardinal_indices] = 0.0


@configclass
class TerrainAwareVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for terrain-aware velocity command generator."""

    class_type: type = TerrainAwareVelocityCommand

    cardinal_heading_terrain_types: list[int] | None = None
    """List of terrain type indices (column indices) where heading should be set to 0.

    If None or empty, all terrains use standard uniform heading sampling.
    The terrain type index corresponds to the column index in the terrain grid,
    which is determined by the sub_terrains proportions in the terrain generator.
    """


# Keep backward compatibility
@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    """Legacy config for level-based velocity command (kept for compatibility)."""
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING
