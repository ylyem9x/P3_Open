# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for custom terrains."""

# import isaaclab.terrains as terrain_gen
import source.g1_locomotion.g1_locomotion.tasks.manager_based.g1_locomotion.terrains as terrain_gen
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

from .loco_hf_terrains_cfg import *

FINETUNE_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=50.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.03, 0.23),
            step_width=0.3,
            platform_width=2.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.08, 0.32),
            step_width=0.3,
            platform_width=2.0,
            border_width=1.0,
            holes=False,
        ),
        "cross_stairs_inv": terrain_gen.MeshCrossInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.05, 0.3),
            step_width=0.3,
            platform_width=2.0,
            stair_width=1.0,
            border_width=0.5,
        ),
        "stonebridge": terrain_gen.HfStonesBridgeTerrainCfg(
            proportion=0.1, platform_width=2.0, border_width=0.25, holes_depth=-2.0,
            stone_height_max=0.05, stone_width_range=(0.3, 0.45), stone_distance_range=(0.2, 0.6),
            stone_length_range=(1.0, 1.0), stone_lateral_distance_range=(0.0, 0.0)
        ),
        "stakes1": terrain_gen.HfDoubleColumnStakesTerrainCfg(
            proportion=0.2, stake_height_max=0.00, stake_side_range=(0.25, 0.40), stake_gap_range=(0.1, 0.3),
            column_gap_range=(0.1, 0.1), column_jitter=0.05, holes_depth=-2.0, platform_width=2.0, border_width=0.25
        ),
        "stakes2": terrain_gen.HfAlternateColumnStakesTerrainCfg(
            proportion=0.2, stake_height_max=0.00, stake_side_range=(0.25, 0.40), stake_gap_range=(0.05, 0.25),
            column_gap_range=(0.1, 0.2), column_jitter=0.05, holes_depth=-2.0, platform_width=2.0, border_width=0.25
        ),
        "hf_steppingstones": terrain_gen.HfSteppingStonesTerrainCfg(
            proportion=0.1, stone_height_max=0.025, stone_width_range=(0.2, 0.4), stone_distance_range=(0.1, 0.25), platform_width=2.0,
            holes_depth=-2.0, border_width=0.25
        ),
    },
)
"""Rough terrains configuration."""
