"""Functions to generate height fields for different terrains."""

from __future__ import annotations

import numpy as np
import scipy.interpolate as interpolate
from typing import TYPE_CHECKING

from isaaclab.terrains.height_field.utils import height_field_to_mesh

if TYPE_CHECKING:
    from . import loco_hf_terrains_cfg

from random import randint

@height_field_to_mesh
def stones_bridge_terrain(difficulty: float, cfg: loco_hf_terrains_cfg.HfStonesBridgeTerrainCfg) -> np.array:
    """Generate a terrain with stones bridge pattern.

    Args:
        difficulty: The difficulty of the terrain. This is a value between 0 and 1.
        cfg: The configuration for the terrain.

    Returns:
        The height field of the terrain as a 2D numpy array with discretized heights.
        The shape of the array is (width, length), where width and length are the number of points
        along the x and y axis, respectively.
    """
    # resolve terrain configuration
    stone_width = cfg.stone_width_range[1] - difficulty * (cfg.stone_width_range[1] - cfg.stone_width_range[0])
    stone_length = cfg.stone_length_range[1] - difficulty * (cfg.stone_length_range[1] - cfg.stone_length_range[0])
    stone_distance = cfg.stone_distance_range[0] + difficulty * (
            cfg.stone_distance_range[1] - cfg.stone_distance_range[0]
    )
    stone_lateral_distance = cfg.stone_lateral_distance_range[0] + difficulty * (
        cfg.stone_lateral_distance_range[1] - cfg.stone_lateral_distance_range[0]
    )

    # switch parameters to discrete units
    # --terrain
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    # --stones
    stone_distance = int(stone_distance / cfg.horizontal_scale)
    stone_lateral_distance = int(stone_lateral_distance / cfg.horizontal_scale)
    stone_width = int(stone_width / cfg.horizontal_scale)
    stone_length = int(stone_length / cfg.horizontal_scale)
    stone_height_max = int(cfg.stone_height_max / cfg.vertical_scale)
    # --holes
    holes_depth = int(cfg.holes_depth / cfg.vertical_scale)
    # -- platform
    platform_width = int(cfg.platform_width / cfg.horizontal_scale)
    # create range of heights
    stone_height_range = np.arange(-stone_height_max - 1, stone_height_max, step=1)

    # create a terrain with a flat platform at one side
    hf_raw = np.full((width_pixels, length_pixels), holes_depth)

    # add the stones
    start_x = stone_distance
    while start_x < width_pixels:
        # ensure that stones stops along x-axis
        stop_x = min(width_pixels, start_x + stone_width)
        # randomly sample x-position
        start_y = (length_pixels - stone_length) // 2 + np.random.choice([-stone_lateral_distance, stone_lateral_distance])
        stop_y = start_y + stone_length
        hf_raw[start_x:stop_x, start_y:stop_y] = np.random.choice(stone_height_range)
        # update y-position
        start_x = stop_x + stone_distance
    start_y = stone_distance
    while start_y < length_pixels:
        # ensure that stones stops along y-axis
        stop_y = min(length_pixels, start_y + stone_width)
        # randomly sample x-position
        start_x = (width_pixels - stone_length) // 2 + np.random.choice([-stone_lateral_distance, stone_lateral_distance])
        stop_x = start_x + stone_length
        hf_raw[start_x:stop_x, start_y:stop_y] = np.random.choice(stone_height_range)
        # update y-position
        start_y = stop_y + stone_distance

    # add the platform in the center
    x1 = (width_pixels - platform_width) // 2
    x2 = (width_pixels + platform_width) // 2
    y1 = (length_pixels - platform_width) // 2
    y2 = (length_pixels + platform_width) // 2
    hf_raw[x1:x2, y1:y2] = 0

    return np.rint(hf_raw).astype(np.int16)


@height_field_to_mesh
def double_column_stakes_terrain(
    difficulty: float, cfg: loco_hf_terrains_cfg.HfDoubleColumnStakesTerrainCfg
) -> np.ndarray:
    """Generate double-column plum-blossom stakes height field (square stakes) extending along x and y directions."""

    # Interpolate parameters based on difficulty
    stake_side = cfg.stake_side_range[1] - difficulty * (
        cfg.stake_side_range[1] - cfg.stake_side_range[0]
    )
    stake_gap = cfg.stake_gap_range[0] + difficulty * (
        cfg.stake_gap_range[1] - cfg.stake_gap_range[0]
    )
    column_gap = cfg.column_gap_range[0] + difficulty * (
        cfg.column_gap_range[1] - cfg.column_gap_range[0]
    )

    # Pixelation parameters
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    stake_side_px = max(1, int(stake_side / cfg.horizontal_scale))
    stake_gap_px = max(0, int(stake_gap / cfg.horizontal_scale))
    column_gap_px = max(0, int(column_gap / cfg.horizontal_scale))
    column_jitter_px = max(0, int(cfg.column_jitter / cfg.horizontal_scale))

    stake_height_max_px = max(0, int(cfg.stake_height_max / cfg.vertical_scale))
    holes_depth_px = int(cfg.holes_depth / cfg.vertical_scale)

    platform_width_px = max(1, int(cfg.platform_width / cfg.horizontal_scale))

    hf_raw = np.full((width_pixels, length_pixels), holes_depth_px, dtype=float)
    half_lower = stake_side_px // 2
    half_upper = stake_side_px - half_lower
    center_offset_px = stake_side_px + column_gap_px

    center_x = width_pixels // 2
    center_y = length_pixels // 2

    rng = np.random.default_rng()
    stake_height_values = (
        np.arange(-stake_height_max_px, stake_height_max_px + 1)
        if stake_height_max_px > 0
        else np.array([0], dtype=int)
    )

    def paint_square(cx: int, cy: int, value: int) -> None:
        if cx < 0 or cx >= width_pixels or cy < 0 or cy >= length_pixels:
            return
        x1 = max(0, cx - half_lower)
        x2 = min(width_pixels, cx + half_upper)
        y1 = max(0, cy - half_lower)
        y2 = min(length_pixels, cy + half_upper)
        hf_raw[x1:x2, y1:y2] = value

    def place_column_pair(primary_pos: int, along_x: bool) -> None:
        if along_x:
            axis_limit_low = half_lower
            axis_limit_high = length_pixels - half_upper
            base_offset = max(center_offset_px // 2, half_lower)
            for sign in (-1, 1):
                jitter = (
                    rng.integers(-column_jitter_px, column_jitter_px + 1)
                    if column_jitter_px > 0
                    else 0
                )
                cy = int(np.clip(center_y + sign * base_offset + jitter, axis_limit_low, axis_limit_high))
                height_value = int(rng.choice(stake_height_values))
                paint_square(primary_pos, cy, height_value)
        else:
            axis_limit_low = half_lower
            axis_limit_high = width_pixels - half_upper
            base_offset = max(center_offset_px // 2, half_lower)
            for sign in (-1, 1):
                jitter = (
                    rng.integers(-column_jitter_px, column_jitter_px + 1)
                    if column_jitter_px > 0
                    else 0
                )
                cx = int(np.clip(center_x + sign * base_offset + jitter, axis_limit_low, axis_limit_high))
                height_value = int(rng.choice(stake_height_values))
                paint_square(cx, primary_pos, height_value)

    def extend_from_center(along_x: bool, direction: int) -> None:
        if along_x:
            start = center_x + direction * (half_upper + stake_gap_px + stake_side_px)
            step = (stake_gap_px + stake_side_px) * direction
            while 0 <= start < width_pixels:
                if not (half_lower <= start <= width_pixels - half_upper):
                    break
                place_column_pair(int(start), along_x=True)
                start += step
        else:
            start = center_y + direction * (half_upper + stake_gap_px + stake_side_px)
            step = (stake_gap_px + stake_side_px) * direction
            while 0 <= start < length_pixels:
                if not (half_lower <= start <= length_pixels - half_upper):
                    break
                place_column_pair(int(start), along_x=False)
                start += step

    def extend_from_edge(along_x: bool) -> None:
        start = 0
        step = stake_gap_px + stake_side_px
        while 0 <= start < width_pixels:
            place_column_pair(int(start), along_x)
            start += step


    # Extend along positive/negative x direction
    # extend_from_center(along_x=True, direction=1)
    # extend_from_center(along_x=True, direction=-1)
    extend_from_edge(along_x=True)

    # Extend along positive/negative y direction
    # extend_from_center(along_x=False, direction=1)
    # extend_from_center(along_x=False, direction=-1)
    extend_from_edge(along_x=False)

    # add the platform in the center
    x1 = (width_pixels - platform_width_px) // 2
    x2 = (width_pixels + platform_width_px) // 2
    y1 = (length_pixels - platform_width_px) // 2
    y2 = (length_pixels + platform_width_px) // 2
    hf_raw[x1:x2, y1:y2] = 0

    return np.rint(hf_raw).astype(np.int16)


@height_field_to_mesh
def concentric_gap_terrain(difficulty: float, cfg: loco_hf_terrains_cfg.HfConcentricGapTerrainCfg) -> np.ndarray:
    """
    Generate concentric gap terrain with a central platform and surrounding gaps. 
    Gap width controlled by difficulty, depth fixed at 2m.
    """
    # Gap depth in pixels
    gap_depth = int(2.0 / cfg.vertical_scale)
    # Gap width, varies with difficulty
    gap_width = cfg.gap_width_range[0] + difficulty * (cfg.gap_width_range[1] - cfg.gap_width_range[0])
    gap_width = int(gap_width / cfg.horizontal_scale)
    # Ground width, varies with difficulty (narrower is harder)
    ground_width = cfg.ground_width_range[0] + (1.0 - difficulty) * (cfg.ground_width_range[1] - cfg.ground_width_range[0])
    ground_width = int(ground_width / cfg.horizontal_scale)
    # Ground height
    ground_height_max = int(cfg.ground_height_max / cfg.vertical_scale)
    # Terrain dimensions
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    # Platform width
    platform_width = int(cfg.platform_width / cfg.horizontal_scale)

    hf_raw = np.zeros((width_pixels, length_pixels))
    start_x, start_y = 0, 0
    stop_x, stop_y = width_pixels, length_pixels
    is_gap = True
    while (stop_x - start_x) > platform_width and (stop_y - start_y) > platform_width:
        if is_gap:
            # Fill gap
            hf_raw[start_x:stop_x, start_y:stop_y] = -gap_depth
            start_x += gap_width
            stop_x -= gap_width
            start_y += gap_width
            stop_y -= gap_width
        else:
            # Fill ground
            hf_raw[start_x:stop_x, start_y:stop_y] = randint(-ground_height_max, ground_height_max)
            start_x += ground_width
            stop_x -= ground_width
            start_y += ground_width
            stop_y -= ground_width
        is_gap = not is_gap
    # add the platform in the center
    x1 = (width_pixels - platform_width) // 2
    x2 = (width_pixels + platform_width) // 2
    y1 = (length_pixels - platform_width) // 2
    y2 = (length_pixels + platform_width) // 2
    hf_raw[x1:x2, y1:y2] = 0
    return np.rint(hf_raw).astype(np.int16)


@height_field_to_mesh
def alternate_column_stakes_terrain(
    difficulty: float, cfg: loco_hf_terrains_cfg.HfDoubleColumnStakesTerrainCfg
) -> np.ndarray:
    """Generate alternating double-column plum-blossom stakes height field (square stakes) along x and y directions."""

    # Interpolate parameters based on difficulty
    stake_side = cfg.stake_side_range[1] - difficulty * (
        cfg.stake_side_range[1] - cfg.stake_side_range[0]
    )
    stake_gap = cfg.stake_gap_range[0] + difficulty * (
        cfg.stake_gap_range[1] - cfg.stake_gap_range[0]
    )
    column_gap = cfg.column_gap_range[1] - difficulty * (
        cfg.column_gap_range[1] - cfg.column_gap_range[0]
    )

    # Pixelation parameters
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    stake_side_px = max(1, int(stake_side / cfg.horizontal_scale))
    stake_gap_px = max(0, int(stake_gap / cfg.horizontal_scale))
    column_gap_px = max(0, int(column_gap / cfg.horizontal_scale))
    column_jitter_px = max(0, int(cfg.column_jitter / cfg.horizontal_scale))

    stake_height_max_px = max(0, int(cfg.stake_height_max / cfg.vertical_scale))
    holes_depth_px = int(cfg.holes_depth / cfg.vertical_scale)

    platform_width_px = max(1, int(cfg.platform_width / cfg.horizontal_scale))

    hf_raw = np.full((width_pixels, length_pixels), holes_depth_px, dtype=float)
    half_lower = stake_side_px // 2
    half_upper = stake_side_px - half_lower

    rng = np.random.default_rng()
    stake_height_values = (
        np.arange(-stake_height_max_px, stake_height_max_px + 1)
        if stake_height_max_px > 0
        else np.array([0], dtype=int)
    )

    def paint_square(cx: int, cy: int, value: int) -> None:
        if cx < 0 or cx >= width_pixels or cy < 0 or cy >= length_pixels:
            return
        x1 = max(0, cx - half_lower)
        x2 = min(width_pixels, cx + half_upper)
        y1 = max(0, cy - half_lower)
        y2 = min(length_pixels, cy + half_upper)
        hf_raw[x1:x2, y1:y2] = value

    def place_alternate_columns(start_pos: int, along_x: bool) -> None:
        offset = column_gap_px // 2 # For alternating offset
        step = stake_gap_px + stake_side_px
        while start_pos < (width_pixels if along_x else length_pixels):
            jitter = (
                rng.integers(-column_jitter_px, column_jitter_px + 1)
                if column_jitter_px > 0
                else 0
            )
            height_value = int(rng.choice(stake_height_values))

            if along_x:
                cx = start_pos
                cy = (length_pixels // 2) + offset + jitter
                paint_square(cx, cy, height_value)
            else:
                cy = start_pos
                cx = (width_pixels // 2) + offset + jitter
                paint_square(cx, cy, height_value)

            # Update offset for alternation
            offset = -offset
            start_pos += step

    # Place alternately along x and y directions
    place_alternate_columns(0, along_x=True)
    place_alternate_columns(0, along_x=False)

    # add the platform in the center
    x1 = (width_pixels - platform_width_px) // 2
    x2 = (width_pixels + platform_width_px) // 2
    y1 = (length_pixels - platform_width_px) // 2
    y2 = (length_pixels + platform_width_px) // 2
    hf_raw[x1:x2, y1:y2] = 0

    return np.rint(hf_raw).astype(np.int16)


import trimesh
from isaaclab.terrains.trimesh.utils import make_border, make_plane


def cross_inverted_pyramid_stairs_terrain(
    difficulty: float, cfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate cross-shaped inverted pyramid stairs terrain.
    
    Steps exist only in ±x, ±y directions; diagonals are level with the central platform.
    
    Args:
        difficulty: Difficulty (0-1)
        cfg: MeshCrossInvertedPyramidStairsTerrainCfg Configuration
        
    Returns:
        (List of meshes, origin coordinates)
    """
    # Parse difficulty-related parameters
    step_height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])
    
    # Calculate number of steps
    num_steps_x = (cfg.size[0] - 2 * cfg.border_width - cfg.platform_width) // (2 * cfg.step_width) + 1
    num_steps_y = (cfg.size[1] - 2 * cfg.border_width - cfg.platform_width) // (2 * cfg.step_width) + 1
    num_steps = int(min(num_steps_x, num_steps_y))
    total_height = (num_steps + 1) * step_height
    
    meshes_list = []
    
    # Terrain center
    terrain_center = [0.5 * cfg.size[0], 0.5 * cfg.size[1], 0.0]
    terrain_size = (cfg.size[0] - 2 * cfg.border_width, cfg.size[1] - 2 * cfg.border_width)
    
    # Generate border (level with ground, at the highest point)
    if cfg.border_width > 0.0:
        border_center = [terrain_center[0], terrain_center[1], -step_height / 2]
        border_inner_size = (terrain_size[0], terrain_size[1])
        border_meshes = make_border(cfg.size, border_inner_size, step_height, border_center)
        meshes_list += border_meshes
    
    # Generate cross stairs (using stair_width as corridor width)
    for k in range(num_steps):
        # Cross shape: Only extend along stair_width
        box_size = (cfg.stair_width, cfg.stair_width)
        
        # Calculate box position and dimensions
        box_z = terrain_center[2] - total_height / 2 - (k + 1) * step_height / 2.0
        box_offset = (k + 0.5) * cfg.step_width
        box_height = total_height - (k + 1) * step_height
        
        # Vertical direction (±y)
        box_dims = (box_size[0], cfg.step_width, box_height)
        # Up (+y)
        box_pos = (terrain_center[0], terrain_center[1] + terrain_size[1] / 2.0 - box_offset, box_z)
        box_top = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # Down (-y)
        box_pos = (terrain_center[0], terrain_center[1] - terrain_size[1] / 2.0 + box_offset, box_z)
        box_bottom = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        
        # Horizontal direction (±x)
        box_dims = (cfg.step_width, box_size[1], box_height)
        # Right (+x)
        box_pos = (terrain_center[0] + terrain_size[0] / 2.0 - box_offset, terrain_center[1], box_z)
        box_right = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        # Left (-x)
        box_pos = (terrain_center[0] - terrain_size[0] / 2.0 + box_offset, terrain_center[1], box_z)
        box_left = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
        
        meshes_list += [box_top, box_bottom, box_right, box_left]
    
    # Central platform
    center_platform_size = terrain_size[0] - 2 * num_steps * cfg.step_width
    box_dims = (center_platform_size, center_platform_size, step_height)
    box_pos = (terrain_center[0], terrain_center[1], terrain_center[2] - total_height - step_height / 2)
    box_middle = trimesh.creation.box(box_dims, trimesh.transformations.translation_matrix(box_pos))
    meshes_list.append(box_middle)
    
    # Four corner platforms (level with central platform)
    # Corner area size (terrain size minus cross area)
    corner_size_x = (terrain_size[0] - cfg.stair_width) / 2
    corner_size_y = (terrain_size[1] - cfg.stair_width) / 2
    
    # Corner platform height = Central platform height
    corner_box_height = step_height - 1.0
    corner_box_z = terrain_center[2] - total_height - step_height / 2 -1.0
    
    # Four corner positions
    corners = [
        (terrain_center[0] + cfg.stair_width / 2 + corner_size_x / 2, 
         terrain_center[1] + cfg.stair_width / 2 + corner_size_y / 2),  # Top-right
        (terrain_center[0] - cfg.stair_width / 2 - corner_size_x / 2, 
         terrain_center[1] + cfg.stair_width / 2 + corner_size_y / 2),  # Top-left
        (terrain_center[0] + cfg.stair_width / 2 + corner_size_x / 2, 
         terrain_center[1] - cfg.stair_width / 2 - corner_size_y / 2),  # Bottom-right
        (terrain_center[0] - cfg.stair_width / 2 - corner_size_x / 2, 
         terrain_center[1] - cfg.stair_width / 2 - corner_size_y / 2),  # Bottom-left
    ]
    
    for cx, cy in corners:
        corner_dims = (corner_size_x, corner_size_y, corner_box_height)
        corner_pos = (cx, cy, corner_box_z)
        corner_box = trimesh.creation.box(corner_dims, trimesh.transformations.translation_matrix(corner_pos))
        meshes_list.append(corner_box)
    
    # Origin coordinates (top surface of central platform)
    origin = np.array([terrain_center[0], terrain_center[1], -(num_steps + 1) * step_height])
    
    return meshes_list, origin