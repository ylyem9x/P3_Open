from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers.command_manager import CommandTerm

def inf_in_scan(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Height scan from the given sensor w.r.t. the sensor's frame.

    Returns True if any scan values contain inf for that environment, otherwise returns the height scan values.
    The provided offset (Defaults to 0.5) is subtracted from the returned values.
    """
    # extract the used quantities (to enable type-hinting)
    sensor = env.scene.sensors[sensor_cfg.name]
    
    # check if any scan values contain inf for each environment
    has_inf = torch.isinf(sensor.data.ray_hits_w[..., 2])
    
    # return True for environments with any inf, False otherwise
    has_inf_per_env = has_inf.any(dim=-1, keepdim=False)
    
    # return boolean tensor indicating which environments have inf
    return has_inf_per_env