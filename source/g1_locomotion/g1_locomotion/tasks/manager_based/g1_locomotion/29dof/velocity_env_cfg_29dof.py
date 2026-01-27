# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

##########################
##      非对称AC版本      ##
##########################

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from source.g1_locomotion.g1_locomotion.tasks.manager_based.g1_locomotion import mdp
# import isaaclab.terrains as terrain_gen
import source.g1_locomotion.g1_locomotion.tasks.manager_based.g1_locomotion.terrains as terrain_gen

##
# Pre-defined configs
##
from source.g1_locomotion.g1_locomotion.tasks.manager_based.g1_locomotion.terrains.terrain_cfg import ROUGH_TERRAINS_CFG  # isort: skip
from source.g1_locomotion.g1_locomotion.tasks.manager_based.g1_locomotion.terrains.finetune_terrain_cfg import FINETUNE_ROUGH_TERRAINS_CFG
from source.g1_locomotion.g1_locomotion.tasks.manager_based.g1_locomotion.assets.robots.unitree import UNITREE_G1_29DOF_CFG as ROBOT_CFG
##
# Scene definition
##


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        # terrain_generator=ROUGH_TERRAINS_CFG,
        terrain_generator=FINETUNE_ROUGH_TERRAINS_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_cast_drift_range = {"x":(0.2,0.2)},
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[1.2, 0.8]),  # 分辨率0.05m，范围1.7mx1.1m，尺寸35x23
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    height_scanner_noised = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_cast_drift_range = {"x":(0.175,0.225),"y":(-0.025,0.025)},
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[1.2, 0.8]),  # 分辨率0.05m，范围1.7mx1.1m，尺寸35x23
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    left_foot_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 5.0)),
        ray_cast_drift_range = {"x":(0.04,0.04)},
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.06, size=[0.18, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    right_foot_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 5.0)),
        ray_cast_drift_range = {"x":(0.04,0.04)},
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.06, size=[0.18, 0.06]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    feet_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
        debug_vis=False,
        track_contact_points=True,
        track_air_time=True,
        filter_prim_paths_expr=["/World/ground"],
    )
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.TerrainAwareVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.05,
        rel_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.5,
        debug_vis=False,
        ranges=mdp.TerrainAwareVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 1.0), lin_vel_y=(-0.0, 0.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
        # 对于这些地形类型，heading=0
        # 地形类型索引由 terrain_generator 的 sub_terrains 比例决定
        # stonebridge(10%), stakes1(20%), stakes2(20%), hf_steppingstones(10%)
        # 对应列索引: 8-9, 9-12, 13-16, 17-19 (共20列)
        cardinal_heading_terrain_types=list(range(6, 20)),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""
        # observation terms (order preserved)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.05, n_max=0.05))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-0.1, n_max=0.1))
        actions = ObsTerm(func=mdp.last_action)
        # actions = ObsTerm(func=mdp.obs_action_mean)
        # height_scanner = ObsTerm(func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner_noised"), "offset": 0.83},
        #     noise=Unoise(n_min=-0.01, n_max=0.01),
        #     clip=(-0.4, 0.4),
        #     scale=10.0,
        # )
        def __post_init__(self):
            self.enable_corruption = True   # 加噪（默认Fasle）
            self.concatenate_terms = True   # 拼接（默认True）

    # observation groups
    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        actions = ObsTerm(func=mdp.last_action)
        # action_mean = ObsTerm(func=mdp.obs_action_mean)
        height_scanner = ObsTerm(func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )
        feet_air_time = ObsTerm(func=mdp.obs_feet_air_time,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")},
            clip=(0.0,2.0))

    # privileged observations
    critic: CriticCfg = CriticCfg()
    
    @configclass
    class ScanCfg(ObsGroup):
        height_scanner = ObsTerm(func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner_noised"), "offset": 0.83},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-0.4, 0.4),
            scale=10.0,
        )
        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
    # observation groups
    scan_dot: ScanCfg = ScanCfg()

    @configclass
    class VelCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
    # observation groups
    vel: VelCfg = VelCfg()

    @configclass
    class ObsHisCfg(ObsGroup):
        """Observations for policy group."""
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.05, n_max=0.05))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-0.1, n_max=0.1))
        actions = ObsTerm(func=mdp.last_action)
        # actions_mean = ObsTerm(func=mdp.obs_action_mean)
        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True   # 加噪（默认Fasle）
            self.concatenate_terms = True   # 拼接（默认True）
    obs_his: ObsHisCfg = ObsHisCfg()

    @configclass
    class ObsHisSPRCfg(ObsGroup):
        """SPR专用历史观测：存储历史观测用于多步self-prediction"""
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.05, n_max=0.05))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-0.1, n_max=0.1))
        actions = ObsTerm(func=mdp.last_action)
        def __post_init__(self):
            self.history_length = 10  # 存储更多历史步骤以支持多步SPR预测
            self.enable_corruption = True
            self.concatenate_terms = True   # 必须为True，否则rollout_storage不支持
    obs_his_spr: ObsHisSPRCfg = ObsHisSPRCfg()  # SPR版历史观测

@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),    # 0.8
            "dynamic_friction_range": (0.3, 1.0),   # 0.6
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)},
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform_with_terrain_awareness,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            # 对于这些地形类型，y=0, yaw=0
            # 地形类型索引由 terrain_generator 的 sub_terrains 比例决定
            # stonebridge(10%), stakes1(20%), stakes2(20%), hf_steppingstones(10%)
            # 对应列索引: 8-9, 9-12, 13-16, 17-19 (共20列)
            "cardinal_yaw_terrain_types": list(range(6, 20)),
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),  # "velocity_range": (0.0, 0.0),
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-25.0)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.25},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, 
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.25}
    )
    # track_combine_vel_exp = RewTerm(
    #     func=mdp.track_lin_and_ang_vel_exp, 
    #     weight=3.0,
    #     params={"command_name": "base_velocity", "std": 0.4}
    # )

    # -- penalties
    ang_vel_xy_l2 = RewTerm(
        func=mdp.ang_vel_xy_l2, 
        weight=-0.05
    )
    undesired_contacts1 = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]), # 为了轻点踏地吗？
        },
    )
    undesired_contacts2 = RewTerm(
        func=mdp.undesired_contacts,
        weight=-5.0,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_knee_link", ".*_hip_yaw_link"]),
        },
    )
    # undesired_contacts_terminal = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-10.0,
    #     params={
    #         "threshold": 1,
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["torso_link", ".*_shoulder_.*_link", "pelvis"]),
    #     },
    # )
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2, 
        weight=-1.5e-7,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])
        },
    )
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.25e-7,
        params={
             "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])
        },
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])},
    )
    dof_torques_limits = RewTerm(
        func=mdp.applied_torque_limits,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*", "waist_.*"])},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)

    # -- style
    feet_air_time_abs = RewTerm(
        func=mdp.feet_air_time_positive_abs,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "threshold": 0.5,
        },
    )
    feet_air_time_variance = RewTerm(
        func=mdp.air_time_variance_penalty,
        weight=-0.05,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
        },
    )    
    # Encourage feet to land on locally flat patches (uses contact positions + raycast sampling)
    # flat_feet_contact = RewTerm(
    #     func=mdp.feet_contact_flatness,
    #     weight=0.2,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("feet_contact", body_names=".*_ankle_roll_link"),
    #         "patch_radius": 0.05,
    #         "num_ring_samples": 8,
    #         "max_height_variation": 0.02,
    #         "reward_when_flat": 1.0,
    #         "require_contact": True,
    #     },
    # )
    # unflat_feet_penalty = RewTerm(
    #     func=mdp.feet_scan_flatness,
    #     weight=-0.25,
    #     params={
    #         "left_sensor_cfg": SceneEntityCfg("left_foot_scanner"),
    #         "right_sensor_cfg": SceneEntityCfg("right_foot_scanner"),
    #         "contact_sensor_cfg": SceneEntityCfg("feet_contact"),
    #     }
    # )
    # -- coordination (cross-body coordination)
    joint_coordination = RewTerm(
        func=mdp.joint_coordination_rel,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "coord_joints": [
                # 对侧协调：左腿前摆时右臂前摆（相同方向的相对运动）
                ["left_hip_pitch_joint", "right_shoulder_pitch_joint"],
                ["right_hip_pitch_joint", "left_shoulder_pitch_joint"],
            ],
            "coord_signs": [
                [1.0, 1.0],  # 左髋和右肩：相同方向运动
                [1.0, 1.0],  # 右髋和左肩：相同方向运动
            ],
        },
    )
    # Penalize deviation from default of the joints that are not essential for locomotion
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )
    joint_deviation_arms1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[".*_shoulder_.*_joint",]
            )
        },
    )
    joint_deviation_arms2 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_wrist_.*",
                    ".*_elbow_joint",
                ],
            )
        },
    )
    joint_deviation_waists1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "waist_yaw_joint",
                ],
            )
        },
    )
    joint_deviation_waists2 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "waist_pitch_joint",
                    "waist_roll_joint",
                ],
            )
        },
    )
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=-0.1,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", 
                body_names=["torso_link", ".*_shoulder_.*_link", "pelvis"]
                # body_names=["torso_link"]
            ), "threshold": 10.0},
    )
    base_rot = DoneTerm(func=mdp.bad_orientation, params={"limit_angle":0.785,
                                                          "asset_cfg": SceneEntityCfg("robot", body_names=["torso_link","pelvis"])
                                                          })
    inf_scan = DoneTerm(func=mdp.inf_in_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, time_out=True)


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


##
# Environment configuration
##


@configclass
class G1RoughEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.sim.physx.gpu_collision_stack_size += 4096*4096*16
        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = True
        
        # 预训练取消注释, finetune 注释掉
        # Randomization
        # self.events.push_robot = None
        # self.events.add_base_mass = None
        # self.events.base_com = None
        # # Observations
        # self.observations.policy.base_ang_vel.noise=None
        # self.observations.policy.projected_gravity.noise=None
        # self.observations.policy.velocity_commands.noise=None
        # self.observations.policy.joint_pos.noise=None
        # self.observations.policy.joint_vel.noise=None
        # self.observations.policy.actions.noise=None
        # self.observations.scan_dot.height_scanner.noise=None


        # finetune 取消注释，预训练注释掉
        # self.events.reset_base.params= {
        #     "pose_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0), "yaw": (0.0, 0.0)},
        #     "velocity_range": {
        #         "x": (0.0, 0.0),
        #         "y": (0.0, 0.0),
        #         "z": (0.0, 0.0),
        #         "roll": (0.0, 0.0),
        #         "pitch": (0.0, 0.0),
        #         "yaw": (0.0, 0.0),
        #     }
        # }
        # self.commands.base_velocity.ranges.heading = (0.0, 0.0)




@configclass
class G1RoughEnvCfg_PLAY(G1RoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.episode_length_s = 40.0
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None

        self.events.reset_base.params= {
            "pose_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0), "yaw": (0, 0)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            }
        }

        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 1
            self.scene.terrain.terrain_generator.num_cols = 1
            self.scene.terrain.terrain_generator.curriculum = False
            self.scene.terrain.terrain_generator.sub_terrains =  {
                # "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                #     proportion=0.3,
                #     step_height_range=(0.15, 0.15),
                #     step_width=0.4,
                #     platform_width=3.0,
                #     border_width=1.0,
                #     holes=False,
                # ),
                # "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                #     proportion=0.3,
                #     step_height_range=(0.12, 0.12),
                #     step_width=0.3,
                #     platform_width=3.0,
                #     border_width=1.0,
                #     holes=False,
                # ),
                # "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                #     proportion=0.2, grid_width=0.45, grid_height_range=(0.1, 0.1), platform_width=2.0
                # ),
                # "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                #     proportion=0.1, noise_range=(0.02, 0.1), noise_step=0.01, border_width=0.25
                # ),
                # "hf_steppingstones": terrain_gen.HfSteppingStonesTerrainCfg(
                #     proportion=1.0, stone_height_max=0.0, stone_width_range=(0.3, 0.3), stone_distance_range=(0.2, 0.2), platform_width=2.0,
                #     holes_depth=-2.0, border_width=0.25
                # ),
                # "stonebridge": terrain_gen.HfStonesBridgeTerrainCfg(
                #     proportion=1.0, platform_width=2.0, border_width=0.25, holes_depth=-2.0,
                #     stone_height_max=0.0, stone_width_range=(0.3, 0.3), stone_distance_range=(0.4, 0.4),
                #     stone_length_range=(0.4, 0.4), stone_lateral_distance_range=(0.0, 0.0)
                # ),
                # "stakes1": terrain_gen.HfDoubleColumnStakesTerrainCfg(
                #     proportion=0.5, stake_height_max=0.0, stake_side_range=(0.20, 0.20), stake_gap_range=(0.3, 0.3),
                #     column_gap_range=(0.1, 0.1), column_jitter=0.05, holes_depth=-2.0, platform_width=2.0, border_width=0.25
                # ),
                "stakes2": terrain_gen.HfAlternateColumnStakesTerrainCfg(
                    proportion=0.5, stake_height_max=0.0, stake_side_range=(0.20, 0.20), stake_gap_range=(0.15, 0.15),
                    column_gap_range=(0.1, 0.1), column_jitter=0.0, holes_depth=-2.0, platform_width=2.0, border_width=0.25
                ),
                # "hf_gaps": terrain_gen.HfConcentricGapTerrainCfg(
                #             proportion=1.0, gap_width_range=(0.5, 0.5), platform_width=2.0, border_width=0.25, gap_depth=-1.0,
                #             ground_width_range=(0.5, 0.5), ground_height_max=0.0
                # ),
                # "plane": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)
            }

        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 0.5)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        self.observations.policy.height_scan.params["noise"]=False
        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None
