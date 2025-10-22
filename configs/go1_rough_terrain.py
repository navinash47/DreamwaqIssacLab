"""Configuration for Go1 robot in rough terrain using Isaac Lab."""

from omni.isaac.lab.assets import ArticulationCfg, AssetBaseCfg
from omni.isaac.lab.envs import ManagerBasedRLEnvCfg
from omni.isaac.lab.managers import ActionTermCfg as ActionTerm
from omni.isaac.lab.managers import CurriculumTermCfg as CurrTerm
from omni.isaac.lab.managers import ObservationTermCfg as ObsTerm
from omni.isaac.lab.managers import RewardTermCfg as RewTerm
from omni.isaac.lab.managers import SceneEntityCfg as SceneEntity
from omni.isaac.lab.managers import TerminationTermCfg as DoneTerm
from omni.isaac.lab.scene import InteractiveSceneCfg
from omni.isaac.lab.sim import SimulationCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab.utils.assets import ISAAC_NUCLEUS_DIR

import omni.isaac.lab_tasks.manager_based.locomotion.velocity.mdp as mdp
from omni.isaac.lab_tasks.manager_based.locomotion.velocity.rough_env_cfg import (
    RoughEnvCfg,
)

##
# Scene definition
##


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration of the scene."""

    # world
    world = SceneEntityCfg(stiffness=0.0, damping=1.0)

    # robot
    robot: ArticulationCfg = SceneEntityCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=SceneEntityCfg.SpawnCfg(
            pose=(0.0, 0.0, 0.5),
            rigid_props=SceneEntityCfg.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=SceneEntityCfg.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),
            joint_pos={
                ".*": 0.0,
            },
        ),
    )

    # terrain
    terrain = SceneEntityCfg(
        prim_path="{ENV_REGEX_NS}/Terrain",
        spawn=SceneEntityCfg.SpawnCfg(
            pose=(0.0, 0.0, 0.0),
        ),
    )

    # lights
    light = SceneEntityCfg(
        prim_path="/World/light",
        spawn=SceneEntityCfg.SpawnCfg(
            pose=(0.0, 0.0, 10.0),
        ),
    )


##
# Environment configuration
##


@configclass
class Go1RoughTerrainCfg(RoughEnvCfg):
    """Configuration for the Go1 robot in rough terrain."""

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.0)

    # Simulation settings
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        substeps=1,
        physics_dt=0.005,
        rendering_dt=0.05,
        disable_contact_processing=False,
    )

    # Basic settings
    decimation: int = 4
    obs_components: list[str] = [
        "proprio",
        "height_scan",
    ]
    action_components: list[str] = [
        "joint_pos",
    ]

    # Curriculum settings
    curriculum: dict[str, CurrTerm] = {
        "terrain_level": CurrTerm(
            func=mdp.terrain_levels_vel,
            schedule="linear",
            progress_scale=1.0,
            min_value=0.0,
            max_value=1.0,
        ),
        "push_robots": CurrTerm(
            func=mdp.push_robots,
            schedule="linear",
            progress_scale=1.0,
            min_value=0.0,
            max_value=1.0,
        ),
    }

    # Observation terms
    observations: dict[str, ObsTerm] = {
        "proprio": ObsTerm(
            func=mdp.proprio,
            noise=ObsTerm.NoiseCfg(
                noise_func="gaussian",
                noise_func_kwargs={
                    "mean": 0.0,
                    "std": 0.1,
                },
            ),
        ),
        "height_scan": ObsTerm(
            func=mdp.height_scan,
            params=ObsTerm.ParamsCfg(
                sensor_cfg=SceneEntityCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/base_link",
                    spawn=SceneEntityCfg.SpawnCfg(
                        pose=(0.0, 0.0, 0.0),
                    ),
                ),
                num_rays=24,
                ray_length=2.0,
                ray_hit_radius=0.02,
            ),
            noise=ObsTerm.NoiseCfg(
                noise_func="gaussian",
                noise_func_kwargs={
                    "mean": 0.0,
                    "std": 0.02,
                },
            ),
        ),
    }

    # Action terms
    actions: dict[str, ActionTerm] = {
        "joint_pos": ActionTerm(
            func=mdp.joint_pos_target,
            params=ActionTerm.ParamsCfg(
                asset_name="robot",
                joint_names=[
                    "FL_hip_joint",
                    "FL_thigh_joint", 
                    "FL_calf_joint",
                    "FR_hip_joint",
                    "FR_thigh_joint",
                    "FR_calf_joint",
                    "RL_hip_joint",
                    "RL_thigh_joint",
                    "RL_calf_joint",
                    "RR_hip_joint",
                    "RR_thigh_joint",
                    "RR_calf_joint",
                ],
                scale=1.0,
                use_default_offset=True,
            ),
        ),
    }

    # Reward terms
    rewards: dict[str, RewTerm] = {
        "tracking_lin_vel": RewTerm(
            func=mdp.tracking_lin_vel,
            weight=1.0,
            params=RewTerm.ParamsCfg(
                command_name="base_velocity",
                tracked_lin_vel=(1.0, 1.0, 0.0),
                num_commands=4,
            ),
        ),
        "tracking_ang_vel": RewTerm(
            func=mdp.tracking_ang_vel,
            weight=0.5,
            params=RewTerm.ParamsCfg(
                command_name="base_velocity",
                tracked_ang_vel=(0.0, 0.0, 1.0),
                num_commands=4,
            ),
        ),
        "lin_vel_z": RewTerm(
            func=mdp.lin_vel_z,
            weight=-2.0,
        ),
        "ang_vel_xy": RewTerm(
            func=mdp.ang_vel_xy,
            weight=-0.05,
        ),
        "orientation": RewTerm(
            func=mdp.orientation,
            weight=-0.2,
        ),
        "base_height": RewTerm(
            func=mdp.base_height,
            weight=-0.1,
            params=RewTerm.ParamsCfg(
                asset_name="robot",
                target_height=0.3,
            ),
        ),
        "action_rate": RewTerm(
            func=mdp.action_rate,
            weight=-0.01,
        ),
        "smoothness": RewTerm(
            func=mdp.smoothness,
            weight=-0.1,
        ),
        "joint_power": RewTerm(
            func=mdp.joint_power,
            weight=-0.01,
        ),
    }

    # Termination terms
    terminations: dict[str, DoneTerm] = {
        "time_out": DoneTerm(
            func=mdp.time_out,
            time_out=True,
        ),
        "base_height": DoneTerm(
            func=mdp.base_height,
            params=DoneTerm.ParamsCfg(
                asset_name="robot",
                minimum_height=0.15,
            ),
        ),
    }

    # Command generator
    commands: dict[str, CommandTerm] = {
        "base_velocity": CommandTerm(
            func=mdp.generate_velocity_commands,
            params=CommandTerm.ParamsCfg(
                asset_name="robot",
                resampling_time_range=(4.0, 4.0),
                num_commands=4,
                linear_velocity_range=(0.0, 1.0),
                angular_velocity_range=(0.0, 0.5),
            ),
        ),
    }
