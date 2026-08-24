#!/usr/bin/env python

import os
from pathlib import Path
from typing import Any, Dict, Literal, Tuple
import time
import mujoco
import numpy as np
from gymnasium import spaces
from gym_hil.mujoco_gym_env import FrankaGymEnv, GymRenderingSpec

_PANDA_HOME = np.asarray((0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4))
_CARTESIAN_BOUNDS = np.asarray([[0.2, -0.5, 0], [0.6, 0.5, 0.5]])
_SAMPLING_BOUNDS = np.asarray([[0.25, -0.25], [0.54, 0.25]])
DEFAULT_EE_STEP_SIZE = {"x": 0.025, "y": 0.025, "z": 0.025}
# DEFAULT_EE_STEP_SIZE = {"x": 0.01, "y": 0.01, "z": 0.025}

def print_green(x):
    return print("\033[92m {}\033[00m".format(x))

class PandaArrangeBoxesGymEnv(FrankaGymEnv):
    """Environment for a Panda robot picking up a cube.
    """

    def __init__(
        self,
        seed: int = 0,
        control_dt: float = 0.1,
        physics_dt: float = 0.002,
        render_spec: GymRenderingSpec = GymRenderingSpec(),  # noqa: B008
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        image_obs: bool = False,
        reward_type: str = "sparse",
        random_block_position: bool = False,
        time_penalty: float = 0.0,
        hz: int = 10,
        mujoco_gl_backend: Literal["egl", "osmesa", "glfw"] | None = None,
        fix_gripper: bool = False,
        close_gripper: bool = True,
        image_resize: dict = {"front": [128, 128, 3], "wrist": [128, 128, 3]},
        action_noise_std: float = 0.1,
        action_noise_duration: int = 0,
        front_camera: Literal["front", "front_offset"] = "front",
        wrist_camera: Literal["wrist", "wrist_offset"] = "wrist",
    ):
        if front_camera not in ("front", "front_offset"):
            raise ValueError(f"front_camera must be 'front' or 'front_offset', got {front_camera!r}")
        if wrist_camera not in ("wrist", "wrist_offset"):
            raise ValueError(f"wrist_camera must be 'wrist' or 'wrist_offset', got {wrist_camera!r}")
        self.front_camera = front_camera
        self.wrist_camera = wrist_camera
        self._wrist_camera_names = {
            "wrist": "handcam_rgb",
            "wrist_offset": "handcam_rgb_offset",
        }
        self.reward_type = reward_type
        self.time_penalty = time_penalty
        self.hz = hz
        self.random_block_position = random_block_position
        self.action_noise_std = action_noise_std
        self.action_noise_duration = action_noise_duration
        self._noise_remaining_steps = 0
        self._step_count = 0
        self._noise_schedule = []  # 预规划的干扰时间点

        # 设置 MuJoCo 渲染后端（如果需要）
        # 注意：环境变量必须在导入 mujoco 之前设置才有效
        # 如果 mujoco 已经导入，这里的设置可能不会生效
        if mujoco_gl_backend is not None:
            os.environ["MUJOCO_GL"] = mujoco_gl_backend


        super().__init__(
            seed=seed,
            control_dt=control_dt,
            physics_dt=physics_dt,
            render_spec=render_spec,
            render_mode=render_mode,
            image_obs=image_obs,
            home_position=_PANDA_HOME,
            cartesian_bounds=_CARTESIAN_BOUNDS,
            xml_path=Path(__file__).parent.parent / "assets" / "arrange_boxes_scene.xml",
            fix_gripper=fix_gripper,
            close_gripper=close_gripper,
        )

        self._front_camera_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_CAMERA, self.front_camera
        )
        self._wrist_camera_id = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_CAMERA, self._wrist_camera_names[self.wrist_camera]
        )

        # Task-specific setup
        self._block_z = self._model.geom("block1").size[2]
        
        agent_dim = self.get_robot_state().shape[0]
        agent_box = spaces.Box(-np.inf, np.inf, (agent_dim,), dtype=np.float32)
        env_box = spaces.Box(-np.inf, np.inf, (9,), dtype=np.float32)
        
        self.no_blocks = self._get_no_boxes()
        # self.block_range = 0.0
        self.block_range = 0.15
        self._reached_targets = [False] * self.no_blocks
        self.last_distances = [0.0] * self.no_blocks

        if self.image_obs:
            self.observation_space = spaces.Dict(
                {   
                    "state": spaces.Dict(
                        {
                            "agent_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32),
                        }
                    ),
                    "environment_state": spaces.Dict(
                        {
                            "block_position": spaces.Box(low=-np.inf, high=np.inf, shape=(self.no_blocks*3*2,), dtype=np.float32),
                        }
                    ),
                    "pixels": spaces.Dict(
                        {key: spaces.Box(0, 255, shape=image_resize[key], dtype=np.uint8) 
                            for key in ["front", "wrist"]}
                    ),
                }
            )
        else:
            self.observation_space = spaces.Dict(
                {
                    "state": spaces.Dict(
                        {
                            "agent_pos": spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32),
                        }
                    ),
                    "environment_state": spaces.Dict(
                        {
                            "block_position": spaces.Box(low=-np.inf, high=np.inf, shape=(self.no_blocks*3*2,), dtype=np.float32),
                        }
                    )
                }
            )

    def _get_no_boxes(self):
        # Count boxes by checking available sensors instead of joints
        # This ensures we only count boxes that have sensors defined
        sensor_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i) for i in range(self.model.nsensor)
        ]
        block_sensor_names = list(filter(lambda sensor: "block" in sensor and "_pos" in sensor, sensor_names))
        return len(block_sensor_names)
     
    def reset(self, seed=None, **kwargs) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment."""
        # Ensure gymnasium internal RNG is initialized when a seed is provided
        super().reset(seed=seed)

        mujoco.mj_resetData(self._model, self._data)

        # Reset the robot to home position
        self.reset_robot()

        positions_coords = np.linspace(-self.block_range, self.block_range, self.no_blocks)
        if self.random_block_position:
            np.random.shuffle(positions_coords)

        # Sample a new block position
        blocks = [f"block{i}" for i in range(1, self.no_blocks + 1)]
        if self.random_block_position:
            np.random.shuffle(blocks)

        for block, pos in zip(blocks, positions_coords, strict=False):
            block_x_coord = self._data.joint(block).qpos[0]
            block_coords = np.array([block_x_coord, pos])
            self._data.joint(block).qpos[:3] = (*block_coords, self._block_z)

        mujoco.mj_forward(self._model, self._data)
        self._reached_targets = [False] * self.no_blocks
        for i in range(self.no_blocks):
            self.last_distances[i] = np.linalg.norm(self._data.sensor(f"block{i+1}_pos").data - self._data.sensor(f"target{i+1}_pos").data)
        # Reset noise counter and step count
        self._noise_remaining_steps = 0
        self._step_count = 0
        # 规划干扰时间点，使其在整个episode中均匀分布
        if self.action_noise_duration > 0:
            episode_length = 150
            num_noise_periods = 1
            # 均匀分布干扰时间点
            if num_noise_periods > 0:
                interval = episode_length // (num_noise_periods + 1)
                self._noise_schedule = []
                for i in range(num_noise_periods):
                    base_time = interval * (i + 1)
                    # 添加随机偏移，但确保不超出episode范围
                    offset = np.random.randint(-interval//4, interval//4 + 1)
                    noise_time = max(1, min(episode_length - self.action_noise_duration, base_time + offset))
                    self._noise_schedule.append(noise_time)
                # 排序并去重
                self._noise_schedule = sorted(list(set(self._noise_schedule)))
            else:
                self._noise_schedule = []
        else:
            self._noise_schedule = []
        obs = self._compute_observation()

        return obs, {}

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Take a step in the environment."""
        start_time = time.time()
        # 更新步数计数器
        self._step_count += 1
        robust = False
        # Add random noise to action if enabled and in noise period
        if self.action_noise_std > 0.0 and self._noise_remaining_steps > 1:
            # 正在干扰期间
            noise = np.random.normal(0.0, self.action_noise_std, size=action.shape) * 0.3
            action = action + noise
            self._noise_remaining_steps -= 1
            robust = True
        elif self.action_noise_duration > 0 and self._noise_remaining_steps == 0:
            # 检查是否到了预规划的干扰时间点
            if self._step_count in self._noise_schedule:
                self._noise_remaining_steps = self.action_noise_duration
                noise = np.random.normal(0.0, self.action_noise_std, size=action.shape) * 0.3
                action = action + noise
                self._noise_remaining_steps -= 1
                robust = True
        # Apply the action to the robot
        self.apply_action(action)

        # Compute observation, reward and termination
        obs = self._compute_observation()
        if self.reward_type == "dense":
            subgoal_rew = self._subgoal_is_success()
            rew = self._compute_reward() + subgoal_rew
        else:
            rew = self._compute_reward()
        exceeded_bounds = self._exceed_bounds()
        success = self._is_success(obs)
        if exceeded_bounds:
            rew -= 1.0

        end_time = time.time()
        sleep_time = max(0, 1/self.hz - (end_time - start_time))
        # time.sleep(sleep_time)
        terminated = bool(success or exceeded_bounds)
        info = {"succeed": success}
        info["violation"] = exceeded_bounds
        info["robust"] = robust
        # print(f"rew:{rew} terminated:{terminated} succeed:{success} violation:{exceeded_bounds}")
        return obs, rew, terminated, False, info

    def _exceed_bounds(self) -> bool:
        # Check if any block is outside bounds (same bounds for all blocks)
        block_sensors, _ = self._get_sensors()
        block_xy = np.asarray([sensor.data[:2] for sensor in block_sensors])
        low_xy = _SAMPLING_BOUNDS[0]
        high_xy = _SAMPLING_BOUNDS[1]
        exceeded_bounds = bool(np.any(block_xy < low_xy) or np.any(block_xy > high_xy))
        return exceeded_bounds

    def _compute_observation(self) -> dict:
        """Compute the current observation."""
        # Create the dictionary structure that matches our observation space
        observation = {}

        # Get robot state
        # robot_state = self.get_robot_state().astype(np.float32)
        tcp_pos = self._data.sensor("2f85/pinch_pos").data.astype(np.float32)
        tcp_pos = np.repeat(tcp_pos, 2)

        block_sensors, target_sensors = self._get_sensors()

        block_pos = np.array([block.data for block in block_sensors]).flatten()
        block_pos = np.repeat(block_pos, 2)
        if self.image_obs:
            # Image observations
            front_view, wrist_view = self.render()
            observation = {
                "pixels": {"front": front_view, "wrist": wrist_view},
                "state": {
                    "agent_pos": tcp_pos,
                },
                "environment_state": {
                    "block_position": block_pos,
                },
            }
        else:
            # State-only observations
            observation = {
                "state": {
                    "agent_pos": tcp_pos,
                },
                "environment_state": {
                    "block_position": block_pos,
                },
            }

        return observation

    def render(self):
        """Render front (or front_offset) and wrist (or wrist_offset) camera views."""
        self._viewer.update_scene(self.data, camera=self._front_camera_id)
        front_view = self._viewer.render()
        self._viewer.update_scene(self.data, camera=self._wrist_camera_id)
        wrist_view = self._viewer.render()
        return front_view, wrist_view

    def _get_sensors(self) -> Tuple[list, list]:
        """Retrieve block and target positions."""
        return (
            [self._data.sensor(f"block{i}_pos") for i in range(1, self.no_blocks + 1)],
            [self._data.sensor(f"target{i}_pos") for i in range(1, self.no_blocks + 1)],
        )

    def _compute_reward(self) -> float:
        """Compute the current reward based on block-target distances."""
        block_sensors, target_sensors = self._get_sensors()
        block_xy = np.asarray([sensor.data[:2] for sensor in block_sensors])
        high_xy = _SAMPLING_BOUNDS[1]

        if self.reward_type == "dense":
            reward = 0.0
            for i in range(self.no_blocks):
                d_bt = np.linalg.norm(block_sensors[i].data - target_sensors[i].data)
                if d_bt < 0.04:
                    d_bt = 0.0
                    reward -= (d_bt - self.last_distances[i]) * 10.0
                else:
                    reward -= (d_bt - self.last_distances[i]) * 100.0
                self.last_distances[i] = d_bt
            if reward == 0.0:
                reward = -0.1
            return reward 

        else:
            distances = [
                np.linalg.norm(block.data - target.data)
                for block, target in zip(block_sensors, target_sensors, strict=False)
            ]
            reward = self.time_penalty
            for i, d in enumerate(distances):
                if self._reached_targets[i]:
                    # Block was at target, check if it moved away
                    if d >= 0.04:
                        reward -= 10.0
                        self._reached_targets[i] = False
                    elif block_xy[i, 0] > high_xy[0]:
                        reward -= 10.0
                        self._reached_targets[i] = False
                else:
                    # Block not at target yet, check if it reaches target
                    if d < 0.04:
                        reward += 10.0
                        self._reached_targets[i] = True
            return reward

    def _is_success(self, obs: dict) -> bool:
        """Check if the task is successfully completed."""
        block_sensors, target_sensors = self._get_sensors()
        distances = [
            np.linalg.norm(block.data - target.data)
            for block, target in zip(block_sensors, target_sensors, strict=False)
        ]

        return all(dist < 0.04 for dist in distances)

    def _subgoal_is_success(self) -> bool:
        """Check if the subgoal is successfully completed."""
        block_sensors, target_sensors = self._get_sensors()
        tcp_pos = self._data.sensor("2f85/pinch_pos").data
        gripper_pose = self.get_gripper_pose()
        distances = [
            np.linalg.norm(block.data - target.data)
            for block, target in zip(block_sensors, target_sensors, strict=False)
        ]
        subgoal_reward = 0.0
        for i in range(self.no_blocks):
            if not self._reached_targets[i]:
                if distances[i] < 0.04:
                    subgoal_reward += 5.0
                    self._reached_targets[i] = True
                    continue
            if self._reached_targets[i]:
                if distances[i] >= 0.04:
                    self._reached_targets[i] = False
                    subgoal_reward -= 5.0
                    continue
        return subgoal_reward

    def clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        tcp_pos = pose[:3]
        tcp_pos = np.clip(tcp_pos,[0.2, -0.3, 0], [0.6, 0.3, 0.3])
        pose[:3] = tcp_pos
        return pose