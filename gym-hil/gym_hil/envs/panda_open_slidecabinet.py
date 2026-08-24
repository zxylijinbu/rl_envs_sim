#!/usr/bin/env python

import os
from pathlib import Path
from typing import Any, Dict, Literal, Tuple
import time
import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.spaces import Dict as SpacesDict, Box

from gym_hil.mujoco_gym_env import FrankaGymEnv, GymRenderingSpec

_PANDA_HOME = np.asarray((0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4))
_CARTESIAN_BOUNDS = np.asarray([[0.2, -0.5, 0], [0.6, 0.5, 0.5]])
DEFAULT_EE_STEP_SIZE = {"x": 0.025, "y": 0.025, "z": 0.025}

class PandaOpenSlideCabinetGymEnv(FrankaGymEnv):
    """Environment for a Panda robot opening a slide cabinet.
    
    可用的渲染后端：
    - "egl": 适用于 headless 服务器（需要 GPU 支持）
    - "osmesa": 软件渲染，适用于无 GPU 的 headless 环境
    - "glfw": 需要图形显示（默认）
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
        time_penalty: float = 0.0,
        hz: int = 10,
        headless: bool = False,
        mujoco_gl_backend: Literal["egl", "osmesa", "glfw"] | None = None,
        image_resize: dict = {"front": [128, 128, 3], "wrist": [128, 128, 3]},
        initial_door_range: Tuple[float, float] | None = None,
        randomize_cabinet_yaw: bool = False,
        cabinet_yaw_range_deg: float = 20.0,
        action_noise_std: float = 0.1,
        action_noise_duration: int = 0,
    ):
        self.reward_type = reward_type
        self.time_penalty = time_penalty
        self.hz = hz
        self.action_noise_std = action_noise_std
        self.action_noise_duration = action_noise_duration
        self._noise_remaining_steps = 0
        self._step_count = 0
        self._noise_schedule = []  # 预规划的干扰时间点
        self._has_touched_cabinet = False  # 标记是否已经触碰到柜子
        self._noise_type = None  # 干扰类型：'random' 或 'up_left'
        self._up_left_steps = 0  # 向上左走的剩余步数
        self._up_left_duration = 0  # 向上左走的总步数
        
        # 初始门位置的随机范围
        # 如果为 None，则门始终从完全关闭状态开始（0.0）
        # 如果指定了范围，例如 (0.0, 0.1)，则门会随机打开到该范围内的某个位置
        # Hydra 等配置有时会传入字符串 "None"，不能解包成 (min, max)
        if initial_door_range is None or isinstance(initial_door_range, str):
            self.initial_door_range = None
        else:
            try:
                _lo, _hi = initial_door_range
                self.initial_door_range = (float(_lo), float(_hi))
            except (TypeError, ValueError):
                self.initial_door_range = None
        

        # 设置 MuJoCo 渲染后端（如果需要）
        # 注意：环境变量必须在导入 mujoco 之前设置才有效
        # 如果 mujoco 已经导入，这里的设置可能不会生效
        if mujoco_gl_backend is not None:
            os.environ["MUJOCO_GL"] = mujoco_gl_backend
        elif headless:
            # 如果启用 headless 模式，默认使用 egl（如果未设置）
            if "MUJOCO_GL" not in os.environ:
                os.environ["MUJOCO_GL"] = "egl"
                import warnings
                warnings.warn(
                    "headless=True 已设置，但 MUJOCO_GL 环境变量在导入 mujoco 之前未设置。"
                    "建议在导入此模块之前设置 os.environ['MUJOCO_GL'] = 'egl' 或 'osmesa'。"
                )

        super().__init__(
            seed=seed,
            control_dt=control_dt,
            physics_dt=physics_dt,
            render_spec=render_spec,
            render_mode=render_mode,
            image_obs=image_obs,
            home_position=_PANDA_HOME,
            cartesian_bounds=_CARTESIAN_BOUNDS,
            xml_path=Path(__file__).parent.parent / "assets" / "slide_cabinet_scene.xml",
        )

        # Task-specific setup for opening slide cabinet
        # Track door opening progress
        self._door_open_threshold = 0.025  # meters, threshold to consider door open
        self._target_door_distance = 0.15  # meters, target opening distance for success
        self.last_distance = 0.0
        
        # Setup observation space properly to match what _compute_observation returns
        # Observation space design:
        #   - "agent_pos": agent (robot) configuration as a single Box
        #   - "environment_state": door state (sliding door position)
        #   - "pixels": (optional) dict of camera views if image observations are enabled

        agent_dim = self.get_robot_state().shape[0]
        # agent_box = spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32)
        # Environment state: [door_position] (sliding distance)
        env_box = spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)

        if self.image_obs:
            self.observation_space = SpacesDict(
                {   
                    "state": SpacesDict(
                        {
                            "agent_pos": Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32),
                        }
                    ),
                    "environment_state": SpacesDict(
                        {
                            "door_position": Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
                        }
                    ),
                    "pixels": SpacesDict(
                        {key: Box(0, 255, shape=image_resize[key], dtype=np.uint8) 
                            for key in ["front", "wrist"]}
                    ),
                }
            )
        else:
            self.observation_space = SpacesDict(
                {
                    "state": SpacesDict(
                        {
                            "agent_pos": Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32),
                        }
                    ),
                    "environment_state": SpacesDict(
                        {
                            "door_position": Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
                        }
                    )
                }
            )
        
        jnt = self._model.joint("cabinet_yaw")
        lo, hi = self._model.jnt_range[jnt.id]
        self.randomize_cabinet_yaw = randomize_cabinet_yaw
        self._cabinet_yaw_range_rad = float(np.deg2rad(abs(cabinet_yaw_range_deg)))
        self._cabinet_yaw_range_rad = min(self._cabinet_yaw_range_rad, abs(float(hi)), abs(float(-lo)))
        self._cabinet_yaw = - self._cabinet_yaw_range_rad
        # 5个等级，每个等级间隔为 2 * self._cabinet_yaw_range_rad / 5
        self._cabinet_yaw_delta = 2 * self._cabinet_yaw_range_rad / 6

    def get_cabinet_door_state(self) -> float:
        """获取 slidecabinet 门的状态。
        
        Returns:
            float: 滑动门的位置（米），范围 [0, 0.22]（0 为完全关闭，0.22 为完全打开）
        """
        door_position = self._data.sensor("slidedoor_joint").data[0]
        return float(door_position)
    
    def check_robot_cabinet_contact(self) -> bool:
        """检查机械臂是否与柜子发生碰撞。
        
        Returns:
            bool: 如果机械臂与柜子有接触，返回 True
        """
        # 获取所有机械臂相关的几何体 ID
        # 机械臂的碰撞几何体属于 group 3
        robot_geom_ids = []
        cabinet_geom_ids = []
        
        for i in range(self._model.ngeom):
            geom_group = self._model.geom(i).group
            
            # 机械臂的碰撞几何体在 group 3
            if geom_group == 3:
                robot_geom_ids.append(i)
            # 柜子的碰撞几何体在 group 4
            elif geom_group == 4:
                cabinet_geom_ids.append(i)
        
        # 检查是否有接触发生在机械臂和柜子之间
        for contact_idx in range(self._data.ncon):
            contact = self._data.contact[contact_idx]
            geom1_id = contact.geom1
            geom2_id = contact.geom2
            
            # 检查是否一个是机械臂的几何体，一个是柜子的几何体
            if (geom1_id in robot_geom_ids and geom2_id in cabinet_geom_ids) or \
               (geom1_id in cabinet_geom_ids and geom2_id in robot_geom_ids):
                return True
        
        return False

     
    def reset(self, seed=None, **kwargs) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment."""
        # Ensure gymnasium internal RNG is initialized when a seed is provided
        super().reset(seed=seed)

        mujoco.mj_resetData(self._model, self._data)

        # Reset the robot to home position
        self.reset_robot()
        self.last_distance = 0.0

        # Reset noise counter and step count
        self._noise_remaining_steps = 0
        self._step_count = 0
        self._has_touched_cabinet = False  # 重置碰撞标志
        self._up_left_steps = 0  # 重置向上左走步数
        
        # 随机选择干扰类型：50% 随机干扰，50% 向上左走干扰
        # self._noise_type = 'up_left'
        self._noise_type = 'random' if self.random_state.random() < 0.5 else 'up_left'
        
        # 规划干扰时间点，使其在整个episode中均匀分布
        if self.action_noise_duration > 0:
            episode_length = 20
            # noise_ratio = 0.3  
            # total_noise_steps = int(episode_length * noise_ratio)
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

        # Reset cabinet door position
        # 如果指定了 initial_door_range，则随机设置门的位置
        if self.initial_door_range is not None:
            # 从指定范围内随机选择一个初始门位置
            door_min, door_max = self.initial_door_range
            initial_door_position = self.random_state.uniform(door_min, door_max)
            # 确保门位置在有效范围内 [0, 0.22]
            initial_door_position = np.clip(initial_door_position, 0.0, 0.22)
            self._data.joint("slidedoor_joint").qpos[0] = initial_door_position
        else:
            # 默认行为：门从完全关闭状态开始
            self._data.joint("slidedoor_joint").qpos[0] = 0.0

        jnt = self._model.joint("cabinet_yaw")
        lo, hi = self._model.jnt_range[jnt.id]
        if self.randomize_cabinet_yaw:
            self._cabinet_yaw += self._cabinet_yaw_delta
            if self._cabinet_yaw > self._cabinet_yaw_range_rad:
                self._cabinet_yaw = - self._cabinet_yaw_range_rad
            # r = min(self._cabinet_yaw_range_rad, float(hi), float(-lo))
            # dyaw = self.random_state.uniform(-r, r)
            dyaw = self._cabinet_yaw
            dyaw = float(np.clip(dyaw, lo, hi))
            self._data.joint("cabinet_yaw").qpos[0] = dyaw
        else:
            self._data.joint("cabinet_yaw").qpos[0] = 0.0

        mujoco.mj_forward(self._model, self._data)
        obs = self._compute_observation()

        return obs, {}

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Take a step in the environment."""
        start_time = time.time()
        # 更新步数计数器
        self._step_count += 1
        robust = False
        # 检查机械臂是否触碰到柜子（检查当前状态，用于决定是否在当前动作上添加干扰）
        if not self._has_touched_cabinet:
            self._has_touched_cabinet = self.check_robot_cabinet_contact()
            # print(f"--------------------------------has touched cabinet: {self._has_touched_cabinet}--------------------------------")
            # 如果刚触碰到柜子，根据干扰类型初始化干扰
            if self._has_touched_cabinet:
                if self._noise_type == 'random':
                    # 随机干扰模式：触碰到柜子后立即开始随机干扰
                    if self.action_noise_duration > 0:
                        self._noise_remaining_steps = self.action_noise_duration
                elif self._noise_type == 'up_left':
                    # 向上左走干扰模式：随机生成向上左走的步数
                    if self.action_noise_duration > 0:
                        self._up_left_duration = self.action_noise_duration
                        # self._up_left_duration = self.random_state.randint(1, self.action_noise_duration + 1)
                        self._up_left_steps = self._up_left_duration
        
        # 根据干扰类型添加不同的干扰（仅在触碰到柜子后）
        if self._has_touched_cabinet:
            if self._noise_type == 'random':
                # 随机干扰模式：添加随机噪声
                if self.action_noise_std > 0.0 and self._noise_remaining_steps > 0:
                    # 正在干扰期间
                    noise = np.random.normal(0.0, self.action_noise_std, size=action.shape) * 0.3
                    action = action + noise
                    self._noise_remaining_steps -= 1
                    robust = True
                    # print(f"--------------------------------add random noise, remaining steps: {self._noise_remaining_steps}--------------------------------")
            
            elif self._noise_type == 'up_left':
                # 向上左走干扰模式：触碰到柜子后，在一定随机步数内向上左走
                if self._up_left_steps > 0:
                    # 修改动作为向上左走
                    # action格式: [x, y, z, rx, ry, rz, grasp_command]
                    # z: 向上（正值），y: 向左（负值，假设y轴正方向是右）
                    action[2] = 0.01  # 向上
                    action[1] = -0.01  # 向左
                    action[0] = 0.0  # x方向保持
                    # 旋转和抓取保持不变
                    self._up_left_steps -= 1
                    robust = True
                    # print(f"--------------------------------add up_left noise, remaining steps: {self._up_left_steps}--------------------------------")

        # Apply the action to the robot
        self.apply_action(action)

        # Compute observation, reward and termination
        obs = self._compute_observation()
        rew = self._compute_reward()
        success = self._is_success(obs)

        # if success:
        #     rew += 50.0

        end_time = time.time()
        sleep_time = max(0, 1/self.hz - (end_time - start_time))
        # time.sleep(sleep_time)
        is_flyaway, _ = self.check_collision_flyaway()
        if is_flyaway:
            rew -= 1.0
        # terminated = bool(success)
        terminated = bool(success or is_flyaway)
        info = {"violation": is_flyaway}
        info["succeed"] = success and not is_flyaway
        info["robust"] = robust
        # info["succeed"] = success

        # print(f"rew:{rew} terminated:{terminated} succeed:{success} violation:{is_flyaway}")
        return obs, rew, terminated, False, info

    def _compute_observation(self) -> dict:
        """Compute the current observation."""
        # Create the dictionary structure that matches our observation space
        observation = {}

        
        tcp_pos = self._data.sensor("2f85/pinch_pos").data.astype(np.float32)
        tcp_quat = self._data.sensor("2f85/pinch_quat").data.astype(np.float32)
        gripper_pose = self.get_gripper_pose().astype(np.float32) / 255.0
        robot_state = np.concatenate([tcp_pos, tcp_quat, gripper_pose])

        # Get door state
        door_position = self.get_cabinet_door_state()
        door_state = np.array([door_position], dtype=np.float32)
        door_state = np.repeat(door_state, 3)
        if self.image_obs:
            front_view, wrist_view = self.render()
            observation = {
                "pixels": {"front": front_view, "wrist": wrist_view},
                "state": {
                    "agent_pos": robot_state,
                },
                "environment_state": {
                    "door_position": door_state,
                },
            }
        else:
            # State-only observations
            observation = {
                "state": {
                    "agent_pos": robot_state,
                },
                "environment_state": {
                    "door_position": door_state,
                },
            }

        return observation

    def _compute_reward(self) -> float:
        """Compute the current reward based on door opening progress.
        
        MuJoCo automatically handles coordinate transformations, so site positions
        are correctly computed in world coordinates.
        """
        door_position = self.get_cabinet_door_state()
        
        if self.reward_type == "dense":
            tcp_pos = self._data.sensor("2f85/pinch_pos").data
            
            # Get door handle position (site)
            # Note: slide_site position is automatically transformed to world coordinates
            # by MuJoCo, accounting for the cabinet's -45 degree rotation
            door_site = self._data.site("slide_site").xpos
            # Distance to door handle
            dist_to_handle = np.linalg.norm(tcp_pos - door_site)

            # print(f"dist_to_handle:{dist_to_handle}")

            # Dense reward: encourage reaching handle and opening door
            # Stage 1: gripper -> door handle
            gripper_to_handle_reward = 0.3 * np.exp(-5.0 * dist_to_handle)
            
            # Stage 2: door opening progress
            # Normalize door position to [0, 1] where 0.22 is max opening
            door_opening_reward = 0.7 * (door_position / 0.22)
            # print("door_position:", door_position)
            reward = gripper_to_handle_reward + door_opening_reward
            return reward

        else:
            # Sparse reward: +10 when door opens beyond threshold
            reward = self.time_penalty
            is_flyaway, _ = self.check_collision_flyaway()
            if door_position > self._target_door_distance and not is_flyaway:
                reward = 10.0
            return reward

    def _is_success(self, obs: dict) -> bool:
        """Check if the task is successfully completed (door is opened)."""
        door_position = self.get_cabinet_door_state()
        
        # Success if door is opened beyond the target distance
        return door_position >= self._target_door_distance

    def clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        return pose