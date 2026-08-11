#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import sys
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gym_hil.mujoco_gym_env import MAX_GRIPPER_COMMAND
import copy

# DEFAULT_EE_STEP_SIZE = {"x": 0.01, "y": 0.01, "z": 0.025}
# DEFAULT_EE_STEP_SIZE = {"x": 0.025, "y": 0.025, "z": 0.025}
has_orientation_control = False

def print_green(x):
    return print("\033[92m {}\033[00m".format(x))

class GripperPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=-0.05):
        super().__init__(env)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = self.unwrapped.get_gripper_pose() / MAX_GRIPPER_COMMAND
        return obs, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        info["discrete_penalty"] = 0.0
        if (action[-1] < -0.5 and self.last_gripper_pos > 0.9) or (
            action[-1] > 0.5 and self.last_gripper_pos < 0.1
        ):
            info["discrete_penalty"] = self.penalty

        self.last_gripper_pos = self.unwrapped.get_gripper_pose() / MAX_GRIPPER_COMMAND
        return observation, reward, terminated, truncated, info

class FlexEnvZPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=-0.05):
        super().__init__(env)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_z_pos = 0
        return obs, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        info["discrete_penalty"] = 0.0
        if (action[2] < 0.5 and self.last_z_pos == 1.0) or (
            action[2] > 0.5 and self.last_z_pos == 0.0
        ):
            info["discrete_penalty"] = self.penalty
        self.last_z_pos = action[2]
        return observation, reward, terminated, truncated, info



class EEActionWrapper(gym.ActionWrapper):
    def __init__(self, env, ee_action_step_size):
        super().__init__(env)
        self.ee_action_step_size = ee_action_step_size

        self._ee_step_size = np.array(
            [
                ee_action_step_size["x"],
                ee_action_step_size["y"],
                ee_action_step_size["z"],
            ]
        )

        # Initialize action space bounds for the non-gripper case
        action_space_bounds_min = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 0.0])
        action_space_bounds_max = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

        ee_action_space = gym.spaces.Box(
            low=action_space_bounds_min,
            high=action_space_bounds_max,
            shape=(7,),
            dtype=np.float32,
        )
        self.action_space = ee_action_space

    def action(self, action):
        """
        Mujoco env is expecting a 7D action space
        [x, y, z, rx, ry, rz, gripper_open]
        For the moment we only control the x, y, z, gripper
        """

        # action between -1 and 1, scale to step_size
        action_xyz = action[:3] * self._ee_step_size
        actions_orn = action[3:6] * 0.08

        # NOTE: Normalize gripper action from [0, 1] -> [-1, 1]
        if action[-1] == 0:
            gripper_open_command = [-1.0]
        elif action[-1] == 1:
            gripper_open_command = [1.0]
        else:
            raise ValueError(f"Invalid gripper command: {action[-1]}")

        action = np.concatenate([action_xyz, actions_orn, gripper_open_command])
        return action
    


class InputsControlWrapper(gym.Wrapper):
    """
    Wrapper that allows controlling a gym environment with a gamepad.

    This wrapper intercepts the step method and allows human input via gamepad
    to override the agent's actions when desired.
    """

    def __init__(
        self,
        env,
        use_inputs_control,
        x_step_size=1.0,
        y_step_size=1.0,
        z_step_size=1.0,
        max_intervention_steps_per_episode=1000,
        use_gripper=False,
        auto_reset=False,
        input_threshold=0.001,
        use_gamepad=True,
        controller_config_path=None,
        use_expert_control=False,
        max_intervention_length_per_episode=1000,
    ):
        """
        Initialize the inputs controller wrapper.

        Args:
            env: The environment to wrap
            x_step_size: Base movement step size for X axis in meters
            y_step_size: Base movement step size for Y axis in meters
            z_step_size: Base movement step size for Z axis in meters
            use_gripper: Whether to use gripper control
            auto_reset: Whether to auto reset the environment when episode ends
            input_threshold: Minimum movement delta to consider as active input
            use_gamepad: Whether to use gamepad or keyboard control
            controller_config_path: Path to the controller configuration JSON file
        """
        super().__init__(env)
        self.use_expert_control = use_expert_control
        self.use_inputs_control = use_inputs_control
        self.use_gripper = use_gripper
        self.max_intervention_steps_per_episode = max_intervention_steps_per_episode
        self.prev_intervention = False
        self.current_intervention_length = 0
        self.max_intervention_length_per_episode = max_intervention_length_per_episode


        # if self.use_expert_control:
        #     assert use_inputs_control == True , "use_inputs_control must be True when use_expert_control is True"

        if self.use_inputs_control:
            from gym_hil.wrappers.intervention_utils import (
                GamepadController,
                GamepadControllerHID,
                KeyboardController,
            )

            # use HidApi for macos
            if use_gamepad:
                if sys.platform == "darwin":
                    self.controller = GamepadControllerHID(
                        x_step_size=x_step_size,
                        y_step_size=y_step_size,
                        z_step_size=z_step_size,
                    )
                else:
                    self.controller = GamepadController(
                        x_step_size=x_step_size,
                        y_step_size=y_step_size,
                        z_step_size=z_step_size,
                        config_path=controller_config_path,
                    )
            else:
                self.controller = KeyboardController(
                    x_step_size=x_step_size,
                    y_step_size=y_step_size,
                    z_step_size=z_step_size,
                )

            self.input_threshold = input_threshold
            self.controller.start()
            self.intervention_steps = 0
            self.auto_reset = auto_reset



    def get_gamepad_action(self):
        """
        Get the current action from the gamepad if any input is active.

        Returns:
            Tuple of (is_active, action, terminate_episode, success)
        """
        # Update the controller to get fresh inputs
        self.controller.update()

        # Get movement deltas from the controller
        delta_x, delta_y, delta_z = self.controller.get_deltas()
        delta_rx, delta_ry, delta_rz = self.controller.get_delta_orn()

        intervention_is_active = self.controller.should_intervene()
        disturbance_is_active = self.controller.should_disturb()
        # Create action from gamepad input
        # gamepad_action = np.array([delta_x, delta_y, delta_z], dtype=np.float32)
        gamepad_action = np.array([delta_x, delta_y, delta_z, delta_rx, delta_ry, delta_rz], dtype=np.float32)

        if self.use_gripper:
            gripper_command = self.controller.gripper_command()
            if gripper_command == "open":
                gamepad_action = np.concatenate([gamepad_action, [1.0]])
            elif gripper_command == "close":
                gamepad_action = np.concatenate([gamepad_action, [0.0]])
            else:
                raise ValueError(f"Invalid gripper command: {gripper_command}")


        # Check episode ending buttons
        # We'll rely on controller.get_episode_end_status() which returns "success", "failure", or None
        episode_end_status = self.controller.get_episode_end_status()
        terminate_episode = episode_end_status is not None
        success = episode_end_status == "success"
        rerecord_episode = episode_end_status == "rerecord_episode"


        return (
            intervention_is_active,
            disturbance_is_active,
            gamepad_action,
            terminate_episode,
            success,
            rerecord_episode,
        )

    def step(self, action):
        """
        Step the environment, using gamepad input to override actions when active or standard action.

        cfg.
            action: Original action from agent

        Returns:
            observation, reward, terminated, truncated, info
        """
        global has_orientation_control
        has_orientation_control = action.shape[0] >= 6
        is_intervention = False
        is_disturbance = False

        # standard original action
        action_xyz = action[:3]
        if self.use_gripper:
            action_gripper = [action[-1]]
        else:
            action_gripper = [1.0]

        if not has_orientation_control :
            # no orientation control in action
            actions_orn = np.zeros(3)
        else:
            actions_orn = action[3:6]

        action = np.concatenate([action_xyz, actions_orn, action_gripper], axis=-1)

        # intervention action
        if self.use_inputs_control:
            # Get gamepad state and action
            (
                gamepad_is_intervention,
                is_disturbance,
                gamepad_action,
                terminate_episode,
                _success,
                rerecord_episode,
            ) = self.get_gamepad_action()
            
            is_intervention = gamepad_is_intervention
            

            if gamepad_is_intervention:
                if not self.prev_intervention:
                    self.intervention_steps += 1
                
                if self.intervention_steps > self.max_intervention_steps_per_episode:
                    is_intervention = False
                    if not self.prev_intervention:
                        print(f"Intervention steps exceeded max intervention steps per episode: {self.max_intervention_steps_per_episode}")
            if is_intervention:
                self.current_intervention_length += 1
            else:
                self.current_intervention_length = 0
            if self.current_intervention_length > self.max_intervention_length_per_episode:
                is_intervention = False
                if not self.prev_intervention:
                    print(f"Intervention length exceeded max intervention length per episode: {self.max_intervention_length_per_episode}")
            self.prev_intervention = gamepad_is_intervention
            if (is_intervention or is_disturbance):
                
                action = gamepad_action
                if not self.use_expert_control:
                    # revert gamepad_action to original action space
                    teleop_action = action[:3]
                    if has_orientation_control:
                        teleop_action = np.concatenate([teleop_action, action[3:6]])
                    if self.use_gripper:
                        teleop_action = np.concatenate([teleop_action, [action[-1]]])
                    time.sleep(0.1)
        
        # Step the environment
        if self.use_expert_control:
            obs, reward, terminated, truncated, info = self.env.step(action, is_intervention=is_intervention)
            if "is_intervention" in info:
                is_intervention = info["is_intervention"]
        else:
            obs, reward, terminated, truncated, info = self.env.step(action)
            
        terminated = terminated or truncated

        info['intervention_steps'] = 0
        if self.use_inputs_control:
            info["is_intervention"] = is_intervention
            info["is_disturbance"] = is_disturbance
            info["rerecord_episode"] = rerecord_episode
            info['intervention_steps'] = min(self.intervention_steps, self.max_intervention_steps_per_episode)

        if not self.use_expert_control and is_intervention:
            info["intervene_action"] = teleop_action
            info["executed_action"] = teleop_action


        # If episode ended, reset the state
        if terminated or truncated:
            # Auto reset if configured
            if self.use_inputs_control:
                if self.auto_reset:
                    obs, reset_info = self.reset()
                    info.update(reset_info)
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        """Reset the environment."""
        if self.use_inputs_control:
            self.controller.reset()
        self.intervention_steps = 0
        self.current_intervention_length = 0
        self.prev_intervention = False
        return self.env.reset(**kwargs)

    def close(self):
        """Clean up resources when environment closes."""
        # Stop the controller
        if hasattr(self, "controller"):
            self.controller.stop()

        # Call the parent close method
        return self.env.close()


class ExpertControlWrapper(gym.Wrapper):
    def __init__(self, env, expert_cfg, use_gripper, intervention_signal_source="q_preds", max_step=12000, deterministic_eval=False, intervention_steps=1):
        super().__init__(env)
        self.last_obs = None
        self.use_gripper = use_gripper
        self.device = torch.device(expert_cfg["device"])
        self.intervention_signal_source = intervention_signal_source
        self.max_step = max_step
        self.deterministic_eval = deterministic_eval
        # Once intervention actually starts, hold it for this many consecutive steps.
        self.intervention_steps = int(intervention_steps)
        # ==================== create intervention action policy ====================
        from lerobot.policies.factory import make_policy
        import torch.nn as nn
        import os
        from safetensors.torch import load_file
        import logging
        import copy


        expert_policy = None

        expert_load_path = expert_cfg["expert_cfg"]["load_path"]
        if expert_load_path is not None:
            expert_policy = make_policy(
                cfg=expert_cfg["expert_model_cfg"],
                env_cfg=expert_cfg["env_cfg"],
            )
            try:
                # Find the subdirectory containing model.safetensors
                subdirs = [d for d in os.listdir(expert_load_path) 
                        if os.path.isdir(os.path.join(expert_load_path, d))]
                if len(subdirs) == 1:
                    model_path = os.path.join(expert_cfg["expert_cfg"]["load_path"], subdirs[0], "model.safetensors")
                else:
                    raise ValueError(f"Multiple subdirectories found in {expert_load_path}")
                
                state_dict = load_file(model_path)
                expert_policy.load_state_dict(state_dict, strict=False)
                expert_policy.encoder_actor = expert_policy.actor.encoder
                if hasattr(expert_policy, "discrete_actor"):
                    expert_policy.discrete_actor.encoder = expert_policy.actor.encoder
                if hasattr(expert_policy, "critic_ensemble"):
                    expert_policy.encoder_critic = expert_policy.critic_ensemble._orig_mod.encoder
            except Exception as e:
                logging.error(f"Error loading expert policy: {e}")
                import traceback
                traceback.print_exc()
                exit(-1)
            expert_policy = expert_policy.eval()
            assert isinstance(expert_policy, nn.Module)
        
        self.expert_policy = expert_policy
       
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = obs
        return obs, info
    
    def _make_policy_obs(self, obs: dict, device: torch.device) -> dict:
        # 先将numpy数组转换为Tensor，再调整维度顺序
        policy_obs = {}
        for key in obs.keys():
            if key == "state" or key == "environment_state":
                lerobot_key = f"observation.{key}"
                policy_obs[lerobot_key] = torch.from_numpy(obs[key]).float().unsqueeze(0).to(device)
            else:
                lerobot_key = f"observation.images.{key}"
                policy_obs[lerobot_key] = torch.from_numpy(obs[key]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.
        
        return policy_obs


    def step(self, action, is_intervention=False):

        if self.expert_policy is not None:
            policy_obs = self._make_policy_obs(self.last_obs, self.device)
            if self.deterministic_eval:
                expert_action, _ = self.expert_policy.eval_action(batch=policy_obs)
            else:
                expert_action, _ = self.expert_policy.select_action(batch=policy_obs)
            
            expert_action = expert_action.squeeze(0).cpu().detach().numpy()

            
            if self.intervention_signal_source == "random":
                is_intervention = np.random.rand() < 0.5
                print(f"random intervention: {is_intervention}")
            elif self.intervention_signal_source == "human":
                pass
            else:
                raise ValueError(f"Invalid intervention signal source: {self.intervention_signal_source}")

            if is_intervention:
                print_green(f"------------------------is_intervention: {is_intervention}------------------------")
                if self.use_gripper:
                    continous_action_dim = expert_action.shape[0] - 1
                    action[0:continous_action_dim] = expert_action[0:continous_action_dim]
                    action[-1] = expert_action[-1]
                else:
                    action[0:expert_action.shape[0]] =  expert_action


        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_obs = obs

        info["is_intervention"] = is_intervention
        if is_intervention:
            info["intervene_action"] = expert_action
            if self.use_gripper:
                continous_action_dim = expert_action.shape[0] - 1
                info["executed_action"] = np.concatenate([action[:continous_action_dim], [action[-1]]])
            else:
                info["executed_action"] = action[:expert_action.shape[0]]
        

        return obs, reward, terminated, truncated, info

class ResetDelayWrapper(gym.Wrapper):
    """
    Wrapper that adds a time delay when resetting the environment.

    This can be useful for adding a pause between episodes to allow for human observation.
    """

    def __init__(self, env, delay_seconds=1.0):
        """
        Initialize the time delay reset wrapper.

        Args:
            env: The environment to wrap
            delay_seconds: The number of seconds to delay during reset
        """
        super().__init__(env)
        self.delay_seconds = delay_seconds

    def reset(self, **kwargs):
        """Reset the environment with a time delay."""
        # Add the time delay
        logging.info(f"Reset delay of {self.delay_seconds} seconds")
        time.sleep(self.delay_seconds)

        # Call the parent reset method
        return self.env.reset(**kwargs)


from gymnasium.spaces import flatten_space, flatten
from collections import OrderedDict

class SERLObsWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.proprio_keys = list(env.observation_space.spaces["state"].spaces.keys())
        if "environment_state" in env.observation_space.spaces:
            self.environment_state_keys = list(env.observation_space.spaces["environment_state"].spaces.keys())
        else:
            self.environment_state_keys = None

        self.proprio_space = gym.spaces.Dict(
            OrderedDict((key, env.observation_space.spaces["state"].spaces[key]) for key in self.proprio_keys)
        )
        if self.environment_state_keys is not None:
            self.environment_state_space = gym.spaces.Dict(
                OrderedDict((key, env.observation_space.spaces["environment_state"].spaces[key]) for key in self.environment_state_keys)
            )
        else:
            self.environment_state_space = None

        if self.environment_state_keys is not None:
            self.observation_space = gym.spaces.Dict(
                {
                    "state": flatten_space(self.proprio_space),
                    "environment_state": flatten_space(self.environment_state_space),
                    **(env.observation_space.spaces["pixels"].spaces if "pixels" in env.observation_space.spaces else {}),
                }
            )
        else:
            self.observation_space = gym.spaces.Dict(
                {
                    "state": flatten_space(self.proprio_space),
                    **(env.observation_space.spaces["pixels"].spaces if "pixels" in env.observation_space.spaces else {}),
                }
            )
        

    def observation(self, obs):
        if self.environment_state_keys is not None:
            obs = {
                "state": flatten(
                    self.proprio_space,
                    OrderedDict((key, obs["state"][key]) for key in self.proprio_keys),
                ),
                "environment_state": flatten(
                    self.environment_state_space,
                    OrderedDict((key, obs["environment_state"][key]) for key in self.environment_state_keys),
                ),
                **(obs["pixels"] if "pixels" in obs else {}),
            }
        else:

            obs = {
                "state": flatten(
                    self.proprio_space,
                    OrderedDict((key, obs["state"][key]) for key in self.proprio_keys),
                ),
                **(obs["pixels"] if "pixels" in obs else {}),
            } 
        return obs