#!/usr/bin/env python

from typing import TypedDict

import gymnasium as gym

from gym_hil.envs.panda_arrange_boxes_gym_env import PandaArrangeBoxesGymEnv
from gym_hil.envs.panda_pick_gym_env import PandaPickCubeGymEnv

# from src.sim.sim_env.flex_env import FlexEnv
# Flex environments live under AdaptiGraph's `sim` package.
from sim.sim_env.flex_env import FlexEnv

from gym_hil.envs.panda_open_slidecabinet import PandaOpenSlideCabinetGymEnv

from gym_hil.wrappers.hil_wrappers import (
    # DEFAULT_EE_STEP_SIZE,
    EEActionWrapper,
    GripperPenaltyWrapper,
    InputsControlWrapper,
    ResetDelayWrapper,
    ExpertControlWrapper,
    SERLObsWrapper,
    FlexEnvZPenaltyWrapper,
    # ConvertActionWrapper
)
from gym_hil.wrappers.viewer_wrapper import PassiveViewerWrapper
from torch import nn

class EEActionStepSize(TypedDict):
    x: float
    y: float
    z: float


def wrap_env(
    env: gym.Env,
    ee_step_size: EEActionStepSize | None = None,
    headless: bool = False,
    use_gamepad: bool = False,
    use_gripper: bool = True,
    use_inputs_control: bool = False,
    use_expert_control: bool = False,
    intervention_signal_source: str = "human",
    auto_reset: bool = False,
    show_ui: bool = True,
    gripper_penalty: float = -0.05,
    reset_delay_seconds: float = 1.0,
    controller_config_path: str = None,
    expert_cfg: dict = {},
    max_intervention_steps_per_episode: int = 1000,
    max_intervention_length_per_episode: int = 1000,
    default_ee_step_size: EEActionStepSize | None = None,
    max_step: int = 12000,
    deterministic_eval: bool = False,
    intervention_steps: int = 1,
) -> gym.Env:
    """Apply wrappers to an environment based on configuration.

    Args:
        env: The base environment to wrap
        ee_step_size: Step size for movement in meters
        headless: Whether to add a passive viewer
        use_gamepad: Whether to use gamepad instead of keyboard controls
        use_gripper: Whether to enable gripper control
        use_inputs_control: Whether to use inputs control
        auto_reset: Whether to automatically reset the environment when episode ends
        show_ui: Whether to show UI panels in the viewer
        gripper_penalty: Penalty for using the gripper
        reset_delay_seconds: The number of seconds to delay during reset
        controller_config_path: Path to the controller configuration JSON file
        delay: Max steps to delay intervention after decision; wait ~ Uniform{0,...,delay}
        intervention_steps: Once intervention starts, hold it for this many consecutive steps

    Returns:
        The wrapped environment
    """
    if use_gripper:
        env = GripperPenaltyWrapper(env, penalty=gripper_penalty)

    if not ee_step_size:
        ee_step_size = default_ee_step_size

    env = EEActionWrapper(env, ee_action_step_size=ee_step_size)

    env = SERLObsWrapper(env)

    if use_expert_control:
        env = ExpertControlWrapper(env, expert_cfg=expert_cfg, use_gripper=use_gripper, intervention_signal_source=intervention_signal_source, max_step=max_step, deterministic_eval=deterministic_eval, intervention_steps=intervention_steps)
    
    # Apply control wrappers last
    env = InputsControlWrapper(
        env,
        use_inputs_control,
        x_step_size=1.0,
        y_step_size=1.0,
        z_step_size=1.0,
        max_intervention_steps_per_episode=max_intervention_steps_per_episode,
        use_gripper=use_gripper,
        auto_reset=auto_reset,
        use_gamepad=use_gamepad,
        controller_config_path=controller_config_path,
        use_expert_control=use_expert_control,
        max_intervention_length_per_episode=max_intervention_length_per_episode,
    )
    # Apply wrappers in the correct order
    if not headless:
        env = PassiveViewerWrapper(env, show_left_ui=show_ui, show_right_ui=show_ui)

    print(f"reset_delay_seconds: {reset_delay_seconds}")
    if reset_delay_seconds:
        # Apply time delay wrapper
        env = ResetDelayWrapper(env, delay_seconds=reset_delay_seconds)

    return env


def make_env(
    env_id: str,
    ee_step_size: EEActionStepSize | None = None,
    headless: bool = False,
    use_gamepad: bool = False,
    use_gripper: bool = True,
    use_inputs_control: bool = False,
    use_expert_control: bool = False,
    auto_reset: bool = False,
    show_ui: bool = True,
    gripper_penalty: float = -0.05,
    reset_delay_seconds: float = 1.0,
    controller_config_path: str | None = None,
    expert_cfg: dict = {},
    max_intervention_steps_per_episode: int = 1000,
    max_intervention_length_per_episode: int = 1000,
    intervention_signal_source: str = "q_preds",
    action_diff_threshold: float = 0.0,
    max_step: int = 12000,
    deterministic_eval: bool = False,
    delay: int = 0,
    intervention_steps: int = 1,
    **kwargs,
) -> gym.Env:
    """Create and wrap an environment in a single function.

    Args:
        env_id: The ID of the base environment to create
        ee_step_size: Step size for movement in meters
        headless: Whether to add a passive viewer
        use_gamepad: Whether to use gamepad instead of keyboard controls
        use_gripper: Whether to enable gripper control
        use_inputs_control: Whether to use inputs control
        use_expert_control: Whether to use expert control
        auto_reset: Whether to automatically reset the environment when episode ends
        show_ui: Whether to show UI panels in the viewer
        gripper_penalty: Penalty for using the gripper
        reset_delay_seconds: The number of seconds to delay during reset
        controller_config_path: Path to the controller configuration JSON file
        **kwargs: Additional arguments to pass to the base environment

    Returns:
        The wrapped environment
    """
    # Create the base environment directly
    if env_id == "gym_hil/PandaPickCubeBase-v0":
        env = PandaPickCubeGymEnv(**kwargs)
        from gym_hil.envs.panda_pick_gym_env import DEFAULT_EE_STEP_SIZE
        default_ee_step_size = DEFAULT_EE_STEP_SIZE
    elif env_id == "gym_hil/PandaArrangeBoxesBase-v0":
        env = PandaArrangeBoxesGymEnv(**kwargs)
        from gym_hil.envs.panda_arrange_boxes_gym_env import DEFAULT_EE_STEP_SIZE
        default_ee_step_size = DEFAULT_EE_STEP_SIZE
    elif env_id == "gym_hil/PandaOpenSlideCabinetBase-v0":
        env = PandaOpenSlideCabinetGymEnv(**kwargs)
        from gym_hil.envs.panda_open_slidecabinet import DEFAULT_EE_STEP_SIZE
        default_ee_step_size = DEFAULT_EE_STEP_SIZE
    else:
        raise ValueError(f"Environment ID {env_id} not supported")

    return wrap_env(
        env,
        ee_step_size=ee_step_size,
        headless=headless,
        use_gamepad=use_gamepad,
        use_gripper=use_gripper,
        use_inputs_control=use_inputs_control,
        use_expert_control=use_expert_control,
        auto_reset=auto_reset,
        show_ui=show_ui,
        gripper_penalty=gripper_penalty,
        reset_delay_seconds=reset_delay_seconds,
        controller_config_path=controller_config_path,
        expert_cfg=expert_cfg,
        max_intervention_steps_per_episode=max_intervention_steps_per_episode,
        max_intervention_length_per_episode=max_intervention_length_per_episode,
        default_ee_step_size=default_ee_step_size,
        intervention_signal_source=intervention_signal_source,
        max_step=max_step,
        deterministic_eval=deterministic_eval,
        intervention_steps=intervention_steps,
    )




def make_env_flex(
    env_id: str,
    use_inputs_control: bool = False, 
    use_expert_control: bool = False, 
    use_gripper: bool = True,
    auto_reset: bool = False,
    use_gamepad: bool = False,
    intervention_signal_source: str = "q_preds",
    controller_config_path: str | None = None,
    expert_cfg: dict = {},
    max_intervention_steps_per_episode: int = 1000,
    max_intervention_length_per_episode: int = 1000,
    max_step: int = 12000,
    deterministic_eval: bool = False,
    intervention_steps: int = 1,
    **kwargs,
) -> gym.Env:
    """Create and wrap an environment in a single function.

    Args:
        env_id: The ID of the base environment to create
        ee_step_size: Step size for movement in meters
        headless: Whether to add a passive viewer
        use_gamepad: Whether to use gamepad instead of keyboard controls
        use_gripper: Whether to enable gripper control
        use_inputs_control: Whether to use inputs control
        use_expert_control: Whether to use expert control
        auto_reset: Whether to automatically reset the environment when episode ends
        show_ui: Whether to show UI panels in the viewer
        gripper_penalty: Penalty for using the gripper
        reset_delay_seconds: The number of seconds to delay during reset
        controller_config_path: Path to the controller configuration JSON file
        **kwargs: Additional arguments to pass to the base environment

    Returns:
        The wrapped environment
    """
    if env_id == "gym_hil/RopeBase-v0":
        # FlexEnv has a small, fixed constructor signature. Upstream configs
        # (Hydra/OmegaConf + gym.make) may include extra keys (e.g. expert_policy)
        # that must not be forwarded.
        flex_allowed_kwargs = {
            "headless",
            "image_obs",
            "gripper_penalty",
            "reward_type",
            "image_resize",
            "action_noise_duration",
            "seed",
        }
        flex_kwargs = {k: v for k, v in kwargs.items() if k in flex_allowed_kwargs}
        env = FlexEnv(**flex_kwargs)
    else:
        raise ValueError(f"Environment ID {env_id} not supported")
    env = FlexEnvZPenaltyWrapper(env, penalty=-0.05)
    env = SERLObsWrapper(env)
    if use_expert_control:
        env = ExpertControlWrapper(
            env, 
            expert_cfg=expert_cfg, 
            use_gripper=False, 
            intervention_signal_source=intervention_signal_source, 
            max_step=max_step, 
            deterministic_eval=deterministic_eval,
            intervention_steps=intervention_steps,
        )
    # Apply control wrappers last
    env = InputsControlWrapper(
        env,
        use_inputs_control,
        x_step_size=1.0,
        y_step_size=1.0,
        z_step_size=1.0,
        max_intervention_steps_per_episode=max_intervention_steps_per_episode,
        use_gripper=False,
        auto_reset=auto_reset,
        use_gamepad=use_gamepad,
        controller_config_path=controller_config_path,
        use_expert_control=use_expert_control,
        max_intervention_length_per_episode=max_intervention_length_per_episode,
    )
    return env   
 