import os
import numpy as np
import pyflex
import gymnasium as gym
import math
from scipy.spatial.distance import cdist
from gymnasium.spaces import Box, Dict
import pybullet as p
import pybullet_data
import cv2
from dynamics.utils import set_seed

from sim.sim_env.robot_env import FlexRobotHelper
pyflex.loadURDF = FlexRobotHelper.loadURDF
pyflex.resetJointState = FlexRobotHelper.resetJointState
pyflex.getRobotShapeStates = FlexRobotHelper.getRobotShapeStates

from sim.sim_env.flex_scene import FlexScene
from sim.sim_env.cameras import Camera
from sim.utils import fps_with_idx, quatFromAxisAngle, find_min_distance, rand_float

def create_config(obj='rope', headless=True, screen_size=512, camera_view=1):
    """Create configuration dictionary for the environment."""
    
    # Base config for all objects
    config = {
        'step_size': 0.3,
        'dataset': {
            'folder': '../sim_data',
            'obj': obj,
            
            # Simulation settings
            'headless': headless,
            'camera_view': camera_view,  # 0: top view, 1-4: different angles
            'screenWidth': screen_size,
            'screenHeight': screen_size,
            
            # Robot settings
            'robot_type': 'xarm6',
            'robot_end_idx': 6,
            'robot_num_dofs': 6,
            'robot_speed_inv': 50,  # 值越小移动越快 (原来是300)
            
            # Action settings
            'action_dim': 2,
            # 'action_space': 4,
            
            # # Particle sampling
            # 'fps': False,
            # 'fps_number': 2000,
            # Particle sampling
            'fps': True,
            'fps_number': 256,
            
            # Data collection intervals
            'rob_obj_dist_thresh': 0.2,
            'contact_interval': 40,
            'non_contact_interval': 80,
            'color_threshold': 0.01,
        }
    }
    
    # Object-specific settings
    if obj == 'rope':
        config['dataset']['gripper'] = False
        config['dataset']['pusher_len'] = 1.0
    elif obj == 'granular':
        config['dataset']['gripper'] = False
        config['dataset']['pusher_len'] = 1.0
    elif obj == 'cloth':
        config['dataset']['gripper'] = True
        config['dataset']['pusher_len'] = 1.8
        config['dataset']['robot_num_dofs'] = 12  # cloth uses gripper with more DOFs
        config['dataset']['robot_speed_inv'] = 100
        config['dataset']['fps'] = True
    else:
        raise ValueError(f"Unknown object type: {obj}")
    
    return config

class FlexEnv(gym.Env):
    def __init__(self, headless: bool = True, image_obs: bool = False, gripper_penalty: float = -0.05, reward_type: str = "dense", image_resize: dict = {"front": [128, 128, 3]}, action_noise_duration: int = 0, time_penalty: float = 0.0, seed: int = 1000) -> None:
        super().__init__()

        config = create_config(headless=headless)
        # ============== new version ==================
        set_seed(seed)
        self.image_obs = image_obs
        self.reward_type = reward_type
        self.step_size = config['step_size']
        self.dataset_config = config['dataset']
        self.action_noise_duration = action_noise_duration
        self._noise_remaining_steps = self.action_noise_duration
                # stat
        self.count = 0
        self.imgs_list = []
        self.eef_states_list = []
        self.fps = self.dataset_config['fps']
        self.fps_number = self.dataset_config['fps_number']
        # others
        self.gripper = self.dataset_config['gripper']
        self.stick_len = self.dataset_config['pusher_len']
        self.sampled_idx = None
        self.time_step = 0
        self.auto_reset = False
        self.time_penalty = time_penalty
        
        # env component
        self.obj = self.dataset_config['obj']
        self.scene = FlexScene()
        
        # set up pybullet
        physicsClient = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -10)
        self.planeId = p.loadURDF("plane.urdf")

        # set up robot arm
        # xarm6
        self.flex_robot_helper = FlexRobotHelper()
        self.end_idx = self.dataset_config['robot_end_idx']
        self.num_dofs = self.dataset_config['robot_num_dofs']
        self.robot_speed_inv = self.dataset_config['robot_speed_inv']

        # set up pyflex
        self.screenWidth = self.dataset_config['screenWidth']
        self.screenHeight = self.dataset_config['screenHeight']
        self.camera = Camera(self.screenWidth, self.screenHeight)

        pyflex.set_screenWidth(self.screenWidth)
        pyflex.set_screenHeight(self.screenHeight)
        pyflex.set_light_dir(np.array([0.1, 5.0, 0.1]))
        pyflex.set_light_fov(70.)
        pyflex.init(self.dataset_config['headless'])

        self.max_x_range = 1.5
        # self.min_x_range = -0.1
        self.min_x_range = -1.5 
        self.max_z_range = 2.5
        self.min_z_range = -2.5

        self.robust_change_gripper_status = False

        # set up camera
        self.camera_view = self.dataset_config['camera_view']
        self.particle_pos = None
        # define action space
        self.action_dim = self.dataset_config['action_dim']
        # self.action_space = self.dataset_config['action_space']
        self.action_space = Box(low=-1, high=1, shape=(3,), dtype=np.float32)
        if self.image_obs:
            self.observation_space = Dict(
                {
                    "state": Dict(
                        {
                            "agent_pos": Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32),
                        }
                    ),
                    "pixels": Dict(
                        {key: Box(0, 255, shape=image_resize[key], dtype=np.uint8) 
                            for key in ["front"]}
                    ),
                }
            )
        else:
            self.observation_space = Dict(
                {
                    "state": Dict(
                        {
                            "agent_pos": Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32),
                        }
                    ),
                    "environment_state": Dict(
                        {
                            "particles_pos": Box(low=-np.inf, high=np.inf, shape=(self.fps_number, 3), dtype=np.float32),
                        }
                    )
                }
            )
        self.camera.num_cameras = 1

        # set scene
        self.scene.set_scene(self.obj)
        # 保存初始粒子位置，用于 reset
        self.initial_particle_positions = pyflex.get_positions().copy()
        try:
            self.initial_rest_positions = pyflex.get_restPositions().copy()
        except:
            self.initial_rest_positions = None
        # set camera (always initialize camera params)
        self.camera.set_init_camera(self.camera_view)
        self.camPos_list, self.camAngle_list, self.cam_intrinsic_params, self.cam_extrinsic_matrix \
            = self.camera.init_multiview_cameras()
        # add table
        self.add_table()
        ## add robot
        self.add_robot()



        

    
    ### shape states
    def robot_to_shape_states(self, robot_states):
        n_robot_links = robot_states.shape[0]
        n_table = self.table_shape_states.shape[0]
        
        shape_states = np.zeros((n_table + n_robot_links, 14))
        shape_states[:n_table] = self.table_shape_states # set shape states for table
        shape_states[n_table:] = robot_states # set shape states for robot
        
        return shape_states
                        
    def reset_robot(self, jointPositions = np.zeros(13).tolist()):  
        index = 0
        for j in range(7):
            p.changeDynamics(self.robotId, j, linearDamping=0, angularDamping=0)
            info = p.getJointInfo(self.robotId, j)

            jointType = info[2]
            if (jointType == p.JOINT_PRISMATIC or jointType == p.JOINT_REVOLUTE):
                pyflex.resetJointState(self.flex_robot_helper, j, jointPositions[index])
                index = index + 1
                
        pyflex.set_shape_states(self.robot_to_shape_states(pyflex.getRobotShapeStates(self.flex_robot_helper)))
    
    def add_table(self):
        ## add table board
        # 根据是否有线条决定形状数量
        self.table_shape_states = np.zeros((3, 14))
        # ============================ add draw =========================================================
        # self.table_shape_states = np.zeros((7, 14))
        
        # table for workspace
        self.wkspace_height = 0.5
        self.wkspace_width = 3.5 # 3.5*2=7 grid = 700mm
        self.wkspace_length = 4.5 # 4.5*2=9 grid = 900mm
        halfEdge = np.array([self.wkspace_width, self.wkspace_height, self.wkspace_length])
        center = np.array([0.0, 0.0, 0.0])
        quats = quatFromAxisAngle(axis=np.array([0., 1., 0.]), angle=0.)
        hideShape = 0
        color = np.ones(3) * (160. / 255.)
        pyflex.add_box(halfEdge, center, quats, hideShape, color)
        self.table_shape_states[0] = np.concatenate([center, center, quats, quats])
        
        # table for robot
        if self.obj in ['cloth']:
            robot_table_height = 0.5 + 1.0
        else:
            robot_table_height = 0.5 + 0.3
        robot_table_width = 126 / 200 # 126mm
        robot_table_length = 126 / 200 # 126mm
        halfEdge = np.array([robot_table_width, robot_table_height, robot_table_length])
        center = np.array([-self.wkspace_width-robot_table_width, 0.0, 0.0])
        quats = quatFromAxisAngle(axis=np.array([0., 1., 0.]), angle=0.)
        hideShape = 0
        color = np.ones(3) * (160. / 255.)
        pyflex.add_box(halfEdge, center, quats, hideShape, color)
        self.table_shape_states[1] = np.concatenate([center, center, quats, quats])
        
        # # 调试用小方块：在 x=0.5 桌子边缘（红色）
        # marker_halfEdge = np.array([0.1, 0.1, 0.1])  # 小方块
        # marker_center = np.array([0.5, self.wkspace_height + 0.1, self.wkspace_length - 0.1])  # x=0.5, 桌面上, 边缘
        # marker_quats = quatFromAxisAngle(axis=np.array([0., 1., 0.]), angle=0.)
        # marker_color = np.array([1.0, 0.2, 0.2])  # 红色
        # pyflex.add_box(marker_halfEdge, marker_center, marker_quats, 0, marker_color)
        # self.table_shape_states[2] = np.concatenate([marker_center, marker_center, marker_quats, marker_quats])
        
        # 在rope环境的底部板子上添加一条线
        # 线条参数：细长的盒子，放在板子表面上
        line_width = 0.01  # 线条宽度（很细）
        line_length = 2.0  # 线条长度
        line_height = 0.00001  # 线条高度（稍微突出板子表面）
        
        # 线条位置：在板子表面，沿z方向（可以调整位置）
        line_center = np.array([
            0.5,  # x方向居中
            self.wkspace_height + line_height,  # y方向在板子表面上
            0.0   # z方向居中（可以调整）
        ])
        
        # 线条方向：沿z轴方向（可以旋转）
        line_halfEdge = np.array([line_width, line_height, line_length])
        line_quats = quatFromAxisAngle(axis=np.array([0., 1., 0.]), angle=0.)  # 沿z轴
        line_color = np.array([0.5, 0.5, 0.5])  # 灰色线条
        
        pyflex.add_box(line_halfEdge, line_center, line_quats, 0, line_color)
        self.table_shape_states[2] = np.concatenate([line_center, line_center, line_quats, line_quats])

        # # =========================================== add draw =========================================================

        # # safety box boundary (red), matches clip_safety_box
        # # sb_x0, sb_x1, sb_z0, sb_z1 = -0.1, 1.0, -2.5, 2.5
        # sb_x0, sb_x1, sb_z0, sb_z1 = self.min_x_range, self.max_x_range, self.min_z_range, self.max_z_range
        # sb_y = self.wkspace_height + line_height
        # sb_red = np.array([1.0, 0.0, 0.0])
        # sb_lines = [
        #     (np.array([(sb_x0 + sb_x1) / 2, sb_y, sb_z0]), np.array([(sb_x1 - sb_x0) / 2, line_height, line_width])),
        #     (np.array([(sb_x0 + sb_x1) / 2, sb_y, sb_z1]), np.array([(sb_x1 - sb_x0) / 2, line_height, line_width])),
        #     (np.array([sb_x0, sb_y, 0.0]), np.array([line_width, line_height, (sb_z1 - sb_z0) / 2])),
        #     (np.array([sb_x1, sb_y, 0.0]), np.array([line_width, line_height, (sb_z1 - sb_z0) / 2])),
        # ]
        # for i, (center, half) in enumerate(sb_lines):
        #     pyflex.add_box(half, center, line_quats, 0, sb_red)
        #     self.table_shape_states[3 + i] = np.concatenate([center, center, line_quats, line_quats])
    
    def add_robot(self):
        if self.obj in ['granular']:
            # flat board pusher
            robot_base_pos = [-self.wkspace_width-0.6, 0., self.wkspace_height+0.3]
            robot_base_orn = [0, 0, 0, 1]
            self.robotId = pyflex.loadURDF(self.flex_robot_helper, os.path.join(os.path.dirname(__file__), '../assets/xarm/xarm6_with_gripper_board.urdf'), 
                                           robot_base_pos, robot_base_orn, globalScaling=10.0) 
            self.rest_joints = np.zeros(8)
        elif self.obj in ['rope']:
            # stick pusher
            robot_base_pos = [-self.wkspace_width-0.6, 0., self.wkspace_height+0.3]
            robot_base_orn = [0, 0, 0, 1]
            urdf_path = os.path.join(os.path.dirname(__file__), '../assets/xarm/xarm6_with_gripper.urdf')
            self.robotId = pyflex.loadURDF(self.flex_robot_helper, urdf_path, 
                                           robot_base_pos, robot_base_orn, globalScaling=10.0) 
            self.rest_joints = np.zeros(8)
        elif self.obj in ['cloth']:
            # gripper
            robot_base_pos = [-self.wkspace_width-0.6, 0., self.wkspace_height+1.0]
            robot_base_orn = [0, 0, 0, 1]
            self.robotId = pyflex.loadURDF(self.flex_robot_helper, os.path.join(os.path.dirname(__file__), '../assets/xarm/xarm6_with_gripper_grasp.urdf'), 
                                            robot_base_pos, robot_base_orn, globalScaling=10.0) 
            self.rest_joints = np.zeros(13)
    
    def store_data(self, store_cam_param=False, init_fps=False):
        saved_particles = False
        img_list = []
        for j in range(len(self.camPos_list)):
            pyflex.set_camPos(self.camPos_list[j])
            pyflex.set_camAngle(self.camAngle_list[j])
            
            if store_cam_param:
                self.cam_intrinsic_params[j], self.cam_extrinsic_matrix[j] = self.camera.get_cam_params()
            
            # save images
            if self.image_obs:
                img = self.render(run_step=False)
                img_list.append(img)
            
            # save particles
            if not saved_particles:
                # save particle pos
                particles = self.get_positions().reshape(-1, 4)
                particles_pos = particles[:, :3]
                if self.fps:
                    # if init_fps:
                    #     _, self.sampled_idx = fps_with_idx(particles_pos, self.fps_number)
                    particles_pos = particles_pos[self.sampled_idx]
                # save eef pos
                robot_shape_states = pyflex.getRobotShapeStates(self.flex_robot_helper)
                if self.gripper:
                    eef_states = np.zeros((2, 14))
                    eef_states[0] = robot_shape_states[9] # left finger
                    eef_states[1] = robot_shape_states[12] # right finger
                else:
                    eef_states = np.zeros((1, 14))
                    eef_states[0] = robot_shape_states[-1] # pusher
                self.eef_states_list.append(eef_states)
                
                saved_particles = True
        
        if self.image_obs:
            img_list_np = np.array(img_list)
            self.imgs_list.append(img_list_np)
        else:
            self.imgs_list.append(None)
        self.count += 1
    
    ### setup gripper
    def _set_pos(self, picker_pos, particle_pos):
        shape_states = np.array(pyflex.get_shape_states()).reshape(-1, 14)
        shape_states[:, 3:6] = shape_states[:, :3] #picker_pos
        shape_states[:, :3] = picker_pos
        pyflex.set_shape_states(shape_states)
        pyflex.set_positions(particle_pos)
    
    def _reset_pos(self, particle_pos):
        pyflex.set_positions(particle_pos)
    
    def robot_close_gripper(self, close, jointPoses=None):
        for j in range(8, self.num_joints):
            pyflex.resetJointState(self.flex_robot_helper, j, close)
        pyflex.set_shape_states(self.robot_to_shape_states(pyflex.getRobotShapeStates(self.flex_robot_helper)))            
    
    def robot_open_gripper(self):
        for j in range(8, self.num_joints):
            pyflex.resetJointState(self.flex_robot_helper, j, 0.0)
        
    ### reset env
    def reset(self, seed=42, save_data=False, **kwargs):
        self._noise_remaining_steps = self.action_noise_duration
        self.robust_change_gripper_status = not self.robust_change_gripper_status
        self._noise_type = 'random' if np.random.random() < 0.5 else 'up_left'
        self._has_touched_rope = False 
        
        # 重置粒子位置到初始状态
        pyflex.set_positions(self.initial_particle_positions)
        if self.initial_rest_positions is not None:
            pyflex.set_restPositions(self.initial_rest_positions)
        
        pyflex.set_shape_states(self.robot_to_shape_states(pyflex.getRobotShapeStates(self.flex_robot_helper)))
        ## update robot shape states
        for idx, joint in enumerate(self.rest_joints):
            pyflex.set_shape_states(self.robot_to_shape_states(pyflex.resetJointState(self.flex_robot_helper, idx, joint)))
        
        self.num_joints = p.getNumJoints(self.robotId)
        self.joints_lower = np.zeros(self.num_dofs)
        self.joints_upper = np.zeros(self.num_dofs)

        self.time_step = 0
        # 如果是绳子，手动创建初始弯曲（带有随机变化）
        if self.obj == 'rope':
            positions = pyflex.get_positions().reshape(-1, 4)
            
            # 同时获取 rest positions
            try:
                rest_positions = pyflex.get_restPositions().reshape(-1, 4)
                has_rest = True
            except:
                has_rest = False
            
            # 计算弯曲，添加随机变化
            x_min = positions[:, 0].min()
            x_max = positions[:, 0].max()
            x_range = x_max - x_min
            
            # 随机化弯曲参数
            bend_amplitude = np.random.uniform(0.05, 0.15)  # 弯曲幅度随机
            bend_phase = np.random.uniform(0, 2 * np.pi)  # 弯曲相位随机
            
            if x_range > 0.1:
                for i in range(len(positions)):
                    t = (positions[i, 0] - x_min) / x_range
                    bend = bend_amplitude * np.sin(t * np.pi + bend_phase)  # 随机化的弯曲
                    positions[i, 2] += bend
                    if has_rest:
                        rest_positions[i, 2] += bend
                
                pyflex.set_positions(positions.flatten())
                if has_rest:
                    pyflex.set_restPositions(rest_positions.flatten())
                # print(f"Applied random bending to rope (amplitude: {bend_amplitude:.3f}, phase: {bend_phase:.3f})")
        
        # initial render - 只运行很少步骤让绳子稳定
        for _ in range(20):
            pyflex.step()
        

        dof_idx = 0
        for i in range(self.num_joints):
            info = p.getJointInfo(self.robotId, i)
            jointType = info[2]
            if (jointType == p.JOINT_PRISMATIC or jointType == p.JOINT_REVOLUTE):
                self.joints_lower[dof_idx] = info[8]
                self.joints_upper[dof_idx] = info[9]
                dof_idx += 1
        
        
        # reset_pos = np.array([0, 0.5 + self.stick_len, 1.0])
        # reset_orn = p.getQuaternionFromEuler(np.array([0, 0, 0]))
        # jointPoses = p.calculateInverseKinematics(self.robotId, 
        #                                         self.end_idx, 
        #                                         reset_pos, 
        #                                         reset_orn, 
        #                                         self.joints_lower.tolist(), 
        #                                         self.joints_upper.tolist(),
        #                                         (self.joints_upper - self.joints_lower).tolist())


        jointPoese = np.array([2.3151890632108468e-05, 0.3048637191906351, -0.3638476686459225, 9.377860505475534e-05, 0.05885752632156142, 1.5707259150093524])
        self.reset_robot(jointPoese)
        
        pyflex.step()
        obs = self._get_obs()
        info = {'succeed': False, 'is_intervention': False}
        self.prev_particles_dis = np.abs(self.particle_pos[:, 0] - 0.5).mean()
        return obs, info
    
    def _success(self, particles_pos):
        success = np.abs(particles_pos[:, 0] - 0.5).sum() < 25.0
        # if success:
        # print(f'time_step: {self.time_step} in _success: success: {success} particles_pos: {np.abs(particles_pos[:, 0] - 0.5).sum()}')
        return success
    
    def _compute_reward(self, particles_pos, violation_return):
        if self.reward_type == "dense":
            curr_particles_dis = np.abs(particles_pos[:, 0] - 0.5).mean()
            reward = 50 * (self.prev_particles_dis - curr_particles_dis)
            reward = np.clip(reward, 0, 1)
            # if abs(reward) < 1e-4:
            #     reward = -0.05
            # reward = 2 * (self.prev_particles_dis - curr_particles_dis)
            # if reward > 1:
            #     reward = 1
            # if reward < -1:
            #     reward = -1
            self.prev_particles_dis = curr_particles_dis
            return reward
        elif self.reward_type == "sparse":
            success = self._success(particles_pos)
            if success and not violation_return:
                return 10.0
            else:
                return self.time_penalty
        else:
            raise ValueError('reward type not defined')
        
    def clip_safety_box(self, pos):

        # pos: [x, z, y]
        violation=False
        if pos[0]<self.min_x_range or pos[0]>self.max_x_range or pos[1]<self.min_z_range or pos[1]>self.max_z_range:
            violation=True
        pos[0] = np.clip(pos[0], self.min_x_range, self.max_x_range)
        pos[1] = np.clip(pos[1], self.min_z_range, self.max_z_range)
        # pos[2] = np.clip(pos[2], 0.3 + self.stick_len, 0.8 + self.stick_len)
        return pos, violation
    
    def _step_ee(self, target_pos_xz, go_up=False):
        # target_pos: [x, y, z]
        self._get_obs()
        # set up action
        h = 0.5 + self.stick_len
        s_2d = np.concatenate([self.curr_pos_xz, [h]])
        e_2d = np.concatenate([target_pos_xz, [h]])
        # curr_pos_xzy = np.array([self.curr_pos[0], self.curr_pos[2], self.curr_pos[1]])
        # target_pos_xzy = np.array([target_pos[0], target_pos[2], target_pos[1]])
        # s_2d, e_2d = curr_pos_xzy, target_pos_xzy
        # pusher angle depending on x-axis
        if (s_2d - e_2d)[0] == 0:
            pusher_angle = np.pi/2
        else:
            pusher_angle = np.arctan((s_2d - e_2d)[1] / (s_2d - e_2d)[0])
        # robot orientation
        orn = np.array([0.0, np.pi, pusher_angle + np.pi/2])
        # # create way points
        # if self.gripper or go_up:
        #     way_points = [s_2d + [0., 0., 0.5], s_2d, s_2d, e_2d + [0., 0., 0.5], e_2d]
        # else:
        #     way_points = [s_2d + [0., 0., 0.2], s_2d, e_2d, e_2d + [0., 0., 0.2]]
                # create way points
        if self.gripper or go_up:
            # jump
            # way_points = [s_2d, s_2d + [0., 0., 0.5], e_2d + [0., 0., 0.5], e_2d]
            # keep the height up
            way_points = [s_2d + [0., 0., 0.5], e_2d + [0., 0., 0.5]]
            # print('way_points:', way_points)
        else:
            # way_points = [s_2d, s_2d + [0., 0., 0.2], e_2d + [0., 0., 0.2], e_2d]
            way_points = [s_2d, e_2d]
        # self.reset_robot(self.rest_joints)
        # set robot speed
        speed = 1.0/self.robot_speed_inv
        
        # 使用上一帧的关节位置作为IK初始猜测，避免关节跳动
        current_joints = getattr(self, 'last_joint_poses', self.rest_joints)
        violation=False
        violation_return=False
        # step
        for i_p in range(len(way_points)-1):
            s = way_points[i_p]
            e = way_points[i_p+1]
            steps = int(np.linalg.norm(e-s)/speed) + 1
            for i in range(steps):
                end_effector_pos = s + (e-s) * i / steps # expected eef position
                end_effector_pos, violation = self.clip_safety_box(end_effector_pos)
                if violation_return==False and violation:
                    violation_return=True
                end_effector_orn = p.getQuaternionFromEuler(orn)
                jointPoses = p.calculateInverseKinematics(self.robotId, 
                                                        self.end_idx, 
                                                        end_effector_pos, 
                                                        end_effector_orn, 
                                                        self.joints_lower.tolist(), 
                                                        self.joints_upper.tolist(),
                                                        (self.joints_upper - self.joints_lower).tolist(),
                                                        current_joints)
                # 更新当前关节位置，用于下一次IK计算
                current_joints = jointPoses
                self.reset_robot(jointPoses)
                pyflex.step()
                ## ================================================================
                ## gripper control
                if self.gripper and i_p >= 1:
                    grasp_thresd = 0.1 
                    obj_pos = self.get_positions().reshape(-1, 4)[:, :3]
                    new_particle_pos = self.get_positions().reshape(-1, 4).copy()
                    ### grasping 
                    if i_p == 1:
                        close = 0
                        start = 0
                        end = 0.7
                        close_steps = 50 #500
                        finger_y = 0.5
                        for j in range(close_steps):
                            robot_shape_states = pyflex.getRobotShapeStates(self.flex_robot_helper) # 9: left finger; 12: right finger
                            left_finger_pos, right_finger_pos = robot_shape_states[9][:3], robot_shape_states[12][:3]
                            left_finger_pos[1], right_finger_pos[1] = left_finger_pos[1] - finger_y, right_finger_pos[1] - finger_y 
                            new_finger_pos = (left_finger_pos + right_finger_pos) / 2
                            
                            if j == 0:
                                # fine the k pick point
                                pick_k = 5
                                left_min_dist, left_pick_index = find_min_distance(left_finger_pos, obj_pos, pick_k)
                                right_min_dist, right_pick_index = find_min_distance(right_finger_pos, obj_pos, pick_k)
                                min_dist, pick_index = find_min_distance(new_finger_pos, obj_pos, pick_k)
                                # save the original setting for restoring
                                pick_origin = new_particle_pos[pick_index]
                            
                            if left_min_dist <= grasp_thresd or right_min_dist <= grasp_thresd:
                                    new_particle_pos[left_pick_index, :3] = left_finger_pos
                                    new_particle_pos[left_pick_index, 3] = 0
                                    new_particle_pos[right_pick_index, :3] = right_finger_pos
                                    new_particle_pos[right_pick_index, 3] = 0
                            self._set_pos(new_finger_pos, new_particle_pos)
                            
                            # close the gripper
                            close += (end - start) / close_steps
                            self.robot_close_gripper(close)
                            pyflex.step()
                    
                    # find finger positions
                    robot_shape_states = pyflex.getRobotShapeStates(self.flex_robot_helper) # 9: left finger; 12: right finger
                    left_finger_pos, right_finger_pos = robot_shape_states[9][:3], robot_shape_states[12][:3]
                    left_finger_pos[1], right_finger_pos[1] = left_finger_pos[1] - finger_y, right_finger_pos[1] - finger_y
                    new_finger_pos = (left_finger_pos + right_finger_pos) / 2
                    # connect pick pick point to the finger
                    new_particle_pos[pick_index, :3] = new_finger_pos
                    new_particle_pos[pick_index, 3] = 0
                    self._set_pos(new_finger_pos, new_particle_pos)
                    
                    self.reset_robot(jointPoses)
                    pyflex.step()
                
                ## ================================================================

                # save img in each step
                obj_pos = self.get_positions().reshape(-1, 4)[:, [0, 2]]
                obj_pos[:, 1] *= -1
                robot_obj_dist = np.min(cdist(end_effector_pos[:2].reshape(1, 2), obj_pos))
                # if save_data:
                #     rob_obj_dist_thresh = self.dataset_config['rob_obj_dist_thresh']
                #     contact_interval = self.dataset_config['contact_interval']
                #     non_contact_interval = self.dataset_config['non_contact_interval']
                #     if robot_obj_dist < rob_obj_dist_thresh and i % contact_interval == 0: # robot-object contact
                #         self.store_data()
                #     elif i % non_contact_interval == 0: # not contact
                #         self.store_data()
                    
                # 保持当前关节位置，不重置
                # self.reset_robot()  # 注释掉，避免跳变
                if math.isnan(self.get_positions().reshape(-1, 4)[:, 0].max()):
                    print('simulator exploded when action is', action)
                    return None
            

        # set up gripper
        if self.gripper:
            self.robot_open_gripper()
            # reset the mass for the pick points
            new_particle_pos[pick_index, 3] = pick_origin[:, 3]
            self._reset_pos(new_particle_pos)
        # 保存最后的关节位置
        self.last_joint_poses = jointPoses if 'jointPoses' in dir() else self.rest_joints
        # if reset_robot_after:
        #     self.reset_robot()
        # 否则机械臂保持在当前位置
        return violation_return
    
    def step(self, action, save_data=False, data=None, reset_robot_after=True):
        """
        # action: [dx, dz]
        reset_robot_after: if False, robot stays at end position (no jump)
        """
        particle_pos_xz = self.particle_pos[:, [0, 2]] 
        gripper_to_rope_distance = np.linalg.norm(self.curr_pos_xz[np.newaxis, :].repeat(particle_pos_xz.shape[0], axis=0) - particle_pos_xz[:, :2], axis=1)
        
        if np.min(gripper_to_rope_distance) < 0.1:
            self._has_touched_rope = True
        
        robust = False
        if self._has_touched_rope and self._noise_remaining_steps > 0:
            action[0] = action[0] * 2.0
            action[1] = action[1] * 2.0
            if self.robust_change_gripper_status:
                action[2] = not action[2]
            self._noise_remaining_steps -= 1
            robust = True

        action = action[:3]
        self.count = 0
        # self.imgs_list, self.particle_pos_list, self.eef_states_list = data
        target_pos_xz = self.curr_pos_xz + self.step_size * action[0:2]
        if action.shape[0] == 3:
            go_up = bool(action[2] > 0.5)
        else:
            go_up = False
        
        violation_return = self._step_ee(target_pos_xz, go_up=go_up)
        for i in range(10):
            pyflex.step()
        
        # save final rendering
        if save_data:
            self.store_data()
        
        obs = self._get_obs()

        # 注意：机械臂的 z 坐标需要取反，与目标坐标系对齐
        reward = self._compute_reward(self.particle_pos, violation_return)
        success = self._success(self.particle_pos)
        self.time_step += 1
        info = {'is_intervention': False, 'violation': violation_return}
        if violation_return:
            reward -= 1.0
        info["succeed"] = success and not violation_return
        terminated = bool(success) or bool(violation_return)
        truncated = False
        info['particles_pos'] = np.abs(self.particle_pos[:, 0] - 0.5).sum()
        info["robust"] = robust
        # print(f'time_step: {self.time_step} success: {success} particles_pos: {np.abs(self.particle_pos[:, 0] - 0.5).sum():.5f} reward: {reward:.5f}')

        return obs, reward, terminated, truncated, info
    
    def _get_obs(self):
        # Don't run extra pyflex.step() in render, we already stepped above
        particles = self.get_positions().reshape(-1, 4)
        particles_pos = particles[:, :3]
        if self.fps:
            if self.sampled_idx is None:
                _, self.sampled_idx = fps_with_idx(particles_pos, self.fps_number)
            particles_pos = particles_pos[self.sampled_idx]
        self.particle_pos = np.array(particles_pos)
        
        obs = {}
        if self.image_obs:
            obs['pixels'] = {}
            obs['pixels']['front'] = self.render(run_step=False)
            obs['pixels']['front'] = cv2.resize(obs['pixels']['front'], (128, 128)) 
            obs['pixels']['front'] = np.array(obs['pixels']['front'][:, :, 0:3].astype(np.uint8))
        else:
            obs['environment_state'] = {}
            obs['environment_state']['particles_pos'] = np.array(particles_pos, dtype=np.float32)

        # self.particle_pos_list.append(particles_pos)
        # save eef pos
        robot_shape_states = pyflex.getRobotShapeStates(self.flex_robot_helper)
        if self.gripper:
            eef_states = np.zeros((2, 14))
            eef_states[0] = robot_shape_states[9] # left finger
            eef_states[1] = robot_shape_states[12] # right finger
        else:
            eef_states = np.zeros((1, 14))
            eef_states[0] = robot_shape_states[-1] # pusher

            eef_current_pos = eef_states[:, :3]    # Position: (n_effectors, 3)
            eef_current_quat = eef_states[:, 6:10] # Quaternion: (n_effectors, 4)
            eef_current_states = np.concatenate([eef_current_pos, eef_current_quat], axis=-1)
            eef_states = eef_current_states.flatten()
        
        obs['state'] = {}
        obs['state']['agent_pos'] = np.array(eef_states, dtype=np.float32)
        self.curr_pos_xz = np.array([eef_states[0], -eef_states[2]])
        
        return obs

    
    def render(self, no_return=False, run_step=True, cam_idx=0):
        # Set camera position before rendering
        if hasattr(self, 'camPos_list') and len(self.camPos_list) > cam_idx:
            pyflex.set_camPos(self.camPos_list[cam_idx])
            pyflex.set_camAngle(self.camAngle_list[cam_idx])
        
        if run_step:
            pyflex.step()
        if no_return:
            return
        else:
            return pyflex.render(render_depth=True).reshape(self.screenHeight, self.screenWidth, 5)
    
    def close(self):
        pyflex.clean()
    
    
    def sample_action(self, init=False, boundary_points=None, boundary=None):
        if self.obj in ['rope']:
            action = self.sample_rope_actions()
            return action
        elif self.obj in ['granular']:
            action = self.sample_deform_actions()
            return action
        elif self.obj in ['cloth']:
            action, boundary_points, boundary = self.sample_grasp_actions_corner(init, boundary_points, boundary)
            return action, boundary_points, boundary
        else:
            raise ValueError('action not defined')
    
    def sample_rope_actions(self):
        action = np.random.uniform(-1, 1, size=(self.action_dim,))
        return action
    
    def sample_deform_actions(self):
        positions = self.get_positions().reshape(-1, 4)
        positions[:, 2] *= -1 # align with the coordinates
        num_points = positions.shape[0]
        pos_xz = positions[:, [0, 2]]
        
        pos_x, pos_z = positions[:, 0], positions[:, 2]
        center_x, center_z = np.median(pos_x), np.median(pos_z)
        chosen_points = []
        for idx, (x, z) in enumerate(zip(pos_x, pos_z)):
            if np.sqrt((x-center_x)**2 + (z-center_z)**2) < 2.0:
                chosen_points.append(idx)
        # print(f'chosen points {len(chosen_points)} out of {num_points}.')
        if len(chosen_points) == 0:
            print('no chosen points')
            chosen_points = np.arange(num_points)
        
        # random choose a start point which can not be overlapped with the object
        valid = False
        for _ in range(1000):
            startpoint_pos_origin = np.random.uniform(-self.action_space, self.action_space, size=(1, 2))
            startpoint_pos = startpoint_pos_origin.copy()
            startpoint_pos = startpoint_pos.reshape(-1)

            # choose end points which is the expolation of the start point and obj point
            pickpoint = np.random.choice(chosen_points)
            obj_pos = positions[pickpoint, [0, 2]]
            slope = (obj_pos[1] - startpoint_pos[1]) / (obj_pos[0] - startpoint_pos[0])
            if obj_pos[0] < startpoint_pos[0]:
                # 1.0 for planning
                # (1.5, 2.0) for data collection
                x_end = obj_pos[0] - 1.0 #rand_float(1.5, 2.0)
            else:
                x_end = obj_pos[0] + 1.0 #rand_float(1.5, 2.0)
            y_end = slope * (x_end - startpoint_pos[0]) + startpoint_pos[1]
            endpoint_pos = np.array([x_end, y_end])
            if obj_pos[0] != startpoint_pos[0] and np.abs(x_end) < 1.5 and np.abs(y_end) < 1.5 \
                and np.min(cdist(startpoint_pos_origin, pos_xz)) > 0.2:
                valid = True
                break
        
        if valid:
            action = np.concatenate([startpoint_pos.reshape(-1), endpoint_pos.reshape(-1)], axis=0)
        else:
            action = None
        
        return action
    
    def sample_grasp_actions_corner(self, init=False, boundary_points=None, boundary=None):
        positions = self.get_positions().reshape(-1, 4)
        positions[:, 2] *= -1
        particle_x, particle_y, particle_z = positions[:, 0], positions[:, 1], positions[:, 2]
        x_min, y_min, z_min = np.min(particle_x), np.min(particle_y), np.min(particle_z)
        x_max, y_max, z_max = np.max(particle_x), np.max(particle_y), np.max(particle_z)
        
        # choose the starting point at the boundary of the object
        if init: # record boundary points
            boundary_points = []
            boundary = []
            for idx, point in enumerate(positions):
                if point[0] == x_max:
                    boundary_points.append(idx)
                    boundary.append(1)
                elif point[0] == x_min:
                    boundary_points.append(idx)
                    boundary.append(2)
                elif point[2] == z_max:
                    boundary_points.append(idx)
                    boundary.append(3)
                elif point[2] == z_min:
                    boundary_points.append(idx)
                    boundary.append(4)
        assert len(boundary_points) == len(boundary)
        
        # random pick a point as start point
        valid = False
        for _ in range(1000):
            pick_idx = np.random.choice(len(boundary_points))
            startpoint_pos = positions[boundary_points[pick_idx], [0, 2]]
            endpoint_pos = startpoint_pos.copy()
            # choose end points which is outside the obj
            move_distance = rand_float(1.0, 1.5)
            
            if boundary[pick_idx] == 1:
                endpoint_pos[0] += move_distance 
            elif boundary[pick_idx] == 2:
                endpoint_pos[0] -= move_distance
            elif boundary[pick_idx] == 3:
                endpoint_pos[1] += move_distance
            elif boundary[pick_idx] == 4:
                endpoint_pos[1] -= move_distance
            
            if np.abs(endpoint_pos[0]) < 3.5 and np.abs(endpoint_pos[1]) < 2.5:
                valid = True
                break
        
        if valid:
            action = np.concatenate([startpoint_pos.reshape(-1), endpoint_pos.reshape(-1)], axis=0)
        else:
            action = None
        
        return action, boundary_points, boundary
    
    def get_positions(self):
        return pyflex.get_positions()
    
    def get_num_particles(self):
        return self.get_positions().reshape(-1, 4).shape[0]
    
    def get_property_params(self):
        return self.scene.get_property_params()
    