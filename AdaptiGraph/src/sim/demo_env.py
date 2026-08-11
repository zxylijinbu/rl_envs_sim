"""
Demo script for creating and rendering the simulation environment.

Usage:
    cd src
    python sim/demo_env.py --obj rope --headless                    # 无窗口模式
    python sim/demo_env.py --obj rope                               # 有窗口可视化
    python sim/demo_env.py --obj rope --save_video                  # 保存散点图
    python sim/demo_env.py --obj cloth --num_steps 3                # 指定步数
    python sim/demo_env.py --obj rope --num_episodes 5              # 运行5个回合
    python sim/demo_env.py --obj rope --num_episodes 3 --save_video # 运行3个回合并保存散点图

Features:
    - When --save_video is enabled, saves 2D scatter plots (X-Z plane) for each step
    - Shows particle positions as green dots in the X-Z plane
    - Saves final rendered image for each episode
    - Displays particle count and coordinate ranges on each plot
"""

import os
import argparse
import numpy as np
import cv2
import pyflex
import matplotlib.pyplot as plt

from sim.sim_env.flex_env import FlexEnv

def create_config(obj='rope', headless=True, screen_size=720, camera_view=1, image_obs=True, reward_type='dense'):
    """Create configuration dictionary for the environment."""
    
    # Base config for all objects
    config = {
        'image_obs': image_obs,
        'reward_type': reward_type,
        'step_length': 1.0,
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
            'action_space': 4,
            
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

def plot_particles_2d_scatter(particles_3d, save_path, title="Particle Positions (X-Z Plane)"):
    """
    Plot particle positions as 2D scatter plot in X-Z plane and save to file.
    
    Args:
        particles_3d: (N, 3) array of 3D particle positions [x, y, z]
        save_path: Path to save the scatter plot image
        title: Title for the plot
    """
    # Extract x and z coordinates
    x = particles_3d[:, 0]
    z = particles_3d[:, 2]
    
    # Create figure
    plt.figure(figsize=(10, 10))
    plt.scatter(x, z, c='green', s=20, alpha=0.6)
    
    # Set labels and title
    plt.xlabel('X Position', fontsize=12)
    plt.ylabel('Z Position', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # Add info text
    info_text = f'Total particles: {len(particles_3d)}\n'
    info_text += f'X range: [{x.min():.3f}, {x.max():.3f}]\n'
    info_text += f'Z range: [{z.min():.3f}, {z.max():.3f}]'
    plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=10)
    
    # Save figure
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved 2D scatter plot: {save_path}")


def project_particles_to_image(particles_3d, img_width, img_height):
    """
    Project 3D particle positions to 2D image coordinates using camera parameters.
    
    Args:
        particles_3d: (N, 3) array of 3D particle positions
        img_width: Image width
        img_height: Image height
    
    Returns:
        (N, 2) array of 2D image coordinates
    """
    # Get camera projection and view matrices
    proj_matrix = pyflex.get_projMatrix().reshape(4, 4).T
    view_matrix = pyflex.get_viewMatrix().reshape(4, 4).T
    
    # Convert particles to homogeneous coordinates
    particles_homo = np.concatenate([particles_3d, np.ones((len(particles_3d), 1))], axis=1)
    
    # Transform to camera space
    particles_cam = particles_homo @ view_matrix.T
    
    # Transform to clip space
    particles_clip = particles_cam @ proj_matrix.T
    
    # Perspective divide
    particles_ndc = particles_clip[:, :3] / particles_clip[:, 3:4]
    
    # Convert to image coordinates
    # NDC: [-1, 1] -> Image: [0, width/height]
    img_coords = np.zeros((len(particles_3d), 2))
    img_coords[:, 0] = (particles_ndc[:, 0] + 1.0) * 0.5 * img_width
    img_coords[:, 1] = (1.0 - particles_ndc[:, 1]) * 0.5 * img_height  # Flip Y
    
    # Filter out particles behind camera or outside view
    valid_mask = (particles_cam[:, 2] < 0) & \
                 (img_coords[:, 0] >= 0) & (img_coords[:, 0] < img_width) & \
                 (img_coords[:, 1] >= 0) & (img_coords[:, 1] < img_height)
    
    return img_coords, valid_mask


def draw_particles_on_image(img, particles_3d, particle_color=(0, 255, 0), particle_radius=2):
    """
    Draw particle positions on the image.
    
    Args:
        img: RGB image (H, W, 3)
        particles_3d: (N, 3) array of 3D particle positions
        particle_color: RGB color tuple for particles
        particle_radius: Radius of drawn circles
    
    Returns:
        Image with particles drawn on it
    """
    img_vis = img.copy()
    height, width = img.shape[:2]
    
    # Project particles to 2D
    img_coords, valid_mask = project_particles_to_image(particles_3d, width, height)
    
    # Draw valid particles
    for i, (coord, valid) in enumerate(zip(img_coords, valid_mask)):
        if valid:
            x, y = int(coord[0]), int(coord[1])
            cv2.circle(img_vis, (x, y), particle_radius, particle_color, -1)
    
    # Add text info
    num_visible = valid_mask.sum()
    info_text = f"Particles: {num_visible}/{len(particles_3d)}"
    cv2.putText(img_vis, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    
    return img_vis




def run_demo(obj='rope', headless=True, num_steps=5, num_episodes=1, save_video=False, output_dir='demo_output', camera_view=1):
    """Run demo simulation with multiple episodes.
    
    Args:
        obj: Object type ('rope', 'granular', 'cloth')
        headless: Run without visualization window
        num_steps: Number of steps per episode
        num_episodes: Number of episodes to run
        save_video: Save video for each episode
        output_dir: Output directory for saved files
        camera_view: Camera view angle (0-4)
    """
    
    print(f"=" * 50)
    print(f"Creating environment for: {obj}")
    print(f"Headless mode: {headless}")
    print(f"Camera view: {camera_view} (0=top, 1-4=angles)")
    print(f"Number of episodes: {num_episodes}")
    print(f"Number of steps per episode: {num_steps}")
    print(f"=" * 50)
    
    # Create output directory
    if save_video:
        os.makedirs(output_dir, exist_ok=True)
    
    # Create config and environment
    config = create_config(obj=obj, headless=headless, camera_view=camera_view, reward_type="dense")
    env = FlexEnv(config)
    
    # Set single camera for demo (avoid multi-view switching)
    env.camera.num_cameras = 1
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Store all episodes' frames
    all_episodes_frames = []
    
    # Run multiple episodes
    for episode in range(num_episodes):
        print(f"\n{'='*50}")
        print(f"EPISODE {episode + 1}/{num_episodes}")
        print(f"{'='*50}")
        
        # Reset environment (save_data=False to avoid camera switching)
        print(f"\n[Episode {episode + 1}] [1] Resetting environment...")
        obs, info = env.reset()
        img = obs['pixels']['front']

        
        # Initial render (不运行物理模拟，保持rope形状)
        print(f"\n[Episode {episode + 1}] [2] Initial rendering...")
        # img = env.render(run_step=False)
        rgb_img = img[:, :, :3].astype(np.uint8)
        
        if episode == 0:
            print(f"Image shape: {img.shape}")
            print(f"Initial frame RGB range: [{rgb_img.min()}, {rgb_img.max()}]")
            print(f"Depth channel range: [{img[:,:,3].min():.2f}, {img[:,:,3].max():.2f}]")
            print(f"5th channel range: [{img[:,:,4].min():.2f}, {img[:,:,4].max():.2f}]")
            print(f"Camera pos: {env.camPos_list[0] if hasattr(env, 'camPos_list') else 'N/A'}")
        print(f"Num particles: {env.get_num_particles()}")
        
        # # Get particle positions
        # particles_3d = env.get_positions()[:, :3]  # (N, 3)
        
        # # Save initial 2D scatter plot if requested
        # if save_video:
        particles_3d = obs['environment_state']
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        scatter_path = os.path.join(output_dir, f'{obj}_episode_{episode + 1}_step_0_scatter.png')
        plot_particles_2d_scatter(particles_3d, scatter_path, 
                                 title=f"Episode {episode + 1} - Initial State (X-Z Plane)")
        
        # Run simulation steps
        print(f"\n[Episode {episode + 1}] [3] Running {num_steps} simulation steps...")
        
        boundary_points, boundary = None, None  # For cloth only
        
        # Track current end-effector position (start from center)
        current_pos = np.array([0.0, 0.0])  # [x, z]
        
        for step in range(num_steps):
            print(f"\n  Step {step + 1}/{num_steps}")
            
            # Sample target position (simplified action: only target, start from current pos)
            if obj == 'cloth':
                if step == 0:
                    action, boundary_points, boundary = env.sample_action(
                        init=True, boundary_points=boundary_points, boundary=boundary
                    )
                else:
                    action, boundary_points, boundary = env.sample_action(
                        boundary_points=boundary_points, boundary=boundary
                    )
            else:
                # # Simplified action: random target within range
                # max_step_distance = 1.5  # 每步最大移动距离
                
                # # 随机生成移动方向和距离
                # direction = np.random.uniform(-1, 1, size=2)
                # direction = direction / (np.linalg.norm(direction) + 1e-6)  # 归一化
                # distance = np.random.uniform(0.5, max_step_distance)  # 随机距离
                
                # # 计算目标点
                # target_pos = current_pos + direction * distance
                # # 限制在场景范围内
                # target_pos = np.clip(target_pos, -2.5, 2.5)
                
                # # Action = [start_x, start_z, end_x, end_z]
                # action = np.concatenate([current_pos, target_pos])
                # # Update current position for next step
                # current_pos = target_pos.copy()
                action = env.sample_action()
                action[0] = 1
                action[1] = 0
            
            if action is None:
                print("  No valid action found, skipping...")
                continue
            
            print(f"  Action: [{action[0]:.2f}, {action[1]:.2f}]")
            # input("Press Enter to continue...")
            # print(f"  Action: [{action[0]:.2f}, {action[1]:.2f}] -> [{action[2]:.2f}, {action[3]:.2f}]")
            
            # # Check particle positions BEFORE step
            # particles_before = env.get_positions().reshape(-1, 4)[:, :3]
            # print(f"  BEFORE step - particle position range: x=[{particles_before[:, 0].min():.3f}, {particles_before[:, 0].max():.3f}], "
            #       f"y=[{particles_before[:, 1].min():.3f}, {particles_before[:, 1].max():.3f}], "
            #       f"z=[{particles_before[:, 2].min():.3f}, {particles_before[:, 2].max():.3f}]")
            

            obs, reward, terminated, info = env.step(action, save_data=False, reset_robot_after=False)
            print('reward:', reward, ', success:', info['success'])

            # particles_3d = obs['environment_state']
            # if not os.path.exists(output_dir):
            #     os.makedirs(output_dir, exist_ok=True)
            # scatter_path = os.path.join(output_dir, f'{obj}_episode_{episode + 1}_step_{step + 1}_scatter.png')
            # plot_particles_2d_scatter(particles_3d, scatter_path,
            #                             title=f"Episode {episode + 1} - Step {step + 1} (X-Z Plane)")
            # exit(0)
            
            # # Check particle positions AFTER step
            # particles_after = env.get_positions().reshape(-1, 4)[:, :3]
            # print(f"  AFTER step - particle position range: x=[{particles_after[:, 0].min():.3f}, {particles_after[:, 0].max():.3f}], "
            #       f"y=[{particles_after[:, 1].min():.3f}, {particles_after[:, 1].max():.3f}], "
            #       f"z=[{particles_after[:, 2].min():.3f}, {particles_after[:, 2].max():.3f}]")
            
            # if result is None:
            #     print("  Simulation exploded, stopping episode...")
            #     break
            
        #     obs, data = result
        #     imgs_list_step, particle_pos_list_step, eef_states_list_step = data
            
        #     # Display collected data info
        #     if len(particle_pos_list_step) > 0:
        #         print(f'  Number of samples collected in this step: {len(particle_pos_list_step)}')
        #         for sample_idx, particles in enumerate(particle_pos_list_step):
        #             print(f'    Sample {sample_idx}: shape {particles.shape}')
        #             print(f'      First particle: {particles[0]}')
        #             print(f'      Last particle: {particles[-1]}')
        #             print(f'      Position ranges: x=[{particles[:, 0].min():.3f}, {particles[:, 0].max():.3f}], '
        #                   f'y=[{particles[:, 1].min():.3f}, {particles[:, 1].max():.3f}], '
        #                   f'z=[{particles[:, 2].min():.3f}, {particles[:, 2].max():.3f}]')
        #             print(f'      Unique x values: {len(np.unique(particles[:, 0]))}, '
        #                   f'Unique y values: {len(np.unique(particles[:, 1]))}, '
        #                   f'Unique z values: {len(np.unique(particles[:, 2]))}')
        #     if len(eef_states_list_step) > 0:
        #         # Extract current state from full state [14 elements]:
        #         # [0:3] = current position (x, y, z)
        #         # [3:6] = previous position (skip)
        #         # [6:10] = current quaternion (qx, qy, qz, qw)
        #         # [10:14] = previous quaternion (skip)
        #         eef_full_state = eef_states_list_step[-1]  # Shape: (n_effectors, 14)
        #         eef_current_pos = eef_full_state[:, :3]    # Position: (n_effectors, 3)
        #         eef_current_quat = eef_full_state[:, 6:10] # Quaternion: (n_effectors, 4)
                
        #         # if eef_full_state.shape[0] == 1:
        #         #     # For pusher, flatten to 1D arrays
        #         #     print(f'  EEF position [x, y, z]: {eef_current_pos[0]}')
        #         #     print(f'  EEF quaternion [qx, qy, qz, qw]: {eef_current_quat[0]}')
        #         # else:
        #         #     # For gripper, keep 2D arrays
        #         #     print(f'  EEF positions (left, right): {eef_current_pos}')
        #         #     print(f'  EEF quaternions (left, right): {eef_current_quat}')
            
        #     # Get current frame
        #     rgb_img = obs[:, :, :3].astype(np.uint8)
        #     frames.append(rgb_img)
            
        #     # Get particle positions and save 2D scatter plot
        #     particles_3d = env.get_positions()[:, :3]
        #     if save_video:
        #         scatter_path = os.path.join(output_dir, f'{obj}_episode_{episode + 1}_step_{step + 1}_scatter.png')
        #         plot_particles_2d_scatter(particles_3d, scatter_path,
        #                                  title=f"Episode {episode + 1} - Step {step + 1} (X-Z Plane)")
            
        
        # # Store this episode's frames
        # all_episodes_frames.append(frames)
        # print(f"\n[Episode {episode + 1}] Completed with {len(frames)} frames and {num_steps + 1} scatter plots saved")
    
    # Save final rendered images if requested
    if save_video and len(all_episodes_frames) > 0:
        print(f"\n[4] Saving final rendered images...")
        
        for ep_idx, frames in enumerate(all_episodes_frames):
            if len(frames) == 0:
                continue
            
            # Determine file path
            if num_episodes > 1:
                img_path = os.path.join(output_dir, f'{obj}_episode_{ep_idx + 1}_final_render.png')
            else:
                img_path = os.path.join(output_dir, f'{obj}_final_render.png')
            
            # Save the last rendered frame
            cv2.imwrite(img_path, cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR))
            print(f"  Episode {ep_idx + 1}: {img_path}")
    
    # Cleanup
    print(f"\n[5] Closing environment...")
    env.close()
    
    print(f"\nDemo completed! Ran {num_episodes} episode(s) with {num_steps} steps each.")
    return all_episodes_frames


def main():
    parser = argparse.ArgumentParser(description='Demo for creating and rendering simulation environment')
    parser.add_argument('--obj', type=str, default='rope', choices=['rope', 'granular', 'cloth'],
                        help='Object type to simulate')
    parser.add_argument('--headless', action='store_true',
                        help='Run in headless mode (no visualization window)')
    parser.add_argument('--num_steps', type=int, default=3,
                        help='Number of simulation steps per episode')
    parser.add_argument('--num_episodes', type=int, default=1,
                        help='Number of episodes to run')
    parser.add_argument('--save_video', action='store_true',
                        help='Save rendered frames as video')
    parser.add_argument('--output_dir', type=str, default='demo_output',
                        help='Output directory for saved files')
    parser.add_argument('--camera_view', type=int, default=1, choices=[0, 1, 2, 3, 4],
                        help='Camera view: 0=top view, 1-4=different angles')
    args = parser.parse_args()
    try:
        run_demo(
            obj=args.obj,
            headless=args.headless,
            num_steps=args.num_steps,
            num_episodes=args.num_episodes,
            save_video=args.save_video,
            output_dir=args.output_dir,
            camera_view=args.camera_view
        )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return
    finally:
        print("Demo completed!")


if __name__ == '__main__':
    main()

