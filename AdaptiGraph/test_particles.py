"""
Simple test to check if particle positions are correct at initialization
"""
import numpy as np
import sys
sys.path.append('/home/linda/Dev/sim/AdaptiGraph/src')

from sim.sim_env.flex_env import FlexEnv

def create_config(obj='rope'):
    """Create minimal config for testing."""
    config = {
        'dataset': {
            'folder': '../sim_data',
            'obj': obj,
            'headless': True,
            'camera_view': 1,
            'screenWidth': 720,
            'screenHeight': 720,
            'robot_type': 'xarm6',
            'robot_end_idx': 6,
            'robot_num_dofs': 6,
            'robot_speed_inv': 50,
            'action_dim': 4,
            'action_space': 4,
            'fps': False,
            'fps_number': 2000,
            'rob_obj_dist_thresh': 0.2,
            'contact_interval': 40,
            'non_contact_interval': 80,
            'color_threshold': 0.01,
            'gripper': False,
            'pusher_len': 1.0,
        }
    }
    return config

print("Creating environment...")
config = create_config('rope')
env = FlexEnv(config)
env.camera.num_cameras = 1

print("\nResetting environment...")
data = env.reset(save_data=False)

print(f"\nNumber of particles: {env.get_num_particles()}")

# Get raw particle data
print("\n===== RAW GET_POSITIONS OUTPUT =====")
raw_positions = env.get_positions()
print(f"Raw positions shape: {raw_positions.shape}")
print(f"Raw positions dtype: {raw_positions.dtype}")
print(f"First 20 values of raw array:")
print(raw_positions[:20])

# Reshape to (N, 4)
print("\n===== RESHAPED POSITIONS =====")
particles = raw_positions.reshape(-1, 4)
print(f"Reshaped: {particles.shape}")
print(f"First 5 particles (x, y, z, w):")
for i in range(min(5, len(particles))):
    print(f"  Particle {i}: {particles[i]}")

print(f"\nLast 5 particles:")
for i in range(max(0, len(particles)-5), len(particles)):
    print(f"  Particle {i}: {particles[i]}")

# Extract xyz
particles_xyz = particles[:, :3]
print(f"\n===== POSITION STATISTICS =====")
print(f"X range: [{particles_xyz[:, 0].min():.6f}, {particles_xyz[:, 0].max():.6f}]")
print(f"Y range: [{particles_xyz[:, 1].min():.6f}, {particles_xyz[:, 1].max():.6f}]")
print(f"Z range: [{particles_xyz[:, 2].min():.6f}, {particles_xyz[:, 2].max():.6f}]")
print(f"Unique X values: {len(np.unique(particles_xyz[:, 0]))}")
print(f"Unique Y values: {len(np.unique(particles_xyz[:, 1]))}")
print(f"Unique Z values: {len(np.unique(particles_xyz[:, 2]))}")

# Check if all values are the same
if len(np.unique(particles_xyz)) == 1:
    print(f"\n⚠️ WARNING: ALL particles have the same value: {particles_xyz[0, 0]}")
    print("This is definitely a bug!")
else:
    print("\n✓ Particles have different positions (normal)")

env.close()
print("\nTest complete!")

