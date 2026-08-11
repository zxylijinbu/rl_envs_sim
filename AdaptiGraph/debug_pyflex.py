"""
Debug PyFlex get_positions to find out why all particles have the same value
"""
import numpy as np
import sys
sys.path.append('/home/linda/Dev/sim/AdaptiGraph/src')

import pyflex
from sim.sim_env.scenes import rope_scene

print("=" * 60)
print("DEBUGGING PYFLEX GET_POSITIONS")
print("=" * 60)

# Initialize PyFlex
print("\n1. Initializing PyFlex...")
pyflex.init(False, True, 720, 720)

# Create scene
print("\n2. Creating rope scene...")
scene_params, property_params = rope_scene()
print(f"Scene params shape: {scene_params.shape}")
print(f"Scene params: {scene_params}")

# Set scene
print("\n3. Setting scene (env_idx=26 for rope)...")
zeros = np.array([0])
pyflex.set_scene(26, scene_params, zeros, zeros, zeros, zeros, 0)

print("\n4. Running a few simulation steps...")
for i in range(5):
    pyflex.step()

# Get positions - RAW
print("\n5. Getting RAW positions from pyflex.get_positions()...")
raw_pos = pyflex.get_positions()
print(f"   Type: {type(raw_pos)}")
print(f"   Dtype: {raw_pos.dtype}")
print(f"   Shape: {raw_pos.shape}")
print(f"   Total elements: {raw_pos.size}")

# Check if it's a flat array
print(f"\n6. Checking raw array structure...")
print(f"   First 20 values: {raw_pos[:20]}")
print(f"   Are all values the same? {np.all(raw_pos == raw_pos[0])}")
print(f"   Unique values in raw array: {len(np.unique(raw_pos))}")
print(f"   Min value: {raw_pos.min():.6f}")
print(f"   Max value: {raw_pos.max():.6f}")

# Reshape
print(f"\n7. Reshaping to (N, 4)...")
num_particles = raw_pos.size // 4
print(f"   Number of particles: {num_particles}")
positions = raw_pos.reshape(num_particles, 4)
print(f"   Reshaped shape: {positions.shape}")

print(f"\n8. Checking first 10 particles:")
for i in range(min(10, num_particles)):
    p = positions[i]
    print(f"   Particle {i:3d}: x={p[0]:8.5f}, y={p[1]:8.5f}, z={p[2]:8.5f}, w={p[3]:8.5f}")

print(f"\n9. Checking last 5 particles:")
for i in range(max(0, num_particles-5), num_particles):
    p = positions[i]
    print(f"   Particle {i:3d}: x={p[0]:8.5f}, y={p[1]:8.5f}, z={p[2]:8.5f}, w={p[3]:8.5f}")

# Statistics per coordinate
print(f"\n10. Statistics per coordinate:")
xyz = positions[:, :3]
print(f"   X: min={xyz[:,0].min():.6f}, max={xyz[:,0].max():.6f}, unique={len(np.unique(xyz[:,0]))}")
print(f"   Y: min={xyz[:,1].min():.6f}, max={xyz[:,1].max():.6f}, unique={len(np.unique(xyz[:,1]))}")
print(f"   Z: min={xyz[:,2].min():.6f}, max={xyz[:,2].max():.6f}, unique={len(np.unique(xyz[:,2]))}")
print(f"   W: min={positions[:,3].min():.6f}, max={positions[:,3].max():.6f}, unique={len(np.unique(positions[:,3]))}")

# Check if all particles are at the same location
if len(np.unique(xyz)) == 1:
    print(f"\n❌ BUG CONFIRMED: All {num_particles} particles have the SAME position: {xyz[0]}")
    print("   This is definitely a PyFlex bug!")
else:
    print(f"\n✓ Particles have different positions (normal)")

# Try to get other information
print(f"\n11. Additional PyFlex info:")
try:
    velocities = pyflex.get_velocities()
    print(f"   Velocities shape: {velocities.shape}")
    vel_reshaped = velocities.reshape(-1, 3)
    print(f"   First velocity: {vel_reshaped[0]}")
    print(f"   Unique velocities: {len(np.unique(vel_reshaped))}")
except Exception as e:
    print(f"   Could not get velocities: {e}")

try:
    phases = pyflex.get_phases()
    print(f"   Phases shape: {phases.shape}")
    print(f"   First 10 phases: {phases[:10]}")
    print(f"   Unique phases: {len(np.unique(phases))}")
except Exception as e:
    print(f"   Could not get phases: {e}")

pyflex.clean()
print("\n" + "=" * 60)
print("Debug complete!")
print("=" * 60)

