"""
Test if the problem is in how we reshape the data
"""
import numpy as np
import sys
sys.path.append('/home/linda/Dev/sim/AdaptiGraph/src')

import pyflex
from sim.sim_env.scenes import rope_scene

print("Initializing PyFlex...")
pyflex.init(True)  # headless=True

print("Creating rope scene...")
scene_params, _ = rope_scene()
zeros = np.array([0])
pyflex.set_scene(26, scene_params, zeros, zeros, zeros, zeros, 0)

for _ in range(5):
    pyflex.step()

print("\n=== TEST 1: Default get_positions ===")
pos1 = pyflex.get_positions()
print(f"Shape: {pos1.shape}, Size: {pos1.size}")
print(f"First 12 values: {pos1[:12]}")
print(f"First 3 particles (x,y,z,w):")
for i in range(3):
    print(f"  Particle {i}: {pos1[i]}")

print("\n=== TEST 2: Extract xyz coordinates ===")
particles_xyz = pos1[:, :3]
print(f"Shape after extracting xyz: {particles_xyz.shape}")
print(f"First 3 particles (x,y,z only):")
for i in range(3):
    print(f"  Particle {i}: {particles_xyz[i]}")

print("\n=== TEST 3: Check array properties ===")
n_particles = pos1.shape[0]
print(f"Number of particles: {n_particles}")
print(f"First 3 particles:")
for i in range(3):
    print(f"  Particle {i}: x={pos1[i,0]:.4f}, y={pos1[i,1]:.4f}, z={pos1[i,2]:.4f}, w={pos1[i,3]:.4f}")

print("\n=== TEST 4: Check array memory layout ===")
print(f"Array strides: {pos1.strides}")
print(f"Is C-contiguous: {pos1.flags['C_CONTIGUOUS']}")
print(f"Is Fortran-contiguous: {pos1.flags['F_CONTIGUOUS']}")
print(f"Expected stride for proper 2D array: {pos1.strides} (should NOT be (0,))")

print("\n=== TEST 5: Verify unique positions ===")
particles_xyz = pos1[:, :3]
print(f"Position ranges:")
print(f"  X: [{particles_xyz[:, 0].min():.4f}, {particles_xyz[:, 0].max():.4f}]")
print(f"  Y: [{particles_xyz[:, 1].min():.4f}, {particles_xyz[:, 1].max():.4f}]")
print(f"  Z: [{particles_xyz[:, 2].min():.4f}, {particles_xyz[:, 2].max():.4f}]")
print(f"Unique X values: {len(np.unique(particles_xyz[:, 0]))}")
print(f"Unique Y values: {len(np.unique(particles_xyz[:, 1]))}")
print(f"Unique Z values: {len(np.unique(particles_xyz[:, 2]))}")

if len(np.unique(particles_xyz[:, 0])) > 1 and len(np.unique(particles_xyz[:, 1])) > 1:
    print("\n✅ SUCCESS: Particles have different positions! Bug is FIXED!")
else:
    print("\n❌ FAILED: All particles still have identical coordinates")

pyflex.clean()
print("\nDone!")

