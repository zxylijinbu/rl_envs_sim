SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/lerobot/src:${PYTHONPATH}"
export PYTHONPATH="${SCRIPT_DIR}/rl_envs_sim/AdaptiGraph:${PYTHONPATH}"
export PYTHONPATH="${SCRIPT_DIR}/rl_envs_sim/AdaptiGraph/src:${PYTHONPATH}"
export PYFLEXROOT="${SCRIPT_DIR}/rl_envs_sim/AdaptiGraph/PyFleX"
export LD_LIBRARY_PATH="${PYFLEXROOT}/external/SDL2-2.0.4/lib/x64:${LD_LIBRARY_PATH}"
export PYTHONPATH="${PYFLEXROOT}/bindings/build:${PYTHONPATH}"

export MUJOCO_GL=egl
export EGL_GPU=0
export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export OPENCV_IO_ENABLE_OPENEXR=0
export OMP_NUM_THREADS=1

# task_name=sim_arrange_box
# task_name=sim_open_slidecabinet
task_name=sim_pick_cube
# task_name=sim_rope
mkdir -p experiments/${task_name}
cd experiments/${task_name}


python3 ../../actor.py robot_type@_global_=sim task@_global_=${task_name} policy_type=gains