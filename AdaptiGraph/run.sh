#!/bin/bash

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hil-serl

# # 加载 PyFleX 环境变量
# export PYFLEXROOT=/home/linda/Dev/sim/AdaptiGraph/PyFleX
# export PYTHONPATH=${PYFLEXROOT}/bindings/build:$PYTHONPATH
# export LD_LIBRARY_PATH=${PYFLEXROOT}/external/SDL2-2.0.4/lib/x64:$LD_LIBRARY_PATH

# 进入 src 目录
cd /home/linda/Dev/sim/AdaptiGraph/src

# 运行 rope 场景 demo
# 参数说明：
#   --obj rope           : 场景类型（rope/granular/cloth）
#   --num_episodes 3     : 运行3个episode
#   --num_steps 5        : 每个episode运行5步
#   --camera_view 1      : 相机视角
#   --save_video         : 保存视频
#   --headless           : 无窗口模式（可选）
PYTHONPATH="${PWD}:${PYTHONPATH}" python sim/demo_env.py \
    --obj rope \
    --num_episodes 3 \
    --num_steps 5 \
    --camera_view 1
