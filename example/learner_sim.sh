export PYTHONPATH=$PYTHONPATH:../../lerobot/src/
export PYTHONPATH=$PYTHONPATH:../../../HIL-RL



# task_name=sim_arrange_box
# task_name=sim_open_slidecabinet
task_name=sim_pick_cube
# task_name=sim_rope

mkdir -p experiments/${task_name}
cd experiments/${task_name}

python3 ../../learner.py robot_type@_global_=sim task@_global_=${task_name} policy_type=gains

