<div align="center">

# HIL-RM: **Human-In-the-Loop Robot Manipulation** Training Suites

<p align="center">
  <img src="statics/hil-rm.png" alt="HIL-RM Overview" width="70%">
</p>

**HIL-RM** is a simulation environment developed in
[**GAINS: Leveraging Inconsistent Human Intervention Signals in Reinforcement Learning**](https://gains-hil.github.io/).

[![arXiv](https://img.shields.io/badge/arXiv-2512.24288-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2608.15707)
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg?logo=github&logoColor=white)](https://gains-hil.github.io/)

 [\[🚀 Installation\]](#installation) [\[🔧 AdaptiGraph\]](#adaptigraph) [\[🎮 gym-hil\]](#gym-hil) [\[📄 Citation\]](#citation)

</div>


## Description

This directory contains the **HIL-RM** training suite used in the [GAINS](https://gains-hil.github.io/) project to evaluate human-in-the-loop (HIL) algorithms. It includes four simulation tasks: Arrange-Boxes, Straighten-Rope, Pick-Cube, and Open-Cabinet.

Unlike standard RL benchmarks, **HIL-RM** provides a built-in RL expert for each task that generates intervention actions when a human operator triggers an intervention by pressing the **Space** key. This design enables flexible human interventions during online RL training.

The relationship between **HIL-RM** and [HIL-RL](https://github.com/nuomizai/HIL-RL) is illustrated below:

```text
HIL-RL
├── rl_envs        # Real-world environment wrappers
├── rl_envs_sim    # Simulation environments, including HIL-RM (this project)
└── lerobot        # Algorithms, including SiLRI, GAINS, HIL-SERL, HG-DAgger, etc.
```

**HIL-RM** is the simulation training suite within `rl_envs_sim`, while **HIL-RL** provides the overall framework for both real-world and simulated HIL-RL training.



## Installation

**1.** First, install `gym-hil` by running:

```bash
cd gym-hil && pip install -e . && cd ..
pip install -r requirements.txt
```

**2.** Second, to use the **rope** environment (`sim_rope`), you also need **PyFleX**. You can either:


**Option 1 (pre-built):** **Download our pre-built binaries** from [Google Drive](https://drive.google.com/drive/folders/1cYLhJWheCDNa1hLDB7MafvX4LAqkkmD-?usp=sharing) and place them under `AdaptiGraph/PyFleX/build`. Then, export PyFleX paths in `example/actor_sim.sh`:

```bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYFLEXROOT="${SCRIPT_DIR}/rl_envs_sim/AdaptiGraph/PyFleX"
export PYTHONPATH="${SCRIPT_DIR}/lerobot/src:${PYTHONPATH}"
export PYTHONPATH="${SCRIPT_DIR}/rl_envs_sim/AdaptiGraph:${PYTHONPATH}"
export PYTHONPATH="${SCRIPT_DIR}/rl_envs_sim/AdaptiGraph/src:${PYTHONPATH}"
export PYTHONPATH="${PYFLEXROOT}/bindings/build:${PYTHONPATH}"
export LD_LIBRARY_PATH="${PYFLEXROOT}/external/SDL2-2.0.4/lib/x64:${LD_LIBRARY_PATH}"
```

**Option 2 (build from source):** Follow the PyFleX installation steps in [AdaptiGraph/README.md](./AdaptiGraph/README.md). After successful installation, you should see the message: `PyFleX compiled successfully: pyflex.cpython-310-x86_64-linux-gnu.so`. In `example/actor_sim.sh`, export:

```bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/lerobot/src:${PYTHONPATH}"
export PYTHONPATH="${SCRIPT_DIR}/rl_envs_sim/AdaptiGraph:${PYTHONPATH}"
export PYTHONPATH="${SCRIPT_DIR}/rl_envs_sim/AdaptiGraph/src:${PYTHONPATH}"
```


**3.** Third, download the **expert models** from [Google Drive](https://drive.google.com/drive/folders/1Yua6sUpr2MGq9e28OR74c1_uERtUouWF?usp=sharing) and place them under `rl_envs_sim/expert/` (i.e., `expert/sim_arrange_box`, `expert/sim_open_slidecabinet`, `expert/sim_pick_cube`, `expert/sim_rope`).

**4.** Finally, copy the scripts (`actor_sim.sh` and `learner_sim.sh`) from `example/` to the latest `HIL-RL` project, then run them from the project directory.



Acknowledgement
---
This project is built on two awesome simulation environments:

- **Source repository:** [https://github.com/Boey-li/AdaptiGraph](https://github.com/Boey-li/AdaptiGraph)

- **Source repository:** [https://github.com/huggingface/gym-hil](https://github.com/huggingface/gym-hil)


## Citation

If you find this project useful in your research, please consider cite:

```BibTeX
@article{zhang2026gains,
  title={GAINS: Leveraging Inconsistent Human Intervention Signals in Reinforcement Learning},
  author={Zhang, Xinyi and Zhao, Yinuo and Ren, Pei and Jiang, Lechun and Jin, Huiqian and Sun, Lei and Wu, Dapeng and Che, Zhengping and Liu, Chi Harold and Tang, Jian},
  journal={arXiv preprint arXiv:2608.15707},
  year={2026}
}
```


If you have any questions, feel free to open an issue or email us at `xinyizhang25@bit.edu.cn`.
