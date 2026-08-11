# Simulation Environments (`rl_envs_sim`)

本目录包含 HIL-RL 仿真训练所用的仿真环境代码，来源如下。

## Contents

| 子目录 | 来源 | 说明 |
|--------|------|------|
| [`AdaptiGraph/`](./AdaptiGraph) | UIUC / Columbia | 可变形物体操作的图神经网络动力学与仿真环境 |
| [`gym-hil/`](./gym-hil) | Hugging Face | Human-In-the-Loop (HIL) 强化学习 Gymnasium 仿真环境 |

---

## AdaptiGraph

**AdaptiGraph** 是 UIUC / Columbia 的研究项目（Kaifeng Zhang, Baoyu Li, Kris Hauser, Yunzhu Li），发表于 RSS 2024。

- **Source repository:** [https://github.com/Boey-li/AdaptiGraph](https://github.com/Boey-li/AdaptiGraph)
- **Project page:** [https://robopil.github.io/adaptigraph/](https://robopil.github.io/adaptigraph/)
- **Paper / ArXiv:** [https://arxiv.org/abs/2407.07889](https://arxiv.org/abs/2407.07889)

### Citation

```bibtex
@inproceedings{zhang2024adaptigraph,
  title={AdaptiGraph: Material-Adaptive Graph-Based Neural Dynamics for Robotic Manipulation},
  author={Zhang, Kaifeng and Li, Baoyu and Hauser, Kris and Li, Yunzhu},
  booktitle={Proceedings of Robotics: Science and Systems (RSS)},
  year={2024}
}
```

---

## gym-hil

**gym-hil** 来自 Hugging Face，提供与 [LeRobot](https://github.com/huggingface/lerobot) 兼容的 Human-In-the-Loop 强化学习 Gymnasium 仿真环境。

- **Source repository:** [https://github.com/huggingface/gym-hil](https://github.com/huggingface/gym-hil)
- **PyPI:** [https://pypi.org/project/gym-hil/](https://pypi.org/project/gym-hil/)

相关方法与 HIL-SERL 论文：

### Citation

```bibtex
@article{luo2024precise,
  title={Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning},
  author={Luo, Jianlan and Xu, Charles and Wu, Jeffrey and Levine, Sergey},
  journal={arXiv preprint arXiv:2410.21845},
  year={2024}
}
```

---

## License

请分别遵循各上游仓库的原始许可证（见各子目录内的 `LICENSE` / `README`）。
