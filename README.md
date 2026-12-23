# CLaD: Planning with Grounded Foresight via Cross-Modal Latent Dynamics

[[Project page](https://andrewwwj.github.io/CLaD/)]

🔥 **CLaD has been accepted by CVPR 2026 as a Highlight**

## Installation

Requires Linux, an NVIDIA GPU (CUDA 12.1) and [uv](https://docs.astral.sh/uv/).

```bash
git clone -b main https://github.com/andrewwwj/CLaD.git && cd CLaD
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
git clone https://github.com/2toinf/DecisionNCE.git
touch LIBERO/config.yaml   # skips LIBERO's interactive setup
uv sync
source .venv/bin/activate
```

Download the [DecisionNCE (Robo-MUTUAL) checkpoint](https://drive.google.com/file/d/1_bvhXUzWYWhg7bUANhDRB9Zq09wKcjB1/view?usp=drive_link) and save it as `~/.cache/DecisionNCE/DecisionNCE-T`.

## Dataset

Download the [preprocessed data](https://drive.google.com/drive/folders/1cmJNChezV--pfy1UgmJfTCT3W-7MCd6Z?usp=sharing) and place it **next to** the repository:

```
<parent>/
├── CLaD/
└── datasets/libero_10/<task>_demo/demo_*.hdf5
```

To build it from the raw LIBERO demos instead, set `base_dir` and `save_base_dir` in `utils/hdf52hdf5.py`, then:

```bash
export PYTHONPATH=.:LIBERO LIBERO_CONFIG_PATH=LIBERO MUJOCO_GL=egl
python datasets/libero/regenerate_libero.py --libero_task libero_10 --libero_datapath <raw_dir> --regenerate_path <base_dir_parent>
python utils/hdf52hdf5.py --libero_task libero_10
```

## Training

Run from the repository root. Add `--dry-run` for a quick check.

```bash
bash scripts/run_all.sh --planner --policy --benchmark libero_10
```

Outputs go to `logs/<benchmark>/<date>_exp/{planner,policy}`. To train only the policy, set `PLANNER_EXP_DIR` in `scripts/run_all.sh` to an existing experiment and pass `--policy`.

## Evaluation

```bash
export PYTHONPATH=LIBERO:DecisionNCE LIBERO_CONFIG_PATH=LIBERO MUJOCO_GL=egl
python eval.py --benchmark libero_10 --task_name libero_10 --num_episodes 10 \
    --ckpt_path logs/libero_10/<exp>/policy
```

## Citation

```bibtex
@misc{jeong2026clad,
  title  = {CLaD: Planning with Grounded Foresight via Cross-Modal Latent Dynamics},
  author = {Jeong, Andrew and Kim, Jaemin and Lee, Sebin and Yoon, Sung-Eui},
  year   = {2026},
}
```
