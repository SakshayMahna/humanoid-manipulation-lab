# Humanoid Manipulation Lab

Learning bimanual humanoid manipulation, one step at a time: a Unitree G1 in MuJoCo, starting with a one-hand pick and
place learned with ACT (Action Chunking with Transformers).

Blog: **[sakshaymahna.github.io/humanoid-manipulation-lab](https://sakshaymahna.github.io/humanoid-manipulation-lab/)**

## What this is

The goal is manipulation with both hands. The first step uses one arm, to get the whole pipeline working on a simple
task before adding the second.

In this first task, the robot stands at a table, picks up a cube with its right hand and places it on a target. The
base is fixed, so the problem is only about the arm and the hand. A scripted controller will record demonstrations, and
ACT will learn the task from them. The same task will then be learned with reinforcement learning and compared with ACT.

Both hands are Unitree's five-finger Dex2/5: ten joints driven by two motors, one for the thumb and one for the four
fingers.

Status: a scripted controller picks up the cube and places it on the target, and 50 of its runs are saved as
demonstrations. Next is learning from them with ACT.
Planned work is in the [issues](https://github.com/SakshayMahna/humanoid-manipulation-lab/issues).

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Git. The robot models are downloaded into `3p/`:

```bash
git clone --single-branch https://github.com/SakshayMahna/humanoid-manipulation-lab.git
cd humanoid-manipulation-lab

git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git 3p/mujoco_menagerie
git -C 3p/mujoco_menagerie sparse-checkout set unitree_g1

git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros.git 3p/unitree_ros
git -C 3p/unitree_ros sparse-checkout set robots/dexterous_hand_description

uv run python pick_place/scene.py              # look at the scene
uv run python pick_place/run_scripted.py       # watch the scripted pick and place
uv run python pick_place/evaluate_scripted.py  # measure its success rate
uv run python pick_place/reachability.py       # map where the arm can reach
uv run python pick_place/record_demos.py       # save 50 demonstrations to data/demos.npz
uv run python pick_place/replay_demo.py        # replay one, check it matches, and watch it
```

In the viewer, `[` and `]` switch cameras and Backspace restarts. In `scene.py`, set `hand_right_thumb` and
`hand_right_fingers` to 0.3 to close the right hand and -0.3 to open it. The left hand has the same two.

To check and format the code: `uv run ruff check` and `uv run ruff format`.

## Repository layout

| Path | Contents |
|---|---|
| [`pick_place/`](pick_place/) | The pick-and-place task |
| [`docs` branch](https://github.com/SakshayMahna/humanoid-manipulation-lab/tree/docs) | The blog (Jekyll, GitHub Pages) and the scripts that record its images |

To work on the blog or run its scripts, check out the `docs` branch into `docs/`:

```bash
git fetch origin docs:docs
git worktree add docs docs
```

## Related

- [humanoid-walking-lab](https://github.com/SakshayMahna/humanoid-walking-lab): the same G1, learning to walk.
- [bigym2-state-baselines](https://github.com/SakshayMahna/bigym2-state-baselines): state-based ACT baselines on
  BiGym 2.0.

## Credits

- [MuJoCo](https://github.com/google-deepmind/mujoco) and
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): the simulator and the G1 model.
- [Unitree](https://github.com/unitreerobotics): the Dex2/5 hand model, and the motor values from their simulator.
- [ACT](https://github.com/tonyzhaozh/act): the learning method.
- Claude (Anthropic) was used as a tutor and code reviewer, and to write helper scripts.

## License

[BSD 3-Clause](LICENSE) for the code in this repository. Third-party code keeps its own license.
