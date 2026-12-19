# Humanoid Manipulation Lab

Learning bimanual humanoid manipulation with reinforcement learning: a Unitree G1 in MuJoCo, from one-hand
pick-and-place to handovers between the two hands.

Blog: **[sakshaymahna.github.io/humanoid-manipulation-lab](https://sakshaymahna.github.io/humanoid-manipulation-lab/)**

## What this is

The question is what makes two-handed humanoid manipulation learnable by RL without demonstrations. The test
task is colour sorting: the G1 stands at a table with a red or blue cube on its left or right, and puts each
cube on the pad of its colour (red on the right, blue on the left). Each arm reaches only its own half of the
table, so a cube that has to cross sides must be handed from one hand to the other. Two of the four cases
need a handover, and the policy has to work out which.

The work goes in stages: one hand, then handovers, then the full sorting task, with curriculum methods and
reward designs compared under the same budget. A scripted controller gives an imitation-learning baseline.

Status: just started. The first step is building the sorting task.

## Repository layout

| Path | Contents |
|---|---|
| [`docs/`](docs/) | The blog (Jekyll, GitHub Pages) |

## Related

- [humanoid-walking-lab](https://github.com/SakshayMahna/humanoid-walking-lab): the same G1, learning to walk.
- [bigym2-state-baselines](https://github.com/SakshayMahna/bigym2-state-baselines): state-based ACT
  baselines on BiGym 2.0, the imitation-learning reference for this work.

## Credits

- [BiGym 2.0](https://github.com/swirl-uk/BiGym2) (Apache-2.0): the G1 environment and walking controller
  this work builds on.
- [MuJoCo](https://github.com/google-deepmind/mujoco).
- Claude (Anthropic) was used as a tutor and code reviewer.

## License

[MIT](LICENSE) for the code in this repository. Third-party code keeps its own license.
