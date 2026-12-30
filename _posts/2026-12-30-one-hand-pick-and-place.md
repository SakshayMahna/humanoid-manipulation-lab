---
title: "Week 1 — One-Hand Pick and Place"
excerpt: "A Unitree G1 with five-finger hands in MuJoCo: fitting the hand, getting a grasp that looks real, inverse kinematics from scratch, mapping where the arm can reach, and recording 50 demonstrations to learn from."
categories: blog
header:
  overlay_image: /assets/images/week-1/banner.png
  overlay_filter: 0.4
  teaser: /assets/images/week-1/banner.png
---

## Why I'm doing this

In my [last project](https://sakshaymahna.github.io/humanoid-walking-lab/) I made a Unitree G1 walk, to understand how a learned policy controls a humanoid. In this one I move to the hands. **The goal is a humanoid that manipulates objects with both hands**, and, as before, I want to understand every piece that makes it work.

I'm starting with one hand, on the simplest task I could think of: **the robot stands at a table, picks up a cube with its right hand, and puts it down on a green target.**

<video autoplay loop muted playsinline width="100%" aria-label="The G1 picks up the red cube with its right hand and places it on the green target">
  <source src="{{ '/assets/videos/pick_place_right.mp4' | relative_url }}" type="video/mp4">
</video>

Everything runs in plain [MuJoCo](https://mujoco.org). The code is in the [project repository](https://github.com/SakshayMahna/humanoid-manipulation-lab), in the [`pick_place/`](https://github.com/SakshayMahna/humanoid-manipulation-lab/tree/main/pick_place) folder.

## The plan

The robot in the video doesn't learn anything yet; it follows a script I wrote. The script is the first step of the plan:

1. **A scripted controller** does the task and records **demonstrations**: what the robot saw and what it did, every 20 ms. That's this post.
2. **ACT** (Action Chunking with Transformers) [[1]](#references) learns the task from those demonstrations. This is imitation learning: copy the expert.
3. **Reinforcement learning** improves on ACT. The main idea is a small *residual* policy that learns corrections on top of a frozen ACT. For comparison, I'll also train RL from scratch on the same task.
4. **Both arms**, on a task that needs two hands.

Throughout, the policy gets the **state**: the joint angles and the cube's position, read directly from the simulator. A real robot would need a camera to find the cube, and I'll add vision once the rest of the pipeline works. The task also stays small, so that the methods can be compared on it fairly.

## The robot

### A fixed G1

The G1 model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1). It's a full humanoid with 29 joints, but for now the legs don't matter. I removed the floating joint that lets the pelvis move, so the robot stands fixed in place, and the problem is only about the arm and the hand. Each arm has 7 joints: 3 at the shoulder, 1 at the elbow and 3 at the wrist.

All the editing happens in Python with `MjSpec`, which changes a model before it's compiled ([`robot.py`](https://github.com/SakshayMahna/humanoid-manipulation-lab/blob/main/pick_place/robot.py)):

```python
def fix_base(spec):
    """Fix the pelvis in place."""
    for key in list(spec.keys):
        spec.delete(key)
    spec.delete(spec.joint("floating_base_joint"))
```

### A five-finger hand

The Menagerie G1 ends in rubber hands that can't grip anything. Unitree sells several hands for the G1, and I picked the **[Dex2/5](https://www.unitree.com/Dex2-5)**. It has five fingers and **10 joints**, two in each finger, but only **2 motors**: one closes the thumb, and one closes all four fingers together. Two commands are easy for a policy to learn, and the hand still looks and grips like a human one.

Unitree publishes the hand's model, so I removed the rubber hand and attached the Dex2/5 to the last wrist link. The left hand is the right hand mirrored.

The model file has the 10 joints but says nothing about how 2 motors drive them. My first attempt locked the joints of a finger rigidly together, so they all bent at once. That's wrong: when one finger touches the cube, it should stop while the others keep closing. MuJoCo has a better tool for this, a **tendon**. It works like the tendons in your own hand: a cord runs through several joints, and pulling it applies torque to each of them. It adds no new motion, only a way to share one motor's torque.

```python
tendon = spec.add_tendon(name=name)
for part in parts:
    joint = spec.joint(f"hand_{self.side}_{part}_joint")
    closing = np.sign(sum(joint.range))  # open at 0, closed at the other limit
    share = TIP_SHARE if part.endswith("2") else 1
    tendon.wrap_joint(joint.name, closing * gain * share)
```

The motors are torque-controlled, up to ±0.3 Nm as on the real hand. The gains and joint damping come from [Unitree's own simulator](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/main/robots/dex2_5_hand.py). With them, the hand closes in 0.44 s, close to the 0.5 s in Unitree's spec. `TIP_SHARE` is the one value I couldn't find anywhere; more on it below.

![The Dex2/5 hand opening and closing]({{ '/assets/images/week-1/hand_open_close.gif' | relative_url }})

![The hand holding a cube, lifting it, and dropping it on a stand]({{ '/assets/images/week-1/hand_hold_and_drop.gif' | relative_url }})

### A softer arm

Each arm joint gets a target angle, and its motor turns that into torque. This is PD control, plus a torque that holds the arm up against its own weight:

$$
\tau = k_p\,(q_\text{target} - q) - k_d\,\dot q + \tau_\text{gravity}
$$

Menagerie's G1 uses $$k_p = 500$$ for every joint, so the arm goes almost exactly where it's told. The real robot is much softer. Unitree's [teleoperation code](https://github.com/unitreerobotics/xr_teleoperate) uses $$k_p = 80$$, $$k_d = 3$$ for the shoulder and elbow, and $$k_p = 40$$, $$k_d = 1.5$$ for the wrist. Pushed with 1 Nm, the stiff joint gives way by about 0.1°, the soft wrist by about 1.4°.

I switched to Unitree's values before recording anything. ACT learns from how the arm moves, and with the stiff arm it would learn that the arm goes exactly where it's told, which isn't true on the real G1. Changing the gains later would mean recording and training again.

The last term, $$\tau_\text{gravity}$$, is also what the real robot does. Unitree's controller works out the torque that gravity needs for each joint from a model of the arm, and adds it to the motor command. Without it, the soft arm would hang below every target. In MuJoCo this is `gravcomp`, and with the joint setting `actgravcomp` the torque goes through the motors, so it counts against their 25 Nm limit as on the real robot. The cube's weight is not cancelled, so the arm feels it when it lifts the cube.

## The scene

The scene is a table, a 5 cm cube of 50 g, and a green target circle with a 5 cm radius ([`scene.py`](https://github.com/SakshayMahna/humanoid-manipulation-lab/blob/main/pick_place/scene.py)). The target is only a marker, so the hand and cube pass through it. At every reset the cube starts somewhere in a 10 cm square in front of the right hand, turned by up to 20° either way. The reason for 20° is in the section on reachability.

The task counts as done when the cube rests on the table inside the target circle, and nothing else touches it ([`env.py`](https://github.com/SakshayMahna/humanoid-manipulation-lab/blob/main/pick_place/env.py)).

## Inverse kinematics

To pick up the cube, I know where the hand should go: above the cube, palm down, fingers tilted towards the table. The arm takes 7 joint angles. **Inverse kinematics** (IK) is the step from one to the other.

Going from angles to the hand is easy: given the 7 angles, MuJoCo computes where the hand is. That's *forward kinematics*. For this arm there is no simple formula for the other direction, so IK starts from a guess, measures how far off the hand is, and corrects the guess, repeating until the hand is close enough. The solver is under 70 lines in [`ik.py`](https://github.com/SakshayMahna/humanoid-manipulation-lab/blob/main/pick_place/ik.py), using only MuJoCo and NumPy.

### How far off is the hand?

The hand's pose has 6 numbers: 3 for its position and 3 for its rotation. So the error $$e$$ has 6 numbers too:

- **Position:** target position minus hand position.
- **Rotation:** the rotation still needed to turn the hand to the target, written as an axis times an angle.

```python
def error(self, position, rotation):
    """Return e: 3 position values, then 3 rotation values (axis times angle)."""
    rotation_left = rotation @ self.data.site_xmat[self.site].reshape(3, 3).T
    quat, rotation_error = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, rotation_left.flatten())
    mujoco.mju_quat2Vel(rotation_error, quat, 1)
    return np.concatenate([position - self.data.site_xpos[self.site], rotation_error])
```

### Which way to turn the joints?

The **Jacobian** $$J$$ says how the hand moves when each joint turns a little. It has one column per joint, so for the arm it's 6 × 7. Column 4, for example, says how the hand's 6 numbers change per radian of elbow turn. MuJoCo computes it with `mj_jacSite`.

For small turns $$\Delta q$$, the hand moves by $$J\,\Delta q$$. We want it to move by $$e$$, so we need:

$$
J\,\Delta q = e
$$

That's 6 equations with 7 unknowns. With one joint more than the pose needs, there are many solutions. Hold your hand still on a table and you can still swing your elbow up and down: that's the extra freedom. My IK doesn't use it. It picks the smallest turn at every step, and that's enough for this task.

The smallest turn is the plain least-squares answer, but it fails when the arm is nearly straight. There, some hand motions need very large joint turns, and the steps become huge and unstable. The usual fix is **damping**, which also penalises large turns.

<div class="notice--info" markdown="1">

**Damped least squares**

Find the $$\Delta q$$ that gets the hand closest to the target, without large turns:

$$
\min_{\Delta q}\; \lVert J\,\Delta q - e \rVert^2 + d^2 \lVert \Delta q \rVert^2
$$

Setting the derivative to zero gives

$$
\Delta q = (J^\top J + d^2 I)^{-1} J^\top e = J^\top (J J^\top + d^2 I)^{-1} e
$$

Both forms are equal. The second one only solves a 6 × 6 system instead of 7 × 7.

When $$JJ^\top$$ is nearly singular (a straight arm), dividing by it would blow up. The $$d^2 I$$ term keeps it away from zero. I use $$d = 0.05$$, which keeps the steps small near a straight arm and barely changes the answer elsewhere.

</div>

### Repeat until close

$$J\,\Delta q = e$$ is only true for small turns, so one step doesn't land on the target. The solver repeats: compute the error, take a step, and check again.

```python
for _ in range(MAX_STEPS):
    mujoco.mj_kinematics(self.model, self.data)
    mujoco.mj_comPos(self.model, self.data)

    e = self.error(position, rotation)
    if np.linalg.norm(e[:3]) < POSITION_TOLERANCE and np.linalg.norm(e[3:]) < ROTATION_TOLERANCE:
        return self.data.qpos[self.angles].copy()

    J = self.jacobian()
    dq = J.T @ np.linalg.solve(J @ J.T + DAMPING**2 * np.eye(6), e)
    dq = np.clip(dq, -MAX_TURN, MAX_TURN)
    self.data.qpos[self.angles] = np.clip(self.data.qpos[self.angles] + dq, self.low, self.high)

return None
```

Three details:

- Each step turns a joint by at most 0.2 rad, and every angle stays inside the joint's limits.
- The solver stops when the hand is within 1 mm and about 0.6° of the target. If it isn't there after 200 steps, it gives up and returns `None`: **the pose is out of reach**. The reachability map later in this post is built on this.
- IK works on its own copy of the simulation data, so solving never moves the real robot.

### From poses to motion

The scripted controller is a list of 9 hand poses, each with a duration and the two hand torques ([`scripted_policy.py`](https://github.com/SakshayMahna/humanoid-manipulation-lab/blob/main/pick_place/scripted_policy.py)):

| Step | Hand | Thumb and fingers | Seconds |
|---|---|---|---|
| 1 | 15 cm above the cube | open | 1.5 |
| 2 | down to the cube | open | 1.0 |
| 3 | stay | close gently | 0.6 |
| 4 | stay | squeeze | 0.8 |
| 5 | lift | closed | 1.0 |
| 6 | 15 cm above the target | closed | 1.5 |
| 7 | down | closed | 1.0 |
| 8 | stay | open | 0.6 |
| 9 | lift away | open | 1.0 |

IK turns each pose into 7 joint angles. Between two of them, the arm follows a smooth curve:

$$
q(t) = q_0 + b(t)\,(q_1 - q_0), \qquad b(t) = 3t^2 - 2t^3
$$

with $$t$$ going from 0 to 1. This $$b$$ is the simplest curve that starts at 0, ends at 1, and has zero speed at both ends, so the arm starts and stops without a jerk. The whole task takes 9 s, which is **450 actions** at 50 per second.

## Getting a real grasp

The first version of the script put 50 out of 50 cubes on the target, but the grasp in the videos didn't look like a real one. The fingers closed before the thumb, pushed the cube round, and held it by its corners. I only saw this by watching the videos closely; the success rate gave no sign of it.

The softer arm gains made it show up in the numbers as well, with success dropping to 72 out of 100. When the cube was turned, the thumb tip came down on top of it. The stiff arm had pushed the thumb past the cube, so those runs still succeeded. The soft arm stopped about 5 cm too high and closed without the cube. On a real robot, pushing through like the stiff arm did could damage the hand or the object.

In my next attempt the fingers held the cube properly, but the thumb folded shut against its joint limit. The cause turned out to be in the hand model, not in the motion.

**Each finger is pulled by one tendon through two joints.** Unitree's simulator pulls both joints equally. When a fingertip presses on the cube, the end joint is closer to the contact, so it needs less torque to hold still than the first joint does. With equal pull, the end joint has more torque than it needs, and it keeps curling until it reaches its limit, so the finger folds up instead of pressing on the cube. I tried 960 combinations of hand position and torque with equal pull, and none of them gave a proper grasp. With the end joints pulled at **40% of the first joints**, many did. That's `TIP_SHARE = 0.4`. It's my own estimate, not a published figure, and it would need checking on a real hand.

The rest was lining the hand up with the cube:

- **The hand turns with the cube**, so the thumb and fingers press on flat sides, not corners.
- **The thumb and fingers close together**, gently at first (0.1 Nm), then squeeze (0.3 Nm). Closing gently first keeps them from shoving the cube before both sides touch it.
- **The hand sits 1 cm further back**, so the thumb comes down beside the cube instead of on top of it.
- **The cube is put down 1.5 cm further forward**, because it ends up sitting a little nearer the palm than the point I aim with.

<video autoplay loop muted playsinline width="100%" aria-label="Four grasps, each seen from the front and the side: the thumb stays straight along one side and the fingers press on the other">
  <source src="{{ '/assets/videos/proper_grasp.mp4' | relative_url }}" type="video/mp4">
</video>

Now the thumb stays straight along one side of the cube, and three fingers press flat on the other. The little finger has nothing to press on, since the cube is narrower than the hand, so it curls up beside it. On 400 new cubes per arm, the grasp looked right in 388 (right arm) and 386 (left arm).

Getting these numbers right also taught me to test more carefully. At first I picked a value for where to put the cube down by trying it on the same 40 cubes until all 40 landed on the target. On new cubes, it missed more often: the value suited those 40 cubes, not cubes in general. So the final values were chosen on many random cubes, and then checked on 400 new ones that weren't used for choosing them.

## Where can the arm reach?

Turning the hand with the cube raised a new question: the wrist has joint limits, so how far can the cube be turned before the arm can no longer follow?

IK already answers this. If any of the 9 poses has no solution, the task is out of reach. So I tried the whole plan on a grid of spots on the table, 2 cm apart, each with 7 cube turns from -45° to 45° ([`reachability.py`](https://github.com/SakshayMahna/humanoid-manipulation-lab/blob/main/pick_place/reachability.py)). This checks only the joint angles, not collisions, so it's fast.

![A map of the table: how many of 7 cube turns the right arm can follow at each spot]({{ '/assets/images/week-1/reachability_map.png' | relative_url }})

Each cell counts how many of the 7 turns the arm can fully follow. The dark cells, with all 7, are only a small patch. Further forward the arm runs out of length, and the counts also drop towards the robot's middle and far out to its right. Even inside the start square, some spots manage only 5 of the 7 turns.

Then I turned it around: for each turn, what share of the start square can the arm reach?

![The share of the start area the right arm can reach, for each cube turn]({{ '/assets/images/week-1/reachability_turns.png' | relative_url }})

Up to 20° either way, the arm reaches **every** spot in the start square. Beyond that it falls off, to 75% at 45° and 53% at -45°. So the cube now starts with a turn of **at most 20°**. As a check, I sampled 3,000 random starts within ±20°, and IK reached all of them. In the full simulation, 400 out of 400 succeeded.

The other choice was to keep turns up to 45°, and turn the hand only part of the way when the arm can't follow. My script did that for a while. It gives a harder and more varied task, but the grasps at large turns aren't flat any more. I chose flat grasps and a smaller range, and the script got simpler too.

## Recording demonstrations

The script now works on every start in the area, so it can be recorded. Every 20 ms, a demonstration saves what the robot observed and what it did ([`record_demos.py`](https://github.com/SakshayMahna/humanoid-manipulation-lab/blob/main/pick_place/record_demos.py)).

**The observation** is 16 numbers:

| Numbers | What |
|---|---|
| 7 | arm joint angles |
| 2 | how far the thumb and finger tendons have closed |
| 3 | cube position |
| 2 | cube turn, as $$\sin 4\theta$$ and $$\cos 4\theta$$ |
| 2 | target position |

The cube's turn needed some care. A cube looks the same after every quarter turn, so its turn wraps around: just past 45° it reads -45°. That jump would confuse a network, because two nearly identical cubes would get very different numbers. The sine and cosine of 4 times the angle change smoothly instead, and come back to the same values every 90°.

**The action** is 9 numbers: the 7 target angles for the arm, and the 2 torques for the thumb and fingers.

The action is what the controller **commands**, and the observation is what the simulator **measures**, after the PD control has moved the arm. With the soft arm they differ: one step after a command, the arm is typically 0.6° away from it, and up to 3.4°. ACT has to learn with that gap, as it would on a real robot.

```python
for action in actions:
    observations.append(observation)  # what the robot sees before it acts
    states.append(np.concatenate([env.data.qpos, env.data.qvel]))
    observation = env.step(action)
return (observations, actions, states) if env.success() else None
```

Each observation is saved **before** its action, so each pair means "after seeing this, do that", which is the form ACT learns from. The full simulator state is saved too, so any moment can be replayed and filmed. Only runs that succeed are kept. In practice, all 50 runs succeeded, so none were thrown away.

The random starts use seeds from 1000 upwards. Seeds below 1000 are kept for testing, so the learned policy will be tested on cubes it has never seen.

To check the file, I replayed the saved actions from the saved starts ([`replay_demo.py`](https://github.com/SakshayMahna/humanoid-manipulation-lab/blob/main/pick_place/replay_demo.py)). The observations came out **exactly** the same, with a difference of 0. MuJoCo is deterministic, so the same start and the same actions always give the same run.

<video autoplay loop muted playsinline width="100%" aria-label="Four of the recorded demonstrations, from the four corners of the start area">
  <source src="{{ '/assets/videos/demo_collage.mp4' | relative_url }}" type="video/mp4">
</video>

These are four of the 50, one from each corner of the start area, with the largest turns. The dataset is 50 runs of 450 steps, about 22 MB.

All of these demonstrations are clean. They come from one script, so the hand always moves the same way, and no run recovers from a mistake. This is a known weakness of imitation learning: if the policy drifts somewhere the expert never went, it has nothing to copy. I'm keeping it this way for now, because it gives a simple starting point for ACT and leaves room for RL to improve on it. Adding variety and recoveries is [an open issue](https://github.com/SakshayMahna/humanoid-manipulation-lab/issues/14).

## What's next

Next week is ACT. It reads one observation and predicts the next chunk of actions at once, not just the next single one. The 50 demonstrations become pairs of "this observation, then these actions", and the question is whether a network trained on them can pick up cubes it has never seen.

## References

1. T. Z. Zhao, V. Kumar, S. Levine and C. Finn, "[Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705)", *Robotics: Science and Systems (RSS)*, 2023. This is the paper that introduced ACT. Project page: [tonyzhaozh.github.io/aloha](https://tonyzhaozh.github.io/aloha/).
