"""The demonstrations as training pairs for ACT: one observation, then the next chunk of actions.

Every number is scaled with its mean and spread over the demos:

    x_scaled = (x - mean) / max(std, 0.01)

The 0.01 keeps numbers that never change, such as the target position, from being divided by zero.
Near the end of a demo fewer than CHUNK actions are left. The chunk is padded with zeros, and a
mask marks the padding, so the loss can leave it out.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from record_demos import FILE

CHUNK = 100  # actions per prediction, 2 s at 50 Hz
MIN_STD = 0.01


class Normalizer:
    """Scales numbers to mean 0 and spread 1, and back."""

    def __init__(self, data):
        flat = data.reshape(-1, data.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = np.maximum(flat.std(axis=0), MIN_STD)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def unnormalize(self, x):
        return x * self.std + self.mean


class DemoDataset(Dataset):
    """Every step of every demo: its observation, the next CHUNK actions, and which of them are padding."""

    def __init__(self, demo_ids=None, file=FILE):
        demos = np.load(file)
        observations, actions = demos["observations"], demos["actions"]
        if demo_ids is not None:
            observations, actions = observations[demo_ids], actions[demo_ids]

        self.observation_normalizer = Normalizer(observations)
        self.action_normalizer = Normalizer(actions)
        self.observations = self.observation_normalizer.normalize(observations).astype(np.float32)
        actions = self.action_normalizer.normalize(actions).astype(np.float32)

        count, self.steps, size = actions.shape
        padding = np.zeros((count, CHUNK - 1, size), dtype=np.float32)
        self.actions = np.concatenate([actions, padding], axis=1)  # pad once, so every chunk is a plain slice

    def __len__(self):
        return len(self.observations) * self.steps

    def __getitem__(self, index):
        demo, t = divmod(index, self.steps)
        chunk = self.actions[demo, t : t + CHUNK]
        is_pad = np.arange(t, t + CHUNK) >= self.steps
        return torch.from_numpy(self.observations[demo, t]), torch.from_numpy(chunk), torch.from_numpy(is_pad)


def main():
    dataset = DemoDataset()
    print(f"{len(dataset)} pairs")
    for t in (0, 350, 400, 449):
        observation, chunk, is_pad = dataset[t]  # demo 0
        print(f"step {t}: observation {tuple(observation.shape)}, chunk {tuple(chunk.shape)}, padded {is_pad.sum()}")

    scaled = dataset.observations.reshape(-1, dataset.observations.shape[-1])
    print("scaled observations: mean", scaled.mean(axis=0).round(2), "std", scaled.std(axis=0).round(2))


if __name__ == "__main__":
    main()
