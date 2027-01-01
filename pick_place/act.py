"""ACT with state input: a transformer that reads one observation and predicts the next CHUNK actions.

Training is a conditional VAE. A style encoder reads the robot state and the true actions, and
sums up how the chunk is done in a small vector z ~ N(mu, sigma^2). The policy predicts the
actions from the observation and z. The loss is

    L  = mean |a - a_hat| + beta * KL
    KL = -1/2 sum(1 + log sigma^2 - mu^2 - sigma^2)

KL keeps z close to N(0, I), so at test time the policy uses z = 0, the average style.

Attention lets each token gather information from the others. Each head compares queries Q with
keys K, and mixes the values V by how well they match (d is the size of one head):

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V

Attention itself ignores the order of its tokens, so each token gets a position vector. As in
ACT (and DETR), positions are added to the queries and keys of every attention layer, never to
the values. The style encoder uses fixed sine positions:

    P(pos, 2i) = sin(pos / 10000^(2i/d))    P(pos, 2i+1) = cos(pos / 10000^(2i/d))
"""

import torch
from torch import nn

from dataset import CHUNK, DemoDataset

# Settings from the ACT paper and its code
HIDDEN = 512
HEADS = 8
FEEDFORWARD = 3200
ENCODER_LAYERS = 4
DECODER_LAYERS = 1  # the paper says 7, but the official code only uses the first layer's output
LATENT = 32
DROPOUT = 0.1
KL_WEIGHT = 10  # beta

ROBOT = 9  # the first observation numbers, arm and hand; the rest are the cube and target (env.py)


def sine_positions(count):
    """Return fixed position vectors, one row per position."""
    angle = torch.arange(count)[:, None] / 10000 ** (2 * (torch.arange(HIDDEN) // 2) / HIDDEN)
    return torch.where(torch.arange(HIDDEN) % 2 == 0, angle.sin(), angle.cos())


def feed_forward():
    """The network applied to each token on its own, after attention."""
    return nn.Sequential(nn.Linear(HIDDEN, FEEDFORWARD), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(FEEDFORWARD, HIDDEN))


class Attention(nn.Module):
    """Multi-head attention on (batch, tokens, HIDDEN) inputs. Padded keys get no attention."""

    def __init__(self):
        super().__init__()
        self.query, self.key, self.value, self.out = (nn.Linear(HIDDEN, HIDDEN) for _ in range(4))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, query, key, value, padding=None):
        q, k, v = split_heads(self.query(query)), split_heads(self.key(key)), split_heads(self.value(value))
        scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5  # (batch, heads, queries, keys)
        if padding is not None:
            scores = scores.masked_fill(padding[:, None, None, :], float("-inf"))
        mixed = self.dropout(scores.softmax(dim=-1)) @ v
        return self.out(mixed.transpose(1, 2).flatten(2))


def split_heads(x):
    """Cut each token's HIDDEN numbers into HEADS parts: (batch, tokens, HIDDEN) -> (batch, HEADS, tokens, part)."""
    batch, tokens, _ = x.shape
    return x.view(batch, tokens, HEADS, -1).transpose(1, 2)


class EncoderLayer(nn.Module):
    """Self-attention, then the feed-forward network, each added back and normalised."""

    def __init__(self):
        super().__init__()
        self.self_attention = Attention()
        self.feed_forward = feed_forward()
        self.norm1, self.norm2 = nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x, position, padding=None):
        q = k = x + position
        x = self.norm1(x + self.dropout(self.self_attention(q, k, x, padding)))
        return self.norm2(x + self.dropout(self.feed_forward(x)))


class DecoderLayer(nn.Module):
    """Self-attention among the queries, attention to the encoder's output, then the feed-forward network."""

    def __init__(self):
        super().__init__()
        self.self_attention = Attention()
        self.cross_attention = Attention()
        self.feed_forward = feed_forward()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x, query_position, memory, memory_position):
        q = k = x + query_position
        x = self.norm1(x + self.dropout(self.self_attention(q, k, x)))
        q, k = x + query_position, memory + memory_position
        x = self.norm2(x + self.dropout(self.cross_attention(q, k, memory)))
        return self.norm3(x + self.dropout(self.feed_forward(x)))


class Encoder(nn.Module):
    """A stack of encoder layers."""

    def __init__(self, count):
        super().__init__()
        self.layers = nn.ModuleList(EncoderLayer() for _ in range(count))

    def forward(self, x, position, padding=None):
        for layer in self.layers:
            x = layer(x, position, padding)
        return x


class Decoder(nn.Module):
    """A stack of decoder layers, normalised at the end. The queries start from zero."""

    def __init__(self, count):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(count))
        self.norm = nn.LayerNorm(HIDDEN)

    def forward(self, queries, memory, memory_position):
        x = torch.zeros(len(memory), *queries.shape, device=memory.device)
        for layer in self.layers:
            x = layer(x, queries, memory, memory_position)
        return self.norm(x)


class ACT(nn.Module):
    """Action Chunking with Transformers, with the robot and environment state in place of images."""

    def __init__(self, observation_size, action_size):
        super().__init__()
        # Style encoder, only for training: [style, robot, actions] -> mu, log sigma^2
        self.style_token = nn.Parameter(torch.randn(1, 1, HIDDEN))
        self.style_robot = nn.Linear(ROBOT, HIDDEN)
        self.style_actions = nn.Linear(action_size, HIDDEN)
        self.register_buffer("style_position", sine_positions(2 + CHUNK))
        self.style_encoder = Encoder(ENCODER_LAYERS)
        self.style_out = nn.Linear(HIDDEN, 2 * LATENT)

        # Policy: [z, robot, environment] -> CHUNK actions
        self.latent_in = nn.Linear(LATENT, HIDDEN)
        self.robot_in = nn.Linear(ROBOT, HIDDEN)
        self.environment_in = nn.Linear(observation_size - ROBOT, HIDDEN)
        self.position = nn.Parameter(torch.randn(3, HIDDEN))  # learned, one per token
        self.queries = nn.Parameter(torch.randn(CHUNK, HIDDEN))  # learned, one per predicted action
        self.encoder = Encoder(ENCODER_LAYERS)
        self.decoder = Decoder(DECODER_LAYERS)
        self.action_out = nn.Linear(HIDDEN, action_size)

        for weight in [*self.encoder.parameters(), *self.decoder.parameters()]:
            if weight.dim() > 1:
                nn.init.xavier_uniform_(weight)

    def forward(self, observation, actions=None, is_pad=None):
        """Return the predicted chunk, with mu and log sigma^2 of z. Without true actions, z = 0."""
        robot, environment = observation[:, :ROBOT], observation[:, ROBOT:]
        if actions is None:
            mu = log_var = None
            z = observation.new_zeros(len(observation), LATENT)
        else:
            mu, log_var = self.style(robot, actions, is_pad)
            z = mu + torch.exp(log_var / 2) * torch.randn_like(mu)

        tokens = torch.stack([self.latent_in(z), self.robot_in(robot), self.environment_in(environment)], dim=1)
        memory = self.encoder(tokens, self.position)
        return self.action_out(self.decoder(self.queries, memory, self.position)), mu, log_var

    def style(self, robot, actions, is_pad):
        """Return mu and log sigma^2 of z, from the robot state and the true actions."""
        style = self.style_token.expand(len(robot), -1, -1)
        tokens = torch.cat([style, self.style_robot(robot)[:, None], self.style_actions(actions)], dim=1)
        padding = nn.functional.pad(is_pad, (2, 0), value=False)  # the style and robot tokens are never padding
        hidden = self.style_encoder(tokens, self.style_position, padding)
        return self.style_out(hidden[:, 0]).chunk(2, dim=1)


def act_loss(predicted, actions, is_pad, mu, log_var):
    """Return the total loss, the L1 error (padded actions count as zero), and the KL term."""
    l1 = (nn.functional.l1_loss(predicted, actions, reduction="none") * ~is_pad[..., None]).mean()
    kl = (-0.5 * (1 + log_var - mu**2 - log_var.exp())).sum(dim=1).mean()
    return l1 + KL_WEIGHT * kl, l1, kl


def main():
    dataset = DemoDataset()
    samples = [dataset[t] for t in (0, 400, 449)]  # demo 0: no padding, half padding, nearly all padding
    observation, actions, is_pad = (torch.stack(parts) for parts in zip(*samples, strict=True))
    model = ACT(observation.shape[-1], actions.shape[-1])
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")

    predicted, mu, log_var = model(observation, actions, is_pad)
    loss, l1, kl = act_loss(predicted, actions, is_pad, mu, log_var)
    print(f"training: chunk {tuple(predicted.shape)}, loss {loss:.3f} (L1 {l1:.3f}, KL {kl:.3f})")

    model.eval()
    predicted, _, _ = model(observation)
    print(f"test, z = 0: chunk {tuple(predicted.shape)}")


if __name__ == "__main__":
    main()
