import argparse

import torch
from torch import nn
from torch.nn import functional as F

from .attention import CausalGQAttention


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        mean_square = x.square().mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_square + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, width, hidden_width):
        super().__init__()
        self.gate = nn.Linear(width, hidden_width, bias=False)
        self.up = nn.Linear(width, hidden_width, bias=False)
        self.down = nn.Linear(hidden_width, width, bias=False)

    def forward(self, x):
        gated = F.silu(self.gate(x)) * self.up(x)
        return self.down(gated)

class DecoderBlock(nn.Module):
    def __init__(self, width=256, hidden_width=704):
        super().__init__()
        self.attention_norm = RMSNorm(width)
        self.attention = CausalGQAttention(width)
        self.feed_forward_norm = RMSNorm(width)
        self.feed_forward = SwiGLU(width, hidden_width)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.feed_forward_norm(x))

    def forward_cached(self, x, cache):
        update, next_cache = self.attention.forward_cached(self.attention_norm(x), cache)
        x = x + update
        return x + self.feed_forward(self.feed_forward_norm(x)), next_cache


def smoke_test(device):
    torch.manual_seed(42)
    block = DecoderBlock(width=8, hidden_width=16).to(device)
    x = torch.randn(1, 3, 8).to(device).requires_grad_()

    output = block(x)
    assert output.shape == x.shape

    with torch.no_grad():
        changed = x.clone()
        changed[:, 2] += 10
        torch.testing.assert_close(
            block(changed)[:, :2], output[:, :2], atol=1e-4, rtol=1e-4
        )

    output.square().mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all().item()

    full_block = DecoderBlock()
    count = sum(parameter.numel() for parameter in full_block.parameters())
    assert count == 737_792, count
    print(f"{device}: shape, causality, and backward pass passed")
    print(f"StoryLab parameters per block: {count:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    smoke_test(parser.parse_args().device)
