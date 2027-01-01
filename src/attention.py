import argparse

import torch
from torch import nn
from torch.nn import functional as F


def apply_rope(tensor, cos_angles, sin_angles):
    even = tensor[..., 0::2]
    odd = tensor[..., 1::2]
    rotated_even = even * cos_angles - odd * sin_angles
    rotated_odd = even * sin_angles + odd * cos_angles
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)

class CausalGQAttention(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        if width <= 0 or width % 8 != 0:
            raise ValueError("Width must give four heads with an even number of features.")

        self.query_heads = 4
        self.kv_heads = 2
        self.head_width = width // self.query_heads
        kv_width = self.kv_heads * self.head_width

        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, kv_width, bias=False)
        self.v_proj = nn.Linear(width, kv_width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def split_heads(self, tensor, heads):
        batch, positions, _ = tensor.shape
        return tensor.reshape(batch, positions, heads, self.head_width).transpose(1, 2)

    def project(self, x, start_position=0):
        q = self.split_heads(self.q_proj(x), self.query_heads)
        k = self.split_heads(self.k_proj(x), self.kv_heads)
        v = self.split_heads(self.v_proj(x), self.kv_heads)

        positions = torch.arange(
            start_position, start_position + x.shape[1], device=x.device, dtype=x.dtype
        )
        pairs = torch.arange(0, self.head_width, 2, device=x.device, dtype=x.dtype)
        frequencies = 10_000.0 ** (-pairs / self.head_width)
        angles = positions[:, None] * frequencies[None, :]
        cos_angles, sin_angles = angles.cos(), angles.sin()

        return apply_rope(q, cos_angles, sin_angles), apply_rope(k, cos_angles, sin_angles), v

    def attend(self, x, q, k, v, *, is_causal):
        group_size = self.query_heads // self.kv_heads
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)

        attended = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        merged = attended.transpose(1, 2).reshape_as(x)
        return self.out_proj(merged)

    def forward(self, x):
        q, k, v = self.project(x)
        return self.attend(x, q, k, v, is_causal=True)

    def forward_cached(self, x, cache):
        if cache is None:
            q, k, v = self.project(x)
            output = self.attend(x, q, k, v, is_causal=True)
        else:
            if x.shape[1] != 1:
                raise ValueError("Cached attention advances by one token at a time.")
            past_k, past_v = cache
            q, k, v = self.project(x, start_position=past_k.shape[2])
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
            # The single new query can see every key in the cache.
            output = self.attend(x, q, k, v, is_causal=False)
        return output, (k, v)


@torch.no_grad()
def smoke_test(device):
    torch.manual_seed(42)
    layer = CausalGQAttention(width=8).to(device)
    x = torch.randn(1, 3, 8).to(device)

    q, k, v = layer.project(x)
    assert q.shape == (1, 4, 3, 2)
    assert k.shape == v.shape == (1, 2, 3, 2)

    positions = torch.arange(3, device=device)
    future = positions[None, :] > positions[:, None]
    reference_heads = []

    for head in range(4):
        kv_head = head // 2
        scores = q[:, head] @ k[:, kv_head].transpose(-1, -2)
        scores = scores / layer.head_width**0.5
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        reference_heads.append(weights @ v[:, kv_head])

    reference = torch.cat(reference_heads, dim=-1)
    output = layer(x)
    assert output.shape == x.shape
    torch.testing.assert_close(output, layer.out_proj(reference), atol=1e-4, rtol=1e-4)

    changed = x.clone()
    changed[:, 2] += 10
    torch.testing.assert_close(layer(changed)[:, :2], output[:, :2], atol=1e-4, rtol=1e-4)
    print(f"{device}: shapes, manual attention comparison, and causal masking passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    smoke_test(parser.parse_args().device)
