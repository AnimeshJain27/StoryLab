import torch
from torch import nn

from .decoder import DecoderBlock, RMSNorm


class StoryLabDecoder(nn.Module):
    context_length = 256

    def __init__(self, vocab_size=4096, width=256, hidden_width=704, layers=6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width)
        self.blocks = nn.ModuleList(
            DecoderBlock(width, hidden_width) for _ in range(layers)
        )
        self.final_norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

        nn.init.normal_(self.embedding.weight, std=0.02)
        self.lm_head.weight = self.embedding.weight

    def forward(self, token_ids):
        x = self.embedding(token_ids)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)

    def forward_cached(self, token_ids, cache=None):
        """Prefill from a prompt or advance a request's cache by one token."""
        length = token_ids.shape[1]
        if cache is None:
            past_length = 0
            cache = (None,) * len(self.blocks)
        else:
            if length != 1 or len(cache) != len(self.blocks):
                raise ValueError("Cached decoding requires one token and one cache entry per block.")
            past_length = cache[0][0].shape[2]

        if length == 0 or past_length + length > self.context_length:
            raise ValueError(f"Token context must contain 1–{self.context_length} tokens.")

        x = self.embedding(token_ids)
        updated_cache = []
        for block, layer_cache in zip(self.blocks, cache, strict=True):
            x, next_cache = block.forward_cached(x, layer_cache)
            updated_cache.append(next_cache)
        return self.lm_head(self.final_norm(x)), tuple(updated_cache)


if __name__ == "__main__":
    torch.manual_seed(42)
    model = StoryLabDecoder().eval()

    assert len(model.blocks) == 6
    assert model.blocks[0].attention.q_proj.weight is not model.blocks[1].attention.q_proj.weight
    assert model.lm_head.weight is model.embedding.weight

    count = sum(parameter.numel() for parameter in model.parameters())
    assert count == 5_475_584, count

    with torch.inference_mode():
        logits = model(torch.tensor([[42, 7, 19]]))
        changed_logits = model(torch.tensor([[42, 7, 99]]))

    assert logits.shape == (1, 3, 4096)
    torch.testing.assert_close(
        logits[:, :2], changed_logits[:, :2], atol=1e-4, rtol=1e-4
    )

    print(f"Parameters: {count:,}")
    print(f"Logits shape: {list(logits.shape)}")
    print("Independent blocks, tied weights, and causal logits passed.")
