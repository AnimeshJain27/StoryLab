import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .model import StoryLabDecoder


torch.manual_seed(42)
device = torch.device("mps")
train_path = Path(os.environ["LAB"]) / "data" / "tokens" / "train.bin"

packed = np.fromfile(train_path, dtype="<u2", count=33)
assert packed.size == 33, "Expected at least 33 training IDs."

ids = torch.from_numpy(packed.astype(np.int64)).to(device)
x = ids[:-1].unsqueeze(0)
y = ids[1:].unsqueeze(0)

print("First five inputs: ", x[0, :5].tolist())
print("First five targets:", y[0, :5].tolist())

model = StoryLabDecoder().to(device)
model.train()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0)

for step in range(1, 101):
    optimizer.zero_grad(set_to_none=True)

    logits = model(x)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())

    loss.backward()
    optimizer.step()

    if step in (1, 10, 25, 50, 100):
        print(f"Step {step:3d} | loss {loss.item():.4f}")

model.eval()
with torch.inference_mode():
    logits = model(x)
    final_loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    correct = (logits.argmax(dim=-1) == y).sum().item()

print(f"Final loss: {final_loss.item():.4f}")
print(f"Correct next tokens: {correct}/{y.numel()}")
