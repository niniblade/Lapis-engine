"""THE SWAP POINT. Contract: (B, 18, 8, 8) float32 -> (policy_logits (B, NUM_MOVES), value (B,)).
value is in [-1, 1] from the point of view of the side to move (+1 = side to move is winning)."""
import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoding import PLANES, NUM_MOVES


_AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def resolve_precision(device, dtype=None):
    """-> (device_type, torch dtype or None, label) for inference.

    dtype: None/"auto" -> float16 on CUDA, float32 everywhere else (CPU fp16 is slower than
    fp32); True/False are the --fp16/--no-fp16 switches; "fp32"/"fp16"/"bf16" force one.
    """
    device_type = torch.device(device).type
    if dtype is None or dtype == "auto":
        dtype = "fp16" if device_type == "cuda" else "fp32"
    elif dtype is True:
        dtype = "fp16"
    elif dtype is False:
        dtype = "fp32"
    if dtype == "fp32":
        return device_type, None, "fp32"
    if dtype not in _AMP_DTYPES:
        raise ValueError(f"unknown precision {dtype!r}; use auto, fp32, fp16 or bf16")
    return device_type, _AMP_DTYPES[dtype], dtype


def autocast(device, dtype=None):
    """Inference autocast context (a no-op for float32).

    Autocast (rather than model.half()) keeps BatchNorm, softmax/reductions and tanh in float32,
    which is what makes half precision safe here: only conv/linear run in fp16/bf16.
    """
    device_type, torch_dtype, _ = resolve_precision(device, dtype)
    return (contextlib.nullcontext() if torch_dtype is None
            else torch.autocast(device_type=device_type, dtype=torch_dtype))


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(y)))


class PolicyValueNet(nn.Module):
    def __init__(self, channels=128, blocks=8):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.policy = nn.Sequential(nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32),
                                    nn.ReLU(), nn.Flatten(), nn.Linear(32 * 64, NUM_MOVES))
        self.value = nn.Sequential(nn.Conv2d(channels, 8, 1, bias=False), nn.BatchNorm2d(8),
                                   nn.ReLU(), nn.Flatten(), nn.Linear(8 * 64, 128), nn.ReLU(),
                                   nn.Linear(128, 1), nn.Tanh())

    def forward(self, x):
        h = self.body(self.stem(x))
        return self.policy(h), self.value(h).squeeze(1)


def build_model() -> nn.Module:
    return PolicyValueNet(channels=128, blocks=8)   # try 192 x 10 once this works
