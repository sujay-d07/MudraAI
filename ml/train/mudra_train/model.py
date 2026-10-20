"""Isolated-sign recogniser: 1D-CNN + Transformer.

Architecture adapted from the Google ISLR 2023 1st-place solution by Hoyeol Sohn (hoyso48),
https://github.com/hoyso48/Google---Isolated-Sign-Language-Recognition-1st-place-solution
MIT License, Copyright (c) 2023 hoyso48. This is a PyTorch re-implementation for our 449-dim features,
not a line-by-line port. Differences: LayerNorm instead of BatchNorm (padding-safe without Keras masking)
and masked mean pooling.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ECA(nn.Module):
    """Efficient channel attention over the masked time-average."""

    def __init__(self, k: int = 5):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        w = valid.unsqueeze(-1).to(x.dtype)
        avg = (x * w).sum(1) / w.sum(1).clamp(min=1)  # (B, C)
        gate = torch.sigmoid(self.conv(avg.unsqueeze(1))).squeeze(1)
        return x * gate.unsqueeze(1)


class Conv1DBlock(nn.Module):
    def __init__(self, dim: int, kernel: int = 17, expand: int = 2, drop: float = 0.2):
        super().__init__()
        h = dim * expand
        self.norm = nn.LayerNorm(dim)
        self.expand = nn.Linear(dim, h)
        self.dw = nn.Conv1d(h, h, kernel, padding=kernel // 2, groups=h)
        self.norm2 = nn.LayerNorm(h)
        self.eca = ECA()
        self.project = nn.Linear(h, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        skip = x
        x = F.silu(self.expand(self.norm(x)))
        x = x * valid.unsqueeze(-1)  # padded frames must not leak into the convolution
        x = self.dw(x.transpose(1, 2)).transpose(1, 2)
        x = self.eca(self.norm2(x), valid)
        return skip + self.drop(self.project(x))


class Attention(nn.Module):
    """Multi-head self-attention written out explicitly: nn.MultiheadAttention's ONNX export bakes in the example length."""

    def __init__(self, dim: int, heads: int, drop: float):
        super().__init__()
        self.h, self.d = heads, dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.h, self.d).permute(2, 0, 3, 1, 4)  # each (B, h, T, d)
        scores = (q @ k.transpose(-2, -1)) * (self.d**-0.5)
        scores = scores.masked_fill(~valid[:, None, None, :], torch.finfo(scores.dtype).min)
        attn = self.drop(scores.softmax(-1))
        return self.out((attn @ v).transpose(1, 2).reshape(B, T, C))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, expand: int = 2, drop: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, drop)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * expand), nn.SiLU(), nn.Linear(dim * expand, dim))
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), valid))
        return x + self.drop(self.ffn(self.norm2(x)))


class SignRecognizer(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, dim: int = 192, kernel: int = 17, stages: int = 2, drop: float = 0.2, head_drop: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, dim, bias=False), nn.LayerNorm(dim))
        blocks: list[nn.Module] = []
        for _ in range(stages):
            blocks += [Conv1DBlock(dim, kernel, drop=drop) for _ in range(3)] + [TransformerBlock(dim, drop=drop)]
        self.blocks = nn.ModuleList(blocks)
        self.top = nn.Linear(dim, dim * 2)
        self.head_drop = nn.Dropout(head_drop)
        self.classifier = nn.Linear(dim * 2, n_classes)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """x: (B, T, in_dim), valid: (B, T) bool → logits (B, n_classes)."""
        x = self.stem(x)
        for b in self.blocks:
            x = b(x, valid)
        x = self.top(x)
        w = valid.unsqueeze(-1).to(x.dtype)
        pooled = (x * w).sum(1) / w.sum(1).clamp(min=1)
        return self.classifier(self.head_drop(pooled))


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
