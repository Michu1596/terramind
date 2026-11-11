"""Encoder-only TerraMind: preprocessing, per-layer taps, normalization variants.

terratorch and its weights are imported lazily so unit tests stay fast.
"""

import logging
from collections.abc import Callable, Sequence
from functools import cache

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from data_extraction.settings import MODEL_SPECS

S2_EMBEDDING = "untok_sen2l2a@224"
INPUT_SIZE = 224

VARIANT_FNS: dict[str, Callable[[Tensor, bool, nn.Module], Tensor]] = {
    "layer_norm_all": lambda h, is_last, norm: norm(h),
    "layer_norm_last": lambda h, is_last, norm: norm(h) if is_last else h,
}


def compute_taps(
    x0: Tensor,
    blocks: Sequence[nn.Module],
    norm: nn.Module,
    layers: Sequence[int],
    variants: Sequence[str],
) -> dict[str, dict[int, Tensor]]:
    """x0 = patch projection + pos/modality embedding, (B, N, dim). Layer k = output after k blocks.

    Returns the token mean (B, dim) per variant and layer from a single pass over the blocks.
    """
    unknown = [v for v in variants if v not in VARIANT_FNS]
    if unknown:
        raise ValueError(f"unknown variants {unknown}; known: {list(VARIANT_FNS)}")
    depth = len(blocks)
    wanted = sorted(set(layers))
    if wanted and (wanted[0] < 0 or wanted[-1] > depth):
        raise ValueError(f"layers {wanted} outside [0, {depth}]: model has depth {depth}")
    out: dict[str, dict[int, Tensor]] = {v: {} for v in variants}
    h = x0
    for k in range(wanted[-1] + 1 if wanted else 0):
        if k > 0:
            h = blocks[k - 1](h)
        if k in wanted:
            for v in variants:
                out[v][k] = VARIANT_FNS[v](h, k == depth, norm).mean(dim=1)
    return out


@cache
def pretraining_stats() -> tuple[Tensor, Tensor]:
    """Raw-DN mean and std per S2L2A band, as used for TerraMind pretraining."""
    from terratorch.models.backbones.terramind.model.terramind_register import (
        v1_pretraining_mean,
        v1_pretraining_std,
    )

    return (
        torch.tensor(v1_pretraining_mean[S2_EMBEDDING], dtype=torch.float32),
        torch.tensor(v1_pretraining_std[S2_EMBEDDING], dtype=torch.float32),
    )


def preprocess_batch(dn: Tensor, device: str) -> Tensor:
    """Raw DN (B, 12, 264, 264) -> bilinear resize to 224 -> standardize with the pretraining statistics."""
    mean, std = pretraining_stats()
    x = dn.to(device).float()
    x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
    return (x - mean.to(device).view(1, -1, 1, 1)) / std.to(device).view(1, -1, 1, 1)


def assert_input_sane(x: Tensor) -> None:
    """A standardized batch has per-channel |mean| < 3 and 0.1 < std < 5; anything else means wrong scaling."""
    mean = x.mean(dim=(0, 2, 3))
    std = x.std(dim=(0, 2, 3))
    bad = [c for c in range(x.shape[1]) if not (abs(float(mean[c])) < 3 and 0.1 < float(std[c]) < 5)]
    if bad:
        raise ValueError(
            f"standardized input looks mis-scaled in channels {bad}: "
            f"mean {mean[bad].tolist()}, std {std[bad].tolist()}"
        )


class _WeightWarningGuard(logging.Handler):
    """terratorch replaces missing or mismatched checkpoint weights with random ones and only logs a warning."""

    PATTERNS = ("random initialization", "does not match model weights", "Missing keys")

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        message = record.getMessage()
        if any(p in message for p in self.PATTERNS):
            self.messages.append(message)


class Encoder:
    def __init__(self, size: str, device: str, pretrained: bool = True):
        from terratorch.models.backbones.terramind.model import terramind_register
        from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY

        guard = _WeightWarningGuard()
        terramind_register.logger.addHandler(guard)
        try:
            backbone = TERRATORCH_BACKBONE_REGISTRY.build(
                f"terramind_v1_{size}", modalities=["S2L2A"], pretrained=pretrained
            )
        finally:
            terramind_register.logger.removeHandler(guard)
        if pretrained and guard.messages:
            raise RuntimeError(f"weights not loaded cleanly: {guard.messages[:5]}")

        self.device = device
        self.backbone = backbone.to(device).eval()
        self.blocks = self.backbone.encoder
        self.norm = self.backbone.encoder_norm
        self.embedding = self.backbone.encoder_embeddings[S2_EMBEDDING]
        self.dim = int(self.embedding.dim_tokens)
        self.depth = len(self.blocks)
        if (self.dim, self.depth) != tuple(MODEL_SPECS[size]):
            raise ValueError(f"{size}: built (dim, depth) = {(self.dim, self.depth)}, MODEL_SPECS says {MODEL_SPECS[size]}")
        if getattr(self.backbone, "num_register_tokens", 0):
            raise ValueError("register tokens would be averaged into the latent")

    def preprocess(self, dn: Tensor) -> Tensor:
        return preprocess_batch(dn, self.device)

    @torch.no_grad()
    def taps(self, x: Tensor, layers: Sequence[int], variants: Sequence[str]) -> dict[str, dict[int, Tensor]]:
        emb = self.embedding(x)
        x0 = emb["x"] + emb["emb"]
        result = compute_taps(x0, self.blocks, self.norm, layers, variants)
        return {v: {k: t.float().cpu() for k, t in taps.items()} for v, taps in result.items()}
