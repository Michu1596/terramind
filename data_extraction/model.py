"""Encoder-only TerraMind: preprocessing, per-layer taps, normalization variants.

terratorch and its weights are imported lazily so unit tests stay fast.
"""

import logging
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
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


class StageTimer:
    """Milliseconds per named stage of one forward pass; a repeated name accumulates.

    On CUDA each stage is bracketed by two events that are read in `collect`, so timing adds no host
    synchronization inside the pass; elsewhere it uses perf_counter.
    """

    def __init__(self, device: str):
        self._cuda = torch.device(device).type == "cuda"
        self._marks: list[tuple[str, object, object]] = []

    @contextmanager
    def stage(self, name: str):
        if self._cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
        else:
            start = time.perf_counter()
            yield
            end = time.perf_counter()
        self._marks.append((name, start, end))

    def collect(self) -> dict[str, float]:
        """Stage name to milliseconds, in first-use order. Clears the marks; waits for the GPU on CUDA."""
        out: dict[str, float] = {}
        for name, start, end in self._marks:
            if self._cuda:
                end.synchronize()
                ms = start.elapsed_time(end)
            else:
                ms = (end - start) * 1000.0
            out[name] = out.get(name, 0.0) + ms
        self._marks.clear()
        return out

    def reset(self) -> None:
        self._marks.clear()


def _stage(timer: StageTimer | None, name: str):
    return timer.stage(name) if timer is not None else nullcontext()


def block_stage(k: int) -> str:
    return f"block{k:02d}"


def tap_variants(
    h: Tensor, is_last: bool, norm: nn.Module, variants: Sequence[str], skip_tokens: int = 0
) -> dict[str, Tensor]:
    """The tap of one layer for each variant: mean over tokens `skip_tokens:` of the (normalized) state `h`.

    Shared by the block loop of `compute_taps` and by encoders that tap a model's own forward pass with hooks.
    """
    return {v: VARIANT_FNS[v](h, is_last, norm)[:, skip_tokens:].mean(dim=1) for v in variants}


def compute_taps(
    x0: Tensor,
    blocks: Sequence[nn.Module],
    norm: nn.Module,
    layers: Sequence[int],
    variants: Sequence[str],
    timer: StageTimer | None = None,
    skip_tokens: int = 0,
) -> dict[str, dict[int, Tensor]]:
    """x0 = patch projection + pos/modality embedding, (B, N, dim). Layer k = output after k blocks.

    Returns the mean over tokens `skip_tokens:` (B, dim) per variant and layer from a single pass over the
    blocks; `skip_tokens` is the number of leading non-patch tokens (CLS) kept out of the mean.
    With a timer, block k is timed as `block{k:02d}` and all norm + token-mean work as `tap`.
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
            with _stage(timer, block_stage(k)):
                h = blocks[k - 1](h)
        if k in wanted:
            with _stage(timer, "tap"):
                for v, tap in tap_variants(h, k == depth, norm, variants, skip_tokens).items():
                    out[v][k] = tap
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
        self.timer = StageTimer(device)
        self.last_timings: dict[str, float] = {}
        if (self.dim, self.depth) != tuple(MODEL_SPECS[size]):
            raise ValueError(f"{size}: built (dim, depth) = {(self.dim, self.depth)}, MODEL_SPECS says {MODEL_SPECS[size]}")
        if getattr(self.backbone, "num_register_tokens", 0):
            raise ValueError("register tokens would be averaged into the latent")

    def preprocess(self, dn: Tensor) -> Tensor:
        return preprocess_batch(dn, self.device)

    @torch.no_grad()
    def taps(self, x: Tensor, layers: Sequence[int], variants: Sequence[str]) -> dict[str, dict[int, Tensor]]:
        """Also sets `last_timings` (ms per stage: embed, block01.., tap, to_cpu) for this call."""
        self.timer.reset()
        try:
            with self.timer.stage("embed"):
                emb = self.embedding(x)
                x0 = emb["x"] + emb["emb"]
            result = compute_taps(x0, self.blocks, self.norm, layers, variants, timer=self.timer)
            with self.timer.stage("to_cpu"):
                out = {v: {k: t.float().cpu() for k, t in taps.items()} for v, taps in result.items()}
            self.last_timings = self.timer.collect()
        finally:
            self.timer.reset()
        return out


def build_encoder(model_size: str, device: str):
    """The encoder of the model's family; extraction and benchmark only use its `EncoderLike` interface."""
    from data_extraction.settings import MODEL_FAMILY

    family = MODEL_FAMILY[model_size]
    if family == "prithvi":
        from data_extraction.prithvi import build_prithvi

        return build_prithvi(model_size, device)
    if family == "thor":
        from data_extraction.thor import build_thor

        return build_thor(model_size, device)
    return Encoder(model_size, device)


def preprocessing_id(model_size: str) -> str | None:
    """Names the model-side input handling for families whose pipeline is not the TerraMind default.

    None for TerraMind, whose shard fingerprints stay as they were before Prithvi existed.
    """
    from data_extraction.settings import MODEL_FAMILY

    family = MODEL_FAMILY[model_size]
    if family == "prithvi":
        from data_extraction.prithvi import preprocessing_id as prithvi_preprocessing_id

        return prithvi_preprocessing_id(model_size)
    if family == "thor":
        from data_extraction.thor import PREPROCESSING_ID

        return PREPROCESSING_ID
    return None
