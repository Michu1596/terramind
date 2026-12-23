"""Encoder-only Prithvi-EO (2.0 300M/600M/tiny-TL, 1.0 100M): band selection, radiometry, geometry, per-layer taps.

Every Prithvi-specific constant lives here; extraction, merge and launch code only see the
`EncoderLike` interface (`preprocess`, `taps`, `dim`, `depth`). terratorch is imported lazily.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from data_extraction.model import StageTimer, compute_taps
from data_extraction.settings import MODEL_SPECS

# Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2 = Prithvi's pretraining bands, as indices into the
# 12-band S2L2A stack (B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12).
S2_BAND_INDICES = (1, 2, 3, 8, 10, 11)
S2_INPUT_PIXELS = 264
# Prithvi was pretrained at 30 m. 264 px at 10 m are 88 px at 30 m (area average over 3x3); a bilinear
# resize makes the side divisible by the model's patch size without inventing a finer resolution.
AREA_FACTOR = 3
CLS_TOKENS = 1


class PrithviSpec(NamedTuple):
    patch_size: int
    input_size: int  # px fed to the encoder, a multiple of patch_size
    stats: str  # "v1" or "v2": which terratorch PRITHVI_<stats>_MEAN/STD the checkpoint was trained with
    time_location: bool  # TL checkpoint: its lat/lon/date embeddings are never fed (see `embed_tokens`)

    @property
    def patch_tokens(self) -> int:
        return (self.input_size // self.patch_size) ** 2


# 6x6 patch grid for every model: 96 px / 16 and 84 px / 14 (the 600M model uses patch 14).
PRITHVI_SPECS: dict[str, PrithviSpec] = {
    "prithvi_eo_v2_300": PrithviSpec(16, 96, "v2", False),
    "prithvi_eo_v2_tiny_tl": PrithviSpec(16, 96, "v2", True),
    "prithvi_eo_v1_100": PrithviSpec(16, 96, "v1", False),
    "prithvi_eo_v2_600": PrithviSpec(14, 84, "v2", False),
}
DEFAULT_SIZE = "prithvi_eo_v2_300"
DEFAULT_SPEC = PRITHVI_SPECS[DEFAULT_SIZE]
INPUT_SIZE = DEFAULT_SPEC.input_size
PATCH_SIZE = DEFAULT_SPEC.patch_size
PATCH_TOKENS = DEFAULT_SPEC.patch_tokens


def preprocessing_id(size: str = DEFAULT_SIZE) -> str:
    """Part of the shard fingerprint: shard files written with other input handling must not be merged with these.

    The 300M id predates the other sizes and stays as it was, so its shard files remain valid.
    """
    spec = PRITHVI_SPECS[size]
    base = f"prithvi-s2l2a-bands{'-'.join(map(str, S2_BAND_INDICES))}-area{AREA_FACTOR}-bilinear{spec.input_size}"
    return base if spec.stats == "v2" else f"{base}-{spec.stats}stats"


PREPROCESSING_ID = preprocessing_id()


def _stats(spec: PrithviSpec) -> tuple[list[float], list[float]]:
    from terratorch.models.backbones import prithvi_vit

    return getattr(prithvi_vit, f"PRITHVI_{spec.stats.upper()}_MEAN"), getattr(
        prithvi_vit, f"PRITHVI_{spec.stats.upper()}_STD"
    )


def preprocess_batch(dn: Tensor, device: str, spec: PrithviSpec = DEFAULT_SPEC) -> Tensor:
    """Raw S2L2A DN (B, 12, 264, 264) -> (B, 6, S, S), S = spec.input_size, standardized with PRITHVI_V<1|2>_MEAN/STD.

    The statistics are on the reflectance x 10000 scale, which is the DN scale: never divide by 10000.
    TerraMesh DN needs no offset correction: `verify.py radiometry` shows a floor of 1 in scenes before and
    after the 2022-01-25 processing-baseline change, i.e. no +1000 offset in either period.
    """
    mean_stats, std_stats = _stats(spec)

    if dn.shape[-2:] != (S2_INPUT_PIXELS, S2_INPUT_PIXELS):
        raise ValueError(f"expected {S2_INPUT_PIXELS} px scenes, got {tuple(dn.shape[-2:])}")
    x = dn[:, list(S2_BAND_INDICES)].to(device).float()
    x = F.avg_pool2d(x, AREA_FACTOR)
    x = F.interpolate(x, size=(spec.input_size, spec.input_size), mode="bilinear", align_corners=False)
    mean = torch.tensor(mean_stats, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    std = torch.tensor(std_stats, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    return (x - mean) / std


def embed_tokens(vit, x: Tensor) -> Tensor:
    """(B, 6, H, W) -> (B, 1 + patches, dim): CLS first, then patch projection + positional embedding.

    This is the first half of `PrithviViT.forward_features`, which cannot be tapped: it has no layer 0,
    applies `norm` only to the last block, and clones every block output. It never adds the temporal / location
    embeddings of a TL checkpoint (`forward_features` skips them when no coordinates are passed), so no
    lat/lon/date reaches the latent.
    """
    x = x.unsqueeze(2)  # time axis, T = 1
    tokens = vit.patch_embed(x)
    pos = vit.interpolate_pos_encoding(x.shape[-3:])
    tokens = tokens + pos[:, CLS_TOKENS:]
    cls = (vit.cls_token + pos[:, :CLS_TOKENS]).expand(tokens.shape[0], -1, -1)
    return torch.cat((cls, tokens), dim=1)


class PrithviEncoder:
    """Wraps a `PrithviViT` (any size); `build_prithvi` builds and checks the pretrained one."""

    def __init__(
        self, vit, device: str, provenance: dict | None = None, spec: PrithviSpec = DEFAULT_SPEC
    ):
        if tuple(vit.patch_embed.patch_size) != (1, spec.patch_size, spec.patch_size):
            raise ValueError(
                f"patch size {vit.patch_embed.patch_size}, expected (1, {spec.patch_size}, {spec.patch_size})"
            )
        if vit.patch_embed.input_size[0] != 1:
            raise ValueError("a multi-frame model would average time into the latent")
        if getattr(vit, "vpt", False):
            raise ValueError("prompt tokens would leak into the latent")
        if (vit.temporal_encoding or vit.location_encoding) and not spec.time_location:
            raise ValueError("lat/lon/date embeddings on a checkpoint that is not registered as TL")
        self.spec = spec
        self.device = device
        self.vit = vit.to(device).eval()
        self.blocks = self.vit.blocks
        self.norm = self.vit.norm
        self.dim = int(self.vit.embed_dim)
        self.depth = len(self.blocks)
        self.timer = StageTimer(device)
        self.last_timings: dict[str, float] = {}
        self.provenance = provenance or {}

    def preprocess(self, dn: Tensor) -> Tensor:
        return preprocess_batch(dn, self.device, self.spec)

    @torch.no_grad()
    def taps(self, x: Tensor, layers: Sequence[int], variants: Sequence[str]) -> dict[str, dict[int, Tensor]]:
        """Also sets `last_timings` (ms per stage: embed, block01.., tap, to_cpu) for this call."""
        self.timer.reset()
        try:
            with self.timer.stage("embed"):
                x0 = embed_tokens(self.vit, x)
            if x0.shape[1] != CLS_TOKENS + self.spec.patch_tokens:
                raise ValueError(
                    f"{x0.shape[1]} tokens, expected {CLS_TOKENS} CLS + {self.spec.patch_tokens} patches"
                )
            result = compute_taps(
                x0, self.blocks, self.norm, layers, variants, timer=self.timer, skip_tokens=CLS_TOKENS
            )
            with self.timer.stage("to_cpu"):
                out = {v: {k: t.float().cpu() for k, t in taps.items()} for v, taps in result.items()}
            self.last_timings = self.timer.collect()
        finally:
            self.timer.reset()
        return out


def build_prithvi(size: str, device: str) -> PrithviEncoder:
    """The pretrained encoder, loaded through the strict Hugging Face route (never `ckpt_path`, which is not)."""
    from huggingface_hub import try_to_load_from_cache
    from terratorch.models.backbones.prithvi_vit import prithvi_cfgs, pretrained_weights
    from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY

    spec = PRITHVI_SPECS[size]
    cfg = prithvi_cfgs[size]
    mean_stats, std_stats = _stats(spec)
    if (cfg["mean"], cfg["std"], cfg["patch_size"][1]) != (mean_stats, std_stats, spec.patch_size):
        raise ValueError(f"{size}: PRITHVI_SPECS disagrees with terratorch's config (stats or patch size)")
    vit = TERRATORCH_BACKBONE_REGISTRY.build(size, pretrained=True)  # num_frames=1 by default
    weights = pretrained_weights[size]
    cached = try_to_load_from_cache(weights["hf_hub_id"], weights["hf_hub_filename"])
    if not isinstance(cached, str) or "/snapshots/" not in cached:
        raise RuntimeError(f"the {size} checkpoint is not in the Hugging Face cache after loading it: {cached!r}")
    provenance = {
        "checkpoint": {
            "repo": weights["hf_hub_id"],
            "filename": weights["hf_hub_filename"],
            "snapshot": cached.split("/snapshots/")[1].split("/")[0],
        }
    }
    encoder = PrithviEncoder(vit, device, provenance, spec)
    if (encoder.dim, encoder.depth) != tuple(MODEL_SPECS[size]):
        raise ValueError(
            f"{size}: built (dim, depth) = {(encoder.dim, encoder.depth)}, MODEL_SPECS says {MODEL_SPECS[size]}"
        )
    return encoder
