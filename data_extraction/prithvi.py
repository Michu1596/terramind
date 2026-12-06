"""Encoder-only Prithvi-EO-2.0-300M: band selection, radiometry, geometry, per-layer taps.

Every Prithvi-specific constant lives here; extraction, merge and launch code only see the
`EncoderLike` interface (`preprocess`, `taps`, `dim`, `depth`). terratorch is imported lazily.
"""

from collections.abc import Sequence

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
# resize to 96 makes the side divisible by the patch size 16 without inventing a finer resolution.
AREA_FACTOR = 3
INPUT_SIZE = 96
PATCH_SIZE = 16
PATCH_TOKENS = (INPUT_SIZE // PATCH_SIZE) ** 2
CLS_TOKENS = 1
# Part of the shard fingerprint: shard files written with other input handling must not be merged with these.
PREPROCESSING_ID = (
    f"prithvi-s2l2a-bands{'-'.join(map(str, S2_BAND_INDICES))}-area{AREA_FACTOR}-bilinear{INPUT_SIZE}"
)


def preprocess_batch(dn: Tensor, device: str) -> Tensor:
    """Raw S2L2A DN (B, 12, 264, 264) -> (B, 6, 96, 96) standardized with PRITHVI_V2_MEAN/STD.

    The statistics are on the reflectance x 10000 scale, which is the DN scale: never divide by 10000.
    TerraMesh DN needs no offset correction: `verify.py radiometry` shows a floor of 1 in scenes before and
    after the 2022-01-25 processing-baseline change, i.e. no +1000 offset in either period.
    """
    from terratorch.models.backbones.prithvi_vit import PRITHVI_V2_MEAN, PRITHVI_V2_STD

    if dn.shape[-2:] != (S2_INPUT_PIXELS, S2_INPUT_PIXELS):
        raise ValueError(f"expected {S2_INPUT_PIXELS} px scenes, got {tuple(dn.shape[-2:])}")
    x = dn[:, list(S2_BAND_INDICES)].to(device).float()
    x = F.avg_pool2d(x, AREA_FACTOR)
    x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
    mean = torch.tensor(PRITHVI_V2_MEAN, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    std = torch.tensor(PRITHVI_V2_STD, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    return (x - mean) / std


def embed_tokens(vit, x: Tensor) -> Tensor:
    """(B, 6, H, W) -> (B, 1 + patches, dim): CLS first, then patch projection + positional embedding.

    This is the first half of `PrithviViT.forward_features`, which cannot be tapped: it has no layer 0,
    applies `norm` only to the last block, and clones every block output.
    """
    x = x.unsqueeze(2)  # time axis, T = 1
    tokens = vit.patch_embed(x)
    pos = vit.interpolate_pos_encoding(x.shape[-3:])
    tokens = tokens + pos[:, CLS_TOKENS:]
    cls = (vit.cls_token + pos[:, :CLS_TOKENS]).expand(tokens.shape[0], -1, -1)
    return torch.cat((cls, tokens), dim=1)


class PrithviEncoder:
    """Wraps a `PrithviViT` (any size); `build_prithvi` builds and checks the pretrained one."""

    def __init__(self, vit, device: str, provenance: dict | None = None):
        if tuple(vit.patch_embed.patch_size) != (1, PATCH_SIZE, PATCH_SIZE):
            raise ValueError(f"patch size {vit.patch_embed.patch_size}, expected (1, {PATCH_SIZE}, {PATCH_SIZE})")
        if vit.patch_embed.input_size[0] != 1:
            raise ValueError("a multi-frame model would average time into the latent")
        if getattr(vit, "vpt", False) or vit.temporal_encoding or vit.location_encoding:
            raise ValueError("prompt tokens or lat/lon/date embeddings would leak the meta columns into the latent")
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
        return preprocess_batch(dn, self.device)

    @torch.no_grad()
    def taps(self, x: Tensor, layers: Sequence[int], variants: Sequence[str]) -> dict[str, dict[int, Tensor]]:
        """Also sets `last_timings` (ms per stage: embed, block01.., tap, to_cpu) for this call."""
        self.timer.reset()
        try:
            with self.timer.stage("embed"):
                x0 = embed_tokens(self.vit, x)
            if x0.shape[1] != CLS_TOKENS + PATCH_TOKENS:
                raise ValueError(f"{x0.shape[1]} tokens, expected {CLS_TOKENS} CLS + {PATCH_TOKENS} patches")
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
    from terratorch.models.backbones.prithvi_vit import pretrained_weights
    from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY

    vit = TERRATORCH_BACKBONE_REGISTRY.build(size, pretrained=True)  # num_frames=1 by default
    spec = pretrained_weights[size]
    cached = try_to_load_from_cache(spec["hf_hub_id"], spec["hf_hub_filename"])
    if not isinstance(cached, str) or "/snapshots/" not in cached:
        raise RuntimeError(f"the {size} checkpoint is not in the Hugging Face cache after loading it: {cached!r}")
    provenance = {
        "checkpoint": {
            "repo": spec["hf_hub_id"],
            "filename": spec["hf_hub_filename"],
            "snapshot": cached.split("/snapshots/")[1].split("/")[0],
        }
    }
    encoder = PrithviEncoder(vit, device, provenance)
    if (encoder.dim, encoder.depth) != tuple(MODEL_SPECS[size]):
        raise ValueError(
            f"{size}: built (dim, depth) = {(encoder.dim, encoder.depth)}, MODEL_SPECS says {MODEL_SPECS[size]}"
        )
    return encoder
