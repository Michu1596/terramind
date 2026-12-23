"""Encoder-only THOR-1.0: band map, radiometry, geometry, per-layer taps through the model's own forward pass.

Every THOR-specific constant lives here; extraction, merge and launch code only see the `EncoderLike`
interface (`preprocess`, `taps`, `dim`, `depth`). The `thor` package is imported only inside `build_thor`:
`thor/__init__.py` monkeypatches timm's ViT `Attention` / `Block` globally, which would change the TerraMind and
Prithvi blocks of any process that imported it first.

Channel and group tables below are copied from FM4CS/thor_terratorch_ext `thor_vit.py` at EXTENSION_COMMIT.
"""

import hashlib
import importlib.metadata
import json
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from data_extraction.model import VARIANT_FNS, StageTimer, block_stage, tap_variants
from data_extraction.settings import MODEL_SPECS

THOR_COMMIT = "7ded3cea673ac21fe2bcadf9f3d9d4506eb6ab5f"  # FM4CS/THOR main, pip-installed with --no-deps
EXTENSION_COMMIT = "00223bb70dac06d60aac38347afb54e32a3aabf7"  # FM4CS/thor_terratorch_ext main

# (repo, file, Hugging Face revision, file sha256) per size, pinned.
CHECKPOINTS: dict[str, tuple[str, str, str, str]] = {
    "thor_v1_tiny": (
        "FM4CS/THOR-1.0-tiny", "thor_v1_vit_tiny.pt", "68ac85debb6c5832e03636e97d8aca8c8eb8cb6e",
        "d77b754078bf937d0651ab09d7ce130ac4c22a9ca08639f38514decd78526353",
    ),
    "thor_v1_small": (
        "FM4CS/THOR-1.0-small", "thor_v1_vit_small.pt", "53ad6f52e6f98ebeec77abd1c42e60bed5bd5e57",
        "52eca3568a830289df90a6458f0a3678807821ea642c3e5563f3aec49c9d491c",
    ),
    "thor_v1_base": (
        "FM4CS/THOR-1.0-base", "thor_v1_vit_base.pt", "9c13d7b8f7bd996c6109e1c61620eeffb543ab9a",
        "4d51ceb8688625055e45629a6ee080965de0f866fab574091962dde4f35abccf",
    ),
    "thor_v1_large": (
        "FM4CS/THOR-1.0-large", "thor_v1_vit_large.pt", "7c1b1726552f1fa8652e407b857be8b0e8f1981a",
        "f55d389b2955d9aeee38dc937ba6ab5a5ce547422ef3aaf2604f50a8c278e638",
    ),
}
BUILDERS = {size: f"thor_vit_{size.removeprefix('thor_v1_')}_encoder_alibi_patch_size_embed_v1" for size in CHECKPOINTS}

# The 12 TerraMesh S2L2A bands (B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12, in dataset order) as THOR channels.
# B08 is "NIR" and B8A is "RE4": a wrong name is silently ignored by the model, so tests pin this tuple.
S2_CHANNELS = (
    "S2:CoastAerosal", "S2:Blue", "S2:Green", "S2:Red", "S2:RE1", "S2:RE2",
    "S2:RE3", "S2:NIR", "S2:RE4", "S2:WaterVapor", "S2:SWIR1", "S2:SWIR2",
)
S2_GSD = {  # metres per pixel
    "S2:Blue": 10, "S2:Green": 10, "S2:Red": 10, "S2:NIR": 10,
    "S2:RE1": 20, "S2:RE2": 20, "S2:RE3": 20, "S2:RE4": 20, "S2:SWIR1": 20, "S2:SWIR2": 20,
    "S2:CoastAerosal": 60, "S2:WaterVapor": 60,
}

# Pretraining mean / std on the reflectance scale (DN / 10000), THOR_NORMALIZATION_PARAMS of the extension.
S2_MEAN = {
    "S2:Blue": 0.176620, "S2:Green": 0.195923, "S2:Red": 0.213948, "S2:NIR": 0.308133,
    "S2:RE1": 0.263378, "S2:RE2": 0.300818, "S2:RE3": 0.313144, "S2:RE4": 0.320993,
    "S2:SWIR1": 0.221550, "S2:SWIR2": 0.175772, "S2:CoastAerosal": 0.182569, "S2:WaterVapor": 0.322589,
}
S2_STD = {
    "S2:Blue": 0.264520, "S2:Green": 0.252949, "S2:Red": 0.259180, "S2:NIR": 0.226434,
    "S2:RE1": 0.272771, "S2:RE2": 0.248175, "S2:RE3": 0.235432, "S2:RE4": 0.223274,
    "S2:SWIR1": 0.171606, "S2:SWIR2": 0.156223, "S2:CoastAerosal": 0.282463, "S2:WaterVapor": 0.235857,
}
# Step 0 (`verify.py radiometry`): TerraMesh DN is reflectance x 10000 with no +1000 offset in either period of the
# 2022-01-25 processing-baseline change, which is the scale of the statistics above.
DN_SCALE = 10000.0
DN_OFFSET = 0.0
CLAMP_SIGMA = 5.0  # THOR's pretraining pipeline clamps standardized values to +-5 sigma
NO_DATA_DN = 0  # THOR fills no-data with the band mean (z = 0)

S2_INPUT_PIXELS = 264
GROUND_COVER = 2640  # metres: 264 px x 10 m
# Patch size in pixels of each resolution group after pooling to that group's native grid; every group gets an
# 11x11 grid of 240 m patches. THOR asserts patch x GSD x grid == ground cover and only knows PRETRAINED_PATCH_SIZES.
GROUP_PATCH_PX = {10: 24, 20: 12, 60: 4}
GRID = 11
TOKENS_PER_GROUP = GRID * GRID
EXPECTED_TOKENS = 3 * TOKENS_PER_GROUP
PRETRAINED_PATCH_SIZES = [4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 18, 20, 24, 30, 32]
POOL = {10: 1, 20: 2, 60: 6}  # block-average factor from the 10 m input grid to each group's native grid
PREPROCESSING_ID = (
    f"thor-s2l2a-12bands-div{DN_SCALE:g}-off{DN_OFFSET:g}-nodata{NO_DATA_DN}mean-clamp{CLAMP_SIGMA:g}"
    f"-gc{GROUND_COVER}-patch{'-'.join(str(GROUP_PATCH_PX[g]) for g in (10, 20, 60))}-avgpool"
)

# THOR's full channel table: the checkpoint holds a patch embedding for every one of these (S1 IW and EW share
# one per polarisation), so the model is always built with all of them and fed only the S2 bands.
_S1_BANDS = {f"S1:{mode}-{pol}": pol for mode in ("IW", "EW") for pol in ("VV", "VH", "HV", "HH")}
_OLCI = [f"S3:Oa{i:02d}_reflectance" for i in range(1, 22)]
_SLSTR_REFLECTANCE = [f"S3:S{i}_reflectance_an" for i in range(1, 7)]
_SLSTR_BT = [f"S3:S{i}_BT_in" for i in range(7, 10)]
GROUPS: list[list[str]] = [
    ["S2:Red", "S2:Green", "S2:Blue", "S2:NIR"],
    ["S2:RE1", "S2:RE2", "S2:RE3", "S2:RE4", "S2:SWIR1", "S2:SWIR2"],
    ["S2:CoastAerosal", "S2:WaterVapor"],
    ["S1:IW-VH", "S1:IW-VV", "S1:EW-VH", "S1:EW-VV"],
    ["S1:IW-HV", "S1:IW-HH", "S1:EW-HV", "S1:EW-HH"],
    _OLCI[0:7], _OLCI[7:14], _OLCI[14:21], _SLSTR_REFLECTANCE, _SLSTR_BT,
]


def channel_table() -> dict[str, dict[str, Any]]:
    channels: dict[str, dict[str, Any]] = {name: {"GSD": gsd, "patch_size": 16} for name, gsd in S2_GSD.items()}
    for name, pol in _S1_BANDS.items():
        channels[name] = {"GSD": 10, "patch_size": 16, "patch_embed_name": f"S1:{pol}"}
    channels.update({name: {"GSD": 240, "patch_size": 16} for name in _OLCI})
    channels.update({name: {"GSD": 480, "patch_size": 16} for name in _SLSTR_REFLECTANCE})
    channels.update({name: {"GSD": 960, "patch_size": 16} for name in _SLSTR_BT})
    return channels


def input_params() -> dict[str, Any]:
    """The constructor's `input_params`; the model pops entries from it, so every build gets a fresh copy."""
    return deepcopy(
        {
            "ground_covers": [GROUND_COVER],
            "aggr_type": "subsetmean",
            "use_superposition_encoding": False,
            "use_fuzzy_encoding": False,
            "encoder_pos_type": "alibi",
            "cls_token_type": "pooled",
            "use_flexivit": False,
            "flexivit_ref_patch_size": 4,
            "flexivit_patch_size_seqs": PRETRAINED_PATCH_SIZES,
            "flexivit_ref_grid_size": 14,
            # equal-min: the patch sizes giving the same, largest, grid in every group (11x11 here)
            "select_patch_strategy": "equal-min",
            "groups": GROUPS,
            "channels": channel_table(),
        }
    )


def preprocess_batch(dn: Tensor, device: str) -> Tensor:
    """Raw S2L2A DN (B, 12, 264, 264) -> standardized, clamped (B, 12, 264, 264), still on the 10 m grid.

    (DN + offset) / 10000, minus the pretraining mean, over the std, clamped to +-5 sigma; no-data pixels (DN 0)
    become the band mean. Pooling the 20 m and 60 m bands to their native grids happens in `group_inputs`, after
    this step, as in THOR's pretraining pipeline (standardize, clamp, then resample).
    """
    if dn.shape[-2:] != (S2_INPUT_PIXELS, S2_INPUT_PIXELS) or dn.shape[1] != len(S2_CHANNELS):
        raise ValueError(f"expected (B, 12, {S2_INPUT_PIXELS}, {S2_INPUT_PIXELS}) scenes, got {tuple(dn.shape)}")
    raw = dn.to(device).float()
    mean = torch.tensor([S2_MEAN[c] for c in S2_CHANNELS], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    std = torch.tensor([S2_STD[c] for c in S2_CHANNELS], dtype=torch.float32, device=device).view(1, -1, 1, 1)
    x = (raw + DN_OFFSET) / DN_SCALE
    x = torch.where(raw == NO_DATA_DN, mean, x)
    return ((x - mean) / std).clamp(-CLAMP_SIGMA, CLAMP_SIGMA)


def group_inputs(x: Tensor) -> dict[str, Tensor]:
    """(B, 12, 264, 264) -> {channel: (B, 1, s, s)} at each band's native resolution (264 / 132 / 44 px)."""
    out = {}
    for i, name in enumerate(S2_CHANNELS):
        band = x[:, i : i + 1]
        factor = POOL[S2_GSD[name]]
        out[name] = F.avg_pool2d(band, factor) if factor > 1 else band
    return out


class _StopForward(Exception):
    """Raised from the hook of the last wanted layer: later blocks and the final norm are not needed."""


def _distribution_commit(name: str) -> str | None:
    try:
        text = importlib.metadata.distribution(name).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    return json.loads(text).get("vcs_info", {}).get("commit_id") if text else None


class ThorEncoder:
    """Wraps a `ThorViTEncoder` (any size); `build_thor` builds and checks the pretrained one."""

    def __init__(self, model, device: str, provenance: dict | None = None):
        if model.num_prefix_tokens != 0:
            raise ValueError("a CLS token would be averaged into the latent")
        if model.select_patch_strategy != "equal-min" or model.ground_covers != [GROUND_COVER]:
            raise ValueError(
                f"patch strategy {model.select_patch_strategy!r} / ground covers {model.ground_covers} are not the "
                f"{GROUND_COVER} m equal-min profile this pipeline measures"
            )
        from thor.models.patch_timm import use_flex_attn

        if use_flex_attn():
            raise ValueError("flex attention is unproven on the Volta / Pascal GPUs of the cluster: unset USE_FLEX_ATTENTION")
        self.device = device
        self.model = model.to(device).eval()
        self.blocks = self.model.blocks
        self.norm = self.model.norm
        self.dim = int(self.model.embed_dim)
        self.depth = len(self.blocks)
        self.timer = StageTimer(device)
        self.last_timings: dict[str, float] = {}
        self.provenance = provenance or {}
        self.channel_params = self._probe_geometry()

    @torch.no_grad()
    def _probe_geometry(self) -> dict[str, dict[str, int]]:
        """One scene through the real forward pass: every S2 channel must land on an 11x11 grid of 240 m patches."""
        blank = torch.zeros(1, len(S2_CHANNELS), S2_INPUT_PIXELS, S2_INPUT_PIXELS, device=self.device)
        _, params = self.model.forward_encoder(group_inputs(blank), ground_cover=GROUND_COVER, return_channel_params=True)
        if sorted(params) != sorted(S2_CHANNELS):
            raise ValueError(f"the model consumed channels {sorted(params)}, expected {sorted(S2_CHANNELS)}")
        for name, p in params.items():
            if p["num_patch"] != GRID or p["patch_size"] != GROUP_PATCH_PX[S2_GSD[name]]:
                raise ValueError(f"{name}: grid {p['num_patch']} / patch {p['patch_size']} px, expected {GRID} / {GROUP_PATCH_PX[S2_GSD[name]]}")
        return params

    def preprocess(self, dn: Tensor) -> Tensor:
        return preprocess_batch(dn, self.device)

    @torch.no_grad()
    def taps(self, x: Tensor, layers: Sequence[int], variants: Sequence[str]) -> dict[str, dict[int, Tensor]]:
        """Also sets `last_timings` (ms per stage: embed, block01.., tap, to_cpu) for this call.

        Layer k is the state after k blocks; layer 0 is the group-mean patch projection plus the group and
        patch-size embeddings (THOR has no absolute position embedding). Both are read with hooks on the model's
        own `forward_encoder`, so no embedding or attention-bias code is re-implemented here; the pass stops
        after the last wanted layer.
        """
        unknown = [v for v in variants if v not in VARIANT_FNS]
        if unknown:
            raise ValueError(f"unknown variants {unknown}; known: {list(VARIANT_FNS)}")
        wanted = sorted(set(layers))
        if not wanted or wanted[0] < 0 or wanted[-1] > self.depth:
            raise ValueError(f"layers {wanted} outside [0, {self.depth}]: model has depth {self.depth}")
        out: dict[str, dict[int, Tensor]] = {v: {} for v in variants}
        open_stages: list = []
        self.timer.reset()

        def start(name: str) -> None:
            stage = self.timer.stage(name)
            stage.__enter__()
            open_stages.append(stage)

        def stop() -> None:
            open_stages.pop().__exit__(None, None, None)

        def tap(h: Tensor, k: int) -> None:
            if h.shape[1] != EXPECTED_TOKENS:
                raise ValueError(f"{h.shape[1]} tokens, expected {EXPECTED_TOKENS} = 3 groups x {TOKENS_PER_GROUP}")
            if k in wanted:
                with self.timer.stage("tap"):
                    for v, t in tap_variants(h, k == self.depth, self.norm, variants).items():
                        out[v][k] = t
            if k == wanted[-1]:
                raise _StopForward

        def before_first_block(_module, args) -> None:
            stop()  # embed
            tap(args[0], 0)
            start(block_stage(1))

        def after_block(k: int):  # k is 0-based: the output is layer k + 1
            def hook(_module, _args, output) -> None:
                stop()
                tap(output, k + 1)
                if k + 1 < self.depth:
                    start(block_stage(k + 2))

            return hook

        handles = [self.blocks[0].register_forward_pre_hook(before_first_block)]
        handles += [block.register_forward_hook(after_block(k)) for k, block in enumerate(self.blocks)]
        try:
            start("embed")
            try:
                self.model.forward_encoder(group_inputs(x), ground_cover=GROUND_COVER)
            except _StopForward:
                pass
            with self.timer.stage("to_cpu"):
                result = {v: {k: t.float().cpu() for k, t in per.items()} for v, per in out.items()}
            self.last_timings = self.timer.collect()
        finally:
            for handle in handles:
                handle.remove()
            self.timer.reset()
        return result


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(size: str) -> tuple[dict[str, Tensor], dict]:
    """The pinned checkpoint as a CPU state dict (sha256 checked, `weights_only`) and its provenance."""
    from huggingface_hub import hf_hub_download

    repo, filename, revision, expected = CHECKPOINTS[size]
    path = hf_hub_download(repo, filename, revision=revision)
    found = _sha256(path)
    if found != expected:
        raise RuntimeError(f"{repo}/{filename}@{revision}: sha256 {found}, pinned {expected}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    provenance = {
        "checkpoint": {"repo": repo, "filename": filename, "revision": revision, "sha256": found},
        "thor_commit": _distribution_commit("thor"),
        "extension_tables_commit": EXTENSION_COMMIT,
    }
    return state, provenance


def build_model(size: str):
    """The full default THOR model (all 50 channels, 10 groups), randomly initialized."""
    import thor.models.thor_vit as thor_vit  # first import of `thor`: patches timm globally

    return getattr(thor_vit, BUILDERS[size])(input_params())


def load_strict(model, state: dict[str, Tensor]) -> None:
    """Strict load after stripping the `encoder.` prefix; the key sets must be equal and the load raises on a mismatch."""
    stripped = {k.removeprefix("encoder."): v for k, v in state.items()}
    missing = sorted(set(model.state_dict()) - set(stripped))
    unexpected = sorted(set(stripped) - set(model.state_dict()))
    if missing or unexpected:
        raise RuntimeError(f"checkpoint keys differ from the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    model.load_state_dict(stripped, strict=True)


def build_thor(size: str, device: str) -> ThorEncoder:
    """The pretrained encoder. Never use `thor_terratorch_ext`: it loads with `strict=False` and pins terratorch."""
    state, provenance = load_checkpoint(size)
    model = build_model(size)
    load_strict(model, state)
    encoder = ThorEncoder(model, device, provenance)
    if (encoder.dim, encoder.depth) != tuple(MODEL_SPECS[size]):
        raise ValueError(
            f"{size}: built (dim, depth) = {(encoder.dim, encoder.depth)}, MODEL_SPECS says {MODEL_SPECS[size]}"
        )
    return encoder
