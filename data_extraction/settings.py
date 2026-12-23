"""Configuration for the latent extraction pipeline. No torch import."""

from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

TERRAMESH_REVISION = "89a8597190983802e4a96ec3e54afe0cd3e51a6b"

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
TUNED_ENV = PACKAGE_DIR / "tuned.env"


class ModelSpec(NamedTuple):
    dim: int
    depth: int


MODEL_SPECS: dict[str, ModelSpec] = {
    "tiny": ModelSpec(192, 12),
    "small": ModelSpec(384, 12),
    "base": ModelSpec(768, 12),
    "large": ModelSpec(1024, 24),
    "prithvi_eo_v2_tiny_tl": ModelSpec(192, 12),
    "prithvi_eo_v1_100": ModelSpec(768, 12),
    "prithvi_eo_v2_300": ModelSpec(1024, 24),
    "prithvi_eo_v2_600": ModelSpec(1280, 32),
    "thor_v1_tiny": ModelSpec(192, 12),
    "thor_v1_small": ModelSpec(384, 12),
    "thor_v1_base": ModelSpec(768, 12),
    "thor_v1_large": ModelSpec(1024, 24),
}

# Adding a model family: one encoder module, its sizes in MODEL_SPECS / MODEL_FAMILY, its tap step here.
MODEL_FAMILY: dict[str, str] = {
    "tiny": "terramind",
    "small": "terramind",
    "base": "terramind",
    "large": "terramind",
    "prithvi_eo_v2_tiny_tl": "prithvi",
    "prithvi_eo_v1_100": "prithvi",
    "prithvi_eo_v2_300": "prithvi",
    "prithvi_eo_v2_600": "prithvi",
    "thor_v1_tiny": "thor",
    "thor_v1_small": "thor",
    "thor_v1_base": "thor",
    "thor_v1_large": "thor",
}
FAMILY_TAP_STEP: dict[str, int] = {"terramind": 2, "prithvi": 1, "thor": 1}

VARIANT_NAMES = ("layer_norm_all", "layer_norm_last")

Split = Literal["train", "val"]


def _split_commas(value):
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TM_", env_file=TUNED_ENV, extra="ignore"
    )

    model_size: str = "base"
    split: Split = "train"
    tap_layers: Annotated[list[int] | None, NoDecode] = None
    variants: Annotated[list[str], NoDecode] = list(VARIANT_NAMES)
    first_shard: int = 1
    num_shards: int = 9
    limit: int | None = None
    dataset_revision: str = TERRAMESH_REVISION
    run_name: str | None = None
    output_root: Path = REPO_ROOT / "data" / "extracted_latents"
    scratch_dir: Path = Path("/home/mn448378/data/terramind/scratch")
    hf_home: Path = Path("/home/mn448378/data/terramind/hf")
    batch_size: int = 64
    num_workers: int = 4
    chunk_size: int | None = None
    prefetch_ahead: int = 0
    max_data_gb: float = 40.0
    log_every: int = Field(default=10, ge=1)

    @field_validator("model_size")
    @classmethod
    def _known_model(cls, value):
        if value not in MODEL_SPECS:
            raise ValueError(f"unknown model {value!r}; known: {list(MODEL_SPECS)}")
        return value

    @field_validator("tap_layers", "variants", mode="before")
    @classmethod
    def _comma_separated(cls, value):
        return _split_commas(value)

    @field_validator("variants")
    @classmethod
    def _known_variants(cls, value):
        unknown = [v for v in value if v not in VARIANT_NAMES]
        if unknown:
            raise ValueError(f"unknown variants {unknown}; known: {list(VARIANT_NAMES)}")
        return value

    @model_validator(mode="after")
    def _derive(self):
        if self.tap_layers is not None:
            bad = [t for t in self.tap_layers if not 0 <= t <= self.depth]
            if bad:
                raise ValueError(
                    f"tap layers {bad} outside [0, {self.depth}]: "
                    f"model {self.model_size} has depth {self.depth}"
                )
            self.tap_layers = sorted(set(self.tap_layers))
        if self.run_name is None:
            last = self.first_shard + self.num_shards - 1
            suffix = f"_limit{self.limit}" if self.limit is not None else ""
            prefix = "majortom" if self.split == "train" else f"majortom_{self.split}"
            self.run_name = f"{prefix}_{self.first_shard}-{last}{suffix}"
        return self

    @property
    def dim(self) -> int:
        return MODEL_SPECS[self.model_size].dim

    @property
    def depth(self) -> int:
        return MODEL_SPECS[self.model_size].depth

    @property
    def family(self) -> str:
        return MODEL_FAMILY[self.model_size]

    @property
    def taps(self) -> list[int]:
        if self.tap_layers is None:
            return list(range(0, self.depth + 1, FAMILY_TAP_STEP[self.family]))
        return list(self.tap_layers)

    @property
    def shard_ids(self) -> list[int]:
        return list(range(self.first_shard, self.first_shard + self.num_shards))

    @property
    def run_dir(self) -> Path:
        return self.output_root / self.model_size / self.run_name

    @property
    def shard_scratch_dir(self) -> Path:
        """Per-run scratch root, so concurrent runs, benchmarks and merges never touch each other's shards."""
        return self.scratch_dir / self.model_size / self.run_name
