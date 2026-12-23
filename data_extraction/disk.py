"""Will a run fit in the /home quota? `launch.sh run` asks before submitting.

The quota is an XFS project/user quota that `xfs_quota` reads on the login node only, and
`shutil.disk_usage` would report the 11 TB of the whole filesystem, so the headroom comes from `xfs_quota`.
Compute nodes cannot read it; there a full quota surfaces as `layout.DiskFull`, which keeps every finished
file so the run resumes after space is freed.
"""

import getpass
import os
import subprocess
import sys

from data_extraction.settings import Settings  # light: no torch, so the login node can import this module

GIB = 1024**3
FLOAT_BYTES = 4
ROWS_PER_SHARD = {"train": 10_000, "val": 1_000}  # upper bounds: the val split has 992 rows per shard on average
WEIGHTS_ALLOWANCE_BYTES = int(1.5 * GIB)  # model checkpoint in HF_HOME, if not cached yet
SAFETY_MARGIN_BYTES = 2 * GIB
QUOTA_MOUNT = "/home"


def dir_bytes(path) -> int:
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except FileNotFoundError:  # removed by a concurrent task
                pass
    return total


def load_settings() -> Settings:
    return Settings()


def merged_bytes(settings: Settings) -> int:
    """Latent payload of the merged files; the per-shard files hold the same numbers."""
    per_shard = ROWS_PER_SHARD[settings.split]
    if settings.limit is not None:
        per_shard = min(per_shard, settings.limit)
    rows = len(settings.shard_ids) * per_shard
    return rows * len(settings.taps) * len(settings.variants) * settings.dim * FLOAT_BYTES


def existing_bytes(settings: Settings) -> int:
    return dir_bytes(settings.run_dir) if settings.run_dir.exists() else 0


def needed_bytes(settings: Settings) -> int:
    """Extra quota the run still needs at its peak: the merge, which holds the shard files and the merged
    files at once (a purge afterwards does not lower that peak)."""
    peak = max(0, 2 * merged_bytes(settings) - existing_bytes(settings))
    return peak + WEIGHTS_ALLOWANCE_BYTES + SAFETY_MARGIN_BYTES


def parse_xfs_quota(text: str) -> tuple[int, int] | None:
    """`xfs_quota -c 'quota -N -b -u USER' /home` -> (used, effective limit) in bytes; None if unreadable.

    The line is `<device> used soft hard warnings [grace] <mount>` in KiB; a long device name may sit on its own
    line, so the digits are searched across the whole output. A limit of 0 means none; the tighter of the
    soft and hard limits is what binds once the soft limit's grace period has run out.
    """
    tokens = text.split()
    for i in range(len(tokens) - 2):
        if all(t.isdigit() for t in tokens[i : i + 3]):
            used, soft, hard = (int(t) * 1024 for t in tokens[i : i + 3])
            limits = [v for v in (soft, hard) if v > 0]
            return (used, min(limits)) if limits else None
    return None


def read_quota_headroom() -> int | None:
    try:
        out = subprocess.run(
            ["xfs_quota", "-c", f"quota -N -b -u {getpass.getuser()}", QUOTA_MOUNT],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    parsed = parse_xfs_quota(out)
    return None if parsed is None else parsed[1] - parsed[0]


def check(settings: Settings, headroom: int | None) -> tuple[bool, str]:
    need = needed_bytes(settings)
    what = (
        f"{settings.model_size} {settings.split} shards {settings.shard_ids[0]}-{settings.shard_ids[-1]}, "
        f"variants {','.join(settings.variants)}, {len(settings.taps)} layers"
    )
    if headroom is None:
        return True, f"disk check skipped: cannot read the quota here; {what} needs about {need / GIB:.1f} GiB at its peak"
    if headroom < need:
        return False, (
            f"not enough quota: {what} needs {need / GIB:.1f} GiB at its peak "
            f"(shard files + merged files + weights + margin), {headroom / GIB:.1f} GiB free in {QUOTA_MOUNT}. "
            "Free space, or run fewer variants with --variants layer_norm_last."
        )
    return True, f"disk ok: {what} needs {need / GIB:.1f} GiB at its peak, {headroom / GIB:.1f} GiB free in {QUOTA_MOUNT}"


def main() -> int:
    ok, message = check(load_settings(), read_quota_headroom())
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
