"""Booster platform capability manifests (``caps/platform_caps_*.yaml``) and their loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

CAPS_DIR = Path(__file__).resolve().parent / 'caps'

# Used when no manifest is found, and per key when a manifest leaves a limit unset.
DEFAULT_CAPS = {
    'locomotion': {'max_vx_m_s': 1.0, 'max_vy_m_s': 0.3, 'max_wz_rad_s': 1.0},
    'head': {
        'yaw_min_rad': -1.0,
        'yaw_max_rad': 1.0,
        'pitch_min_rad': -0.3,
        'pitch_max_rad': 0.8,
    },
}


def default_caps_path(platform_model: str) -> Optional[Path]:
    """The packaged ``platform_caps_{k1,t1}.yaml`` for a platform model, or None if absent."""
    suffix = 'k1' if platform_model == 'booster_k1' else 't1'
    candidate = CAPS_DIR / f'platform_caps_{suffix}.yaml'
    return candidate if candidate.is_file() else None


def resolve_caps_path(platform_model: str, caps_file: str = '') -> Optional[Path]:
    """Resolve an explicit ``caps_file`` (a path, or a file name in ``CAPS_DIR``) or the default.

    Raises FileNotFoundError when an explicit ``caps_file`` matches neither.
    """
    raw = (caps_file or '').strip()
    if not raw:
        return default_caps_path(platform_model)
    direct = Path(raw)
    if direct.is_file():
        return direct
    packaged = CAPS_DIR / direct.name
    if packaged.is_file():
        return packaged
    raise FileNotFoundError(
        f'Explicit booster caps_file {raw!r} is neither an existing path nor a file in {CAPS_DIR}'
    )


def load_caps(platform_model: str, caps_file: str = '') -> dict[str, Any]:
    """Load a capability manifest; fall back to DEFAULT_CAPS when no default manifest exists."""
    path = resolve_caps_path(platform_model, caps_file)
    if path is not None:
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            return data
    return {
        'locomotion': dict(DEFAULT_CAPS['locomotion']),
        'head': dict(DEFAULT_CAPS['head']),
    }
