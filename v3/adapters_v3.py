"""Renderer-agnostic Model Adapter layer & Action/Pose derivation for MemBench v3.

Supports three clean evaluation tiers on the exact same Canonical World Episode:
- Tier 1 (Pure RGB + Pose/Action WMs): WorldMem, DFoT, VMem, Matrix-Game, CamI2V/CameraCtrl
  -> Consumes ONLY prefix RGB + continuous/discrete camera/action control (+ optional prompt).
  -> Strictly forbidden from accessing `geometry/` depth/instance/world_state during inference.
- Tier 2 (Off-Screen State Edit WMs, Track 3):
  -> Sub-tier `text_edit`: receives `events.jsonl` natural-language intervention at `t_edit`.
  -> Sub-tier `proxy_edit`: receives updated `geometry/` / `world_state.jsonl` structural delta.
- Tier 3 (White-Box / Structural-Proxy CWMs): SolarRenderer (+ ProxyMem/SG-Router), Streaming CWM
  -> Consumes prefix RGB + `geometry/{depth, semantic, world_state}` through an explicit
     model-side converter (`to_solar` / `to_duv`), scored against the SAME GT RGB as Tier 1!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ModelTierSpec:
    tier: str
    family: str
    allowed_inputs: tuple[str, ...]
    forbidden_inputs: tuple[str, ...]
    supports_tracks: tuple[int, ...]
    track3_edit_mode: str | None = None


BASELINE_REGISTRY: dict[str, ModelTierSpec] = {
    # Wave 1 priority baselines (pure RGB/Action + SolarRenderer family alignment loop)
    "worldmem": ModelTierSpec(
        tier="tier1_rgb_pose",
        family="pure_rgb_memory_wm",
        allowed_inputs=("prefix_rgb", "cameras", "actions_continuous", "prompts"),
        forbidden_inputs=("depth_m", "instance_id", "semantic_id", "world_state"),
        supports_tracks=(1, 2, 3, 4, 5, 6),
        track3_edit_mode="text_edit",
    ),
    "dfot": ModelTierSpec(
        tier="tier1_rgb_pose",
        family="history_guided_diffusion",
        allowed_inputs=("prefix_rgb", "cameras", "actions_continuous", "prompts"),
        forbidden_inputs=("depth_m", "instance_id", "semantic_id", "world_state"),
        supports_tracks=(1, 2, 4, 5, 6),
    ),
    "matrix_game": ModelTierSpec(
        tier="tier1_rgb_action",
        family="interactive_action_wm",
        allowed_inputs=("prefix_rgb", "actions_discrete", "prompts"),
        forbidden_inputs=("depth_m", "instance_id", "semantic_id", "world_state"),
        supports_tracks=(1, 2, 5, 6),
    ),
    "cami2v_bare": ModelTierSpec(
        tier="tier1_rgb_pose",
        family="sliding_window_camera_i2v",
        allowed_inputs=("prefix_rgb", "cameras", "actions_continuous", "prompts"),
        forbidden_inputs=("depth_m", "instance_id", "semantic_id", "world_state"),
        supports_tracks=(1, 2, 3, 4, 5, 6),
        track3_edit_mode="text_edit",
    ),
    # SolarRenderer + ProxyMem family (Tier 3 white-box, evaluated against SAME GT RGB on photoreal tracks)
    "solar_bare": ModelTierSpec(
        tier="tier3_whitebox_cwm",
        family="solarrenderer",
        allowed_inputs=("prefix_rgb", "cameras", "depth_m", "semantic_id", "world_state", "prompts"),
        forbidden_inputs=("gt_rgb_future",),
        supports_tracks=(1, 2, 3, 4, 5, 6),
        track3_edit_mode="proxy_edit",
    ),
    "solar_warp": ModelTierSpec(
        tier="tier3_whitebox_cwm",
        family="explicit_3d_warp",
        allowed_inputs=("prefix_rgb", "cameras", "depth_m", "semantic_id", "world_state", "prompts"),
        forbidden_inputs=("gt_rgb_future",),
        supports_tracks=(1, 2, 3, 4, 5, 6),
        track3_edit_mode="proxy_edit",
    ),
    "solar_ctl": ModelTierSpec(
        tier="tier3_whitebox_cwm",
        family="closing_the_loop",
        allowed_inputs=("prefix_rgb", "cameras", "depth_m", "semantic_id", "world_state", "prompts"),
        forbidden_inputs=("gt_rgb_future",),
        supports_tracks=(1, 2, 3, 4, 5, 6),
        track3_edit_mode="proxy_edit",
    ),
    "solar_proxymem": ModelTierSpec(
        tier="tier3_whitebox_cwm",
        family="proxymem",
        allowed_inputs=("prefix_rgb", "cameras", "depth_m", "semantic_id", "world_state", "prompts"),
        forbidden_inputs=("gt_rgb_future",),
        supports_tracks=(1, 2, 3, 4, 5, 6),
        track3_edit_mode="proxy_edit",
    ),
}


def c2w_to_continuous_actions(c2w: np.ndarray) -> np.ndarray:
    """Convert [T, 4, 4] OpenCV camera-to-world matrices (X-right, Y-down, Z-forward, meters)
    into [T-1, 6] local-frame relative 6-DoF delta actions:
      [dx_right_m, dy_down_m, dz_forward_m, dyaw_rad, dpitch_rad, droll_rad].
    """
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4) or len(c2w) < 2:
        raise ValueError(f"Expected c2w shape [T>=2, 4, 4], got {c2w.shape}")
    actions = np.zeros((len(c2w) - 1, 6), dtype=np.float32)
    for t in range(len(c2w) - 1):
        rel = np.linalg.inv(c2w[t]) @ c2w[t + 1]
        dx, dy, dz = rel[:3, 3]
        R = rel[:3, :3]
        # Intrinsic Y-X-Z (yaw around Y-down, pitch around X-right, roll around Z-forward)
        # For small per-frame deltas this is unambiguous and smooth.
        pitch = math.asin(max(-1.0, min(1.0, -float(R[1, 2]))))
        yaw = math.atan2(float(R[0, 2]), float(R[2, 2]))
        roll = math.atan2(float(R[1, 0]), float(R[1, 1]))
        actions[t] = (dx, dy, dz, yaw, pitch, roll)
    return actions


def continuous_to_discrete_actions(
    actions_continuous: np.ndarray,
    move_thresh_m: float = 0.015,
    rot_thresh_rad: float = 0.008,
) -> list[dict[str, Any]]:
    """Quantize [T-1, 6] continuous local delta actions into WASD + mouse look tokens
    compatible with interactive action world models (e.g., Matrix-Game).
    """
    arr = np.asarray(actions_continuous, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"Expected actions_continuous shape [N, 6], got {arr.shape}")
    tokens: list[dict[str, Any]] = []
    for t, (dx, dy, dz, dyaw, dpitch, droll) in enumerate(arr):
        keys: list[str] = []
        if dz > move_thresh_m:
            keys.append("W")
        elif dz < -move_thresh_m:
            keys.append("S")
        if dx > move_thresh_m:
            keys.append("D")
        elif dx < -move_thresh_m:
            keys.append("A")
        look_yaw = 1 if dyaw > rot_thresh_rad else (-1 if dyaw < -rot_thresh_rad else 0)
        look_pitch = 1 if dpitch > rot_thresh_rad else (-1 if dpitch < -rot_thresh_rad else 0)
        tokens.append(
            {
                "frame": t,
                "keys": keys,
                "mouse_dx": round(float(dyaw), 6),
                "mouse_dy": round(float(dpitch), 6),
                "look_yaw_bin": look_yaw,
                "look_pitch_bin": look_pitch,
                "delta_xyz_m": [round(float(dx), 6), round(float(dy), 6), round(float(dz), 6)],
            }
        )
    return tokens


def check_adapter_isolation(model_name: str, requested_inputs: list[str]) -> dict[str, Any]:
    """Verify a model adapter does not read forbidden inputs (e.g., pure RGB WM reading depth)."""
    if model_name not in BASELINE_REGISTRY:
        raise KeyError(f"Unregistered baseline '{model_name}'. Known: {sorted(BASELINE_REGISTRY)}")
    spec = BASELINE_REGISTRY[model_name]
    violations = sorted(set(requested_inputs) & set(spec.forbidden_inputs))
    unknown = sorted(set(requested_inputs) - set(spec.allowed_inputs) - set(spec.forbidden_inputs))
    return {
        "model": model_name,
        "tier": spec.tier,
        "valid": len(violations) == 0 and len(unknown) == 0,
        "violations": violations,
        "unknown_inputs": unknown,
    }
