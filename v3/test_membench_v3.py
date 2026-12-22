#!/usr/bin/env python3
"""Unit tests for MemBench v3 Phase 0: schema, lineage/dedup, adapters, evaluator & path isolation."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import adapters_v3
import eval_membench_v3
import lineage_v3
import metric_kernels_v3 as mk
import schema_v3


def _make_base_episode(
    episode_id: str = "ep_t1_001",
    track: int = 1,
    dataset: str = "TartanAir",
    scene: str = "CastleFortress",
    domain: str = "photoreal",
    reference_mode: str = "gt_rgb",
    split: str = "test_ready",
    frames: int = 120,
) -> dict:
    ep = {
        "schema_version": schema_v3.SCHEMA_VERSION,
        "episode_id": episode_id,
        "world_id": lineage_v3.canonical_world_id(dataset, scene),
        "source_dataset": dataset,
        "source_scene": scene,
        "primary_track": track,
        "split": split,
        "domain": domain,
        "reference_mode": reference_mode,
        "native_resolution": [320, 180],
        "frames": frames,
        "fps": 24,
        "prefix_frames": 1,
        "media": {"gt_rgb_path": "gt.npy"},
        "control": {
            "cameras_path": "cameras.npz",
            "actions_continuous_path": "actions_continuous.npy",
            "actions_discrete_path": "actions_discrete.jsonl",
        },
        "annotations": {
            "eval_pairs": [
                {"first": 20, "return": 90, "pair_type": "exact_pose", "loop_type": "natural_loop"},
            ],
            "masks_path": "masks.npz",
        },
    }
    if track == 2:
        ep["annotations"]["target_visible_in_prefix"] = False
    elif track == 3:
        ep["control"]["events_path"] = "events.jsonl"
        ep["annotations"]["edit_offscreen_verified"] = True
        ep["annotations"]["edit_type"] = "state_toggle"
    elif track == 5:
        ep["annotations"]["stationary_roi"] = [0.2, 0.2, 0.8, 0.8]
        ep["annotations"]["eval_pairs"] = [
            {"first": 10, "return": 11, "pair_type": "stationary_boundary", "loop_type": "stationary_hold"},
            {"first": 50, "return": 51, "pair_type": "stationary_boundary", "loop_type": "stationary_hold"},
        ]
    elif track == 6:
        ep["is_real_world"] = True
    return ep


class TestMemBenchV3Phase0(unittest.TestCase):
    def test_protected_output_paths_rejected(self):
        for bad in (
            "/tmp/results/cwm_membench_v1/out.json",
            "/tmp/results/cwm_membench_v2/out.json",
            "/tmp/results/icml_paper_main_table/out.json",
            "/mnt/dataset/solar_qsa_cache/leak.json",
            "/tmp/icml_deep_sidechannel_qsa_v2/out.json",
        ):
            with self.assertRaises(ValueError):
                lineage_v3.assert_safe_output_path(bad)
        ok = lineage_v3.assert_safe_output_path("/tmp/results/membench_v3/out.json")
        self.assertTrue(str(ok).endswith("results/membench_v3/out.json"))

    def test_qsa_and_dev_lineage_isolation(self):
        # All 13 QSA Art-Kubric scenes MUST be excluded; unseen IDs (e.g. 0013, 0015..0040) allowed.
        filtered = lineage_v3.filter_art_kubric_scene_ids([f"{i:04d}" for i in range(1, 21)])
        self.assertEqual(len(filtered["excluded_qsa_train"]), 13)
        self.assertIn("0014", filtered["excluded_qsa_train"])
        self.assertIn("0013", filtered["eligible"])
        self.assertIn("0015", filtered["eligible"])

        # VKITTI2: Scene02/06/18/20 blocked; Scene01 explicitly allowed and canonicalized across weather!
        self.assertFalse(lineage_v3.check_world_eligibility("vkitti2", "Scene02/clone")["eligible"])
        self.assertFalse(lineage_v3.check_world_eligibility("vkitti2", "Scene18/rain")["eligible"])
        vk1_clone = lineage_v3.check_world_eligibility("vkitti2", "Scene01/clone")
        vk1_sunset = lineage_v3.check_world_eligibility("vkitti2", "Scene01_sunset")
        self.assertTrue(vk1_clone["eligible"] and vk1_clone["in_registered_unseen_pool"])
        self.assertEqual(vk1_clone["world_id"], vk1_sunset["world_id"])

        # fancy20_a11..a20 registered unseen pool
        f11 = lineage_v3.check_world_eligibility("fancy20", "fancy20_a11")
        self.assertTrue(f11["eligible"] and f11["in_registered_unseen_pool"])
        self.assertEqual(f11["world_id"], "fancy20/a11")

        # Plaza alias == state_01 -> blocked in test_ready
        plaza = lineage_v3.check_world_eligibility("solarrenderer", "plaza")
        self.assertEqual(plaza["world_id"], "opencwm/state_01")
        self.assertFalse(plaza["eligible"])

        # Cross-case TartanAir alias dedup (JapaneseAlley == japanesealley)
        self.assertEqual(
            lineage_v3.canonical_world_id("TartanAir", "JapaneseAlley"),
            lineage_v3.canonical_world_id("tartanair2", "japanesealley"),
        )

    def test_cross_track_double_counting_blocked(self):
        e1 = _make_base_episode("ep_1", track=1, dataset="TartanAir", scene="CastleFortress")
        e4 = _make_base_episode("ep_4", track=4, dataset="TartanAir", scene="CastleFortress")
        res = lineage_v3.validate_manifest_dedup([e1, e4])
        self.assertFalse(res["valid"])
        self.assertTrue(any("Cross-track double-counting" in e for e in res["errors"]))

    def test_hard_gt_rgb_and_no_solar_coupling_rules(self):
        # Photoreal track MUST reject shared_first_visit
        bad_ref = _make_base_episode(domain="photoreal", reference_mode="shared_first_visit")
        errs = schema_v3.validate_episode(bad_ref)
        self.assertTrue(any("photoreal episodes MUST use reference_mode='gt_rgb'" in e for e in errs))

        # White-box diagnostic CAN use shared_first_visit
        ok_wb = _make_base_episode(
            episode_id="wb_diag_01",
            dataset="open-cwm",
            scene="rigid_03",
            track=2,
            domain="whitebox_diagnostic",
            reference_mode="shared_first_visit",
        )
        self.assertEqual(schema_v3.validate_episode(ok_wb), [])

        # SolarRenderer encoded.safetensors keys forbidden
        bad_solar = _make_base_episode()
        bad_solar["encoded_safetensors"] = "foo.safetensors"
        bad_solar["sha256_subject"] = "encoded.safetensors"
        errs_s = schema_v3.validate_episode(bad_solar)
        self.assertGreaterEqual(len(errs_s), 2)

    def test_manifest_hf_policy_enforced(self):
        ep = _make_base_episode()
        bad_manifest = {
            "schema_version": schema_v3.MANIFEST_SCHEMA_VERSION,
            "hf_policy": {"approved_account": "", "forbid_root_cache": False},
            "episodes": [ep],
        }
        res = schema_v3.validate_manifest(bad_manifest)
        self.assertFalse(res["valid"])
        good_manifest = {
            "schema_version": schema_v3.MANIFEST_SCHEMA_VERSION,
            "hf_policy": {"approved_account": "isolated_ci_account", "forbid_root_cache": True},
            "episodes": [ep],
        }
        res_ok = schema_v3.validate_manifest(good_manifest)
        self.assertTrue(res_ok["valid"], res_ok["errors"])

    def test_action_derivation_and_adapter_isolation(self):
        # Build 4 frames: move +0.5m forward (Z), then yaw +0.1 rad around Y-down, then strafe +0.2m right (X)
        c2w = np.repeat(np.eye(4, dtype=np.float64)[None, ...], 4, axis=0)
        c2w[1, :3, 3] = [0.0, 0.0, 0.5]
        cy, sy = math.cos(0.1), math.sin(0.1)
        R_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
        c2w[2, :3, :3] = R_yaw
        c2w[2, :3, 3] = [0.0, 0.0, 0.5]
        c2w[3] = c2w[2].copy()
        c2w[3, :3, 3] += R_yaw @ np.array([0.2, 0.0, 0.0])

        cont = adapters_v3.c2w_to_continuous_actions(c2w)
        self.assertEqual(cont.shape, (3, 6))
        self.assertAlmostEqual(float(cont[0, 2]), 0.5, places=5)
        self.assertAlmostEqual(float(cont[1, 3]), 0.1, places=5)
        self.assertAlmostEqual(float(cont[2, 0]), 0.2, places=5)

        disc = adapters_v3.continuous_to_discrete_actions(cont)
        self.assertEqual(disc[0]["keys"], ["W"])
        self.assertEqual(disc[1]["look_yaw_bin"], 1)
        self.assertEqual(disc[2]["keys"], ["D"])

        # Tier-1 pure RGB WM forbidden from reading depth_m
        chk_bad = adapters_v3.check_adapter_isolation("worldmem", ["prefix_rgb", "cameras", "depth_m"])
        self.assertFalse(chk_bad["valid"])
        self.assertEqual(chk_bad["violations"], ["depth_m"])
        chk_ok = adapters_v3.check_adapter_isolation("solar_proxymem", ["prefix_rgb", "cameras", "depth_m", "world_state"])
        self.assertTrue(chk_ok["valid"])

    def test_evaluator_end_to_end_all_tracks_and_resolution_adaptation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            T, H, W = 120, 180, 320
            # Build a realistic smooth architectural synthetic scene (gradients + blocks + crisp vertical edge)
            yy, xx = np.indices((H, W), dtype=np.float32)
            base = np.stack(
                [
                    np.clip(50 + 140 * (xx / W), 0, 255),
                    np.clip(60 + 120 * (yy / H), 0, 255),
                    np.clip(80 + 90 * ((xx + yy) / (W + H)), 0, 255),
                ],
                axis=-1,
            ).astype(np.uint8)
            gt = np.repeat(base[None, ...], T, axis=0)
            # Draw sharp vertical stripe for Track 5 edge stability test & distinct object patches
            gt[:, 40:140, 150:165, :] = 240
            gt[:, 40:140, 165:180, :] = 20
            gt[:, 60:110, 40:90, :] = [200, 60, 50]
            gt[:, 60:110, 210:260, :] = [200, 60, 50]
            np.save(root / "gt.npy", gt)

            # Submit at a DIFFERENT resolution (256x144, same 16:9 aspect ratio) to verify de-SolarRenderer flexibility!
            sub_small = np.stack([mk.resize_rgb(gt[t], 256, 144) for t in range(T)], axis=0)
            np.save(root / "sub_256x144.npy", sub_small)
            # Wrong aspect ratio (e.g. 200x200 square vs 16:9) MUST be rejected!
            sub_bad_ar = np.zeros((T, 200, 200, 3), dtype=np.uint8)
            np.save(root / "sub_bad_ar.npy", sub_bad_ar)

            # Track 1: Static Revisit with GT RGB
            m_static = np.zeros((1, H, W), dtype=bool)
            m_static[0, 50:130, 80:240] = True
            np.savez_compressed(root / "masks_t1.npz", first=m_static, return_=m_static, **{"return": m_static})
            ep1 = _make_base_episode("ep_t1", track=1)
            ep1["annotations"]["masks_path"] = "masks_t1.npz"
            res1 = eval_membench_v3.score_episode(ep1, root / "sub_256x144.npy", root)
            self.assertEqual(res1["submission_resolution"], [256, 144])
            self.assertGreater(res1["metrics"]["gt_roi_psnr_db"], 25.0)
            with self.assertRaises(ValueError):
                eval_membench_v3.score_episode(ep1, root / "sub_bad_ar.npy", root)

            # Track 6: Real-World Zero-Shot MUST enforce photoreal + gt_rgb + is_real_world
            ep6 = _make_base_episode("ep_t6", track=6, dataset="scannetpp", scene="scene_0a7cc12c0e")
            ep6["annotations"]["masks_path"] = "masks_t1.npz"
            res6 = eval_membench_v3.score_episode(ep6, root / "sub_256x144.npy", root)
            self.assertEqual(res6["primary_track"], 6)
            self.assertEqual(res6["reference_mode"], "gt_rgb")

            # Photoreal reference_override MUST raise ValueError
            with self.assertRaises(ValueError):
                eval_membench_v3.score_episode(ep1, root / "sub_256x144.npy", root, reference_override=root / "sub_256x144.npy")

            # Track 2: Dynamic Rigid + Anti-Ghosting
            m_first = np.zeros((1, H, W), dtype=bool)
            m_first[0, 60:110, 40:90] = True
            m_ret = np.zeros((1, H, W), dtype=bool)
            m_ret[0, 60:110, 210:260] = True
            np.savez_compressed(root / "masks_t2.npz", first=m_first, old_location=m_first, **{"return": m_ret})
            ep2 = _make_base_episode("ep_t2", track=2, dataset="art-kubric", scene="0015")
            ep2["annotations"]["masks_path"] = "masks_t2.npz"
            res2 = eval_membench_v3.score_episode(ep2, root / "gt.npy", root)
            self.assertGreater(res2["metrics"]["mor_gt_psnr_db"], 60.0)
            self.assertIsNotNone(res2["metrics"]["sgr_excess_histogram"])

            # Track 3: Off-Screen State Edit (perfect edit on changed region -> SAR AP == 1.0, UCR == 1.0)
            gt_edit = gt.copy()
            m_ch = np.zeros((1, H, W), dtype=bool)
            m_ch[0, 50:100, 60:110] = True
            m_ctx = np.zeros((1, H, W), dtype=bool)
            m_ctx[0, 50:100, 150:260] = True
            gt_edit[90, 50:100, 60:110] = 250 - gt_edit[20, 50:100, 60:110]
            gt_edit[90, 50:100, 150:260] = gt_edit[20, 50:100, 150:260]
            np.save(root / "gt_edit.npy", gt_edit)
            np.savez_compressed(root / "masks_t3.npz", changed=m_ch, context=m_ctx)
            ep3 = _make_base_episode("ep_t3", track=3, dataset="blender", scene="kitchen_door_01")
            ep3["media"]["gt_rgb_path"] = "gt_edit.npy"
            ep3["annotations"]["masks_path"] = "masks_t3.npz"
            res3 = eval_membench_v3.score_episode(ep3, root / "gt_edit.npy", root, edit_mode="text_edit")
            self.assertAlmostEqual(res3["metrics"]["sar_ap"], 1.0, places=6)
            self.assertAlmostEqual(res3["metrics"]["ucr"], 1.0, places=6)
            self.assertEqual(res3["metrics"]["edit_mode"], "text_edit")

            # Track 5: Stationary Stability & Exposure (identical frames -> 0 RGB L1 & 0 Canny px)
            gt_stat = np.repeat(gt[0:1], T, axis=0)
            np.save(root / "gt_stat.npy", gt_stat)
            ep5 = _make_base_episode("ep_t5", track=5, dataset="matrix_game", scene="castle_gate_01")
            ep5["media"]["gt_rgb_path"] = "gt_stat.npy"
            res5 = eval_membench_v3.score_episode(ep5, root / "gt_stat.npy", root)
            self.assertAlmostEqual(res5["metrics"]["stationary_rgb_l1"]["mean"], 0.0, places=6)
            self.assertAlmostEqual(res5["metrics"]["structural_canny_px"]["mean"], 0.0, places=6)
            self.assertAlmostEqual(res5["metrics"]["luma_drift_max_abs"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
