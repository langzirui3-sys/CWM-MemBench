"""Synthetic fixtures and an optional read-only replay against archived metrics."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import av
import cv2
import numpy as np

import eval_cwm_membench as bench


class TestEvaluation(unittest.TestCase):
    def test_static_scores_use_frozen_first_visit(self):
        class Feature:
            def lpips(self, first, second, **kwargs):
                return [float(np.abs(a[0].astype(float)-b[0]).mean()/255)
                        for a,b in zip(first,second,strict=True)]

            def patch_cosine(self, first, second, **kwargs):
                return [1.0] * len(first)

        fixture = np.full((16, 24, 3), 128, dtype=np.uint8)
        reference = fixture.copy()
        reference[4:12, 6:18] = 200
        mask = np.zeros((1, 16, 24), dtype=bool)
        mask[:, 4:12, 6:18] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "masks.npz"
            np.savez(path, first=mask, **{"return": mask})
            frozen = dict(eval_pairs=[[1, 2]], mask_indices=[0])
            images = {1: fixture, 2: fixture}
            same_arm = bench.static_scores(images, frozen, path, Feature())
            shared = bench.static_scores(images, frozen, path, Feature(), {1: reference})
            self.assertEqual(same_arm["roi_lpips"], 0.)
            self.assertGreater(shared["roi_lpips"], 0.)
            self.assertLess(shared["roi_psnr_db"], same_arm["roi_psnr_db"])

    def test_eval_split_excludes_nonhistorical_anchor_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "frames.npy"
            np.save(path, np.zeros((2, 8, 16, 3), dtype=np.uint8))
            spec = dict(split="test_ready", id="fixture", status="ready", resolution=[16, 8],
                        fps=24, frames=2, eval_pairs=[[0,1]], metrics=["state"],
                        reference="shared_first_visit")
            with self.assertRaisesRegex(ValueError, "excludes f0"):
                bench.evaluate(spec, path, root, ["state"], reference=path)

    def test_dir_and_npy_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            imgs = p / "frames"
            imgs.mkdir()
            data = np.zeros((18,32,48,3),np.uint8)
            data[:, :, 18:24] = 255
            data[17, :, 18:24] = 0
            data[17, :, 21:27] = 255
            np.save(p/"frames.npy",data)
            for i, frame in enumerate(data):
                self.assertTrue(cv2.imwrite(str(imgs/f"{i:04d}.png"),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)))
            spec = dict(id="fixture",status="ready",metrics=["boundary","exposure"],
                        frames=18, resolution=[48,32], fps=24, exposure_frames=[16,17])
            expected = bench.evaluate(spec,p/"frames.npy",p,spec["metrics"])
            actual = bench.evaluate(spec,imgs,p,spec["metrics"])
            self.assertEqual(actual,expected)
            self.assertEqual(actual["exposure"]["17"]["clipped_fraction"],.125)
            self.assertGreater(actual["boundary"]["rgb_l1"]["mean"],0.)
            self.assertEqual(actual["boundary"]["vertical_canny_px"]["count"],1)
            (imgs/"0010.png").unlink()
            with self.assertRaises(ValueError):
                bench.evaluate(spec,imgs,p,spec["metrics"])

    def test_lossless_mp4_presentation(self):
        frames = np.zeros((4, 32, 48, 3), dtype=np.uint8)
        for i in range(4):
            frames[i, :, 5+i:11+i, i%3] = 255
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixture.mp4"
            with av.open(str(p), "w") as target:
                stream = target.add_stream("libx264rgb", rate=24)
                stream.width, stream.height, stream.pix_fmt = 48, 32, "rgb24"
                stream.options = {"crf": "0"}
                for frame in frames:
                    for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                        target.mux(packet)
                for packet in stream.encode():
                    target.mux(packet)
            actual = bench.load_frames(p, [0, 3], 4, [48,32], 24)
            self.assertTrue(np.array_equal(actual[0], frames[0]))
            self.assertTrue(np.array_equal(actual[3], frames[3]))
            with self.assertRaises(ValueError):
                bench.load_frames(p, [0], 5, [48,32], 24)
            with self.assertRaises(ValueError):
                bench.load_frames(p, [0], 4, [48,32], 30)

    def test_state_edited_and_unchanged(self):
        shape = (60,80)
        a,b = np.zeros((*shape,3),dtype=np.uint8),np.zeros((*shape,3),dtype=np.uint8)
        edit = np.zeros(shape,dtype=bool)
        edit[10:30,10:30] = True
        b[edit] = 255
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"masks.npz"
            np.savez(p,changed=edit[None],context=(~edit)[None])
            spec=dict(eval_pairs=[[1,2]],mask_indices=[0])
            d=bench.state_scores({2:b},spec,p,{1:a})
        self.assertEqual(d["sar_ap"],1.)
        self.assertEqual(d["ucr"],1.)
        self.assertEqual(d["context_ssim"],1.)

    def test_off_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            a,b=p/"a.npy",p/"b.npy"
            np.save(a,np.array([0.,2.,4.],dtype=np.float32))
            np.save(b,np.array([0.,-1.,4.],dtype=np.float32))
            self.assertEqual(bench.compare_latents(a,b)["max_abs"],3.)
            self.assertEqual(bench.compare_latents(a,a)["max_abs"],0.)
            np.save(b,np.array([0.,float("nan"),4.],dtype=np.float32))
            with self.assertRaises(ValueError):
                bench.compare_latents(a,b)

    def test_timing_and_asset_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            f=p/"runtime.json"
            f.write_text(json.dumps(dict(config=dict(frames=100),elapsed_s=10,
                                         sampling_fps=20,route_warmup_chunks=1,
                                         chunks=[dict(route_s=t) for t in (.1,.2,.4)])))
            d=bench.runtime_scores(f)
            self.assertAlmostEqual(d["route_ms"],150.)
            self.assertEqual(d["end_to_end_fps"],10.)
            self.assertEqual(d["sampling_fps"],20.)
            pin=hashlib.sha256(f.read_bytes()).hexdigest()
            self.assertEqual(bench.checked_asset(dict(path=f.name,sha256=pin),p),f.resolve())
            f.write_text(json.dumps(dict(config={"frames":100},runtime=dict(fps=9.0,end_to_end_fps=4.0,
                                                                            allocated_gib=1.5,reserved_gib=2.0))))
            archived = bench.runtime_scores(f)
            self.assertEqual(archived["sampling_fps"],9.0)
            self.assertEqual(archived["end_to_end_fps"],4.0)
            self.assertEqual(archived["peak_per_device"],[{"allocated":1.5,"reserved":2.0}])
            f.write_text(json.dumps(dict(device_peaks=[dict(allocated_gib=64.25,reserved_gib=72.57)],
                                         sample_s=18.0,decode_s=2.1,p95_chunk_s=5.3)))
            solar = bench.runtime_scores(f)
            self.assertEqual(solar["peak_per_device"],[{"allocated":64.25,"reserved":72.57}])
            self.assertEqual((solar["sample_s"],solar["decode_s"],solar["p95_chunk_s"]),(18.0,2.1,5.3))
            with self.assertRaises(ValueError):
                bench.checked_asset(dict(path=f.name,sha256=pin),p)

    def test_batch_coverage_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            video = p / "good.npy"
            np.save(video, np.zeros((3, 32, 48, 3), dtype=np.uint8))
            spec = dict(id="good", status="ready", protocol="fixture", tracks=[1,5],
                        metrics=["exposure"], frames=3, resolution=[48,32], fps=24, exposure_frames=[1])
            manifest = dict(tracks=[{"id":1}, {"id":5}],
                            cases=[spec,spec | {"id":"failed"},spec | {"id":"missing","tracks":[5]}])
            submissions = [dict(case="good",video=video),dict(case="failed",video=p/"missing.npy")]
            result = bench.suite_evaluate(manifest, submissions, p, "fixture")
            self.assertEqual(result["cases"]["good"]["metrics"]["exposure"]["1"]["clipped_fraction"], 0.)
            self.assertEqual(result["tracks"]["1"], dict(scored=["good"], failed=["failed"], missing_ready=[]))
            self.assertEqual(result["tracks"]["5"]["missing_ready"], ["missing"])

    def test_reference_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v, ref = root/"result.npy", root/"reference.npy"
            decoded = np.zeros((3,32,48,3), dtype=np.uint8)
            np.save(v, decoded)
            np.save(ref, decoded+1)
            spec = dict(id="pair", status="ready", frames=3, resolution=[48,32], fps=24,
                        metrics=["state"], eval_pairs=[[1,2]], reference="shared_first_visit",
                        reference_rgb_sha256={"1":hashlib.sha256(decoded[1]).hexdigest()})
            with self.assertRaisesRegex(ValueError, "Pinned reference RGB hash mismatch"):
                bench.evaluate(spec,v,root,["state"],reference=ref)

    def test_manifest_contract(self):
        artifact = os.environ.get("MEMBENCH_TEST_MANIFEST")
        manifest = Path(artifact) if artifact else bench.default_manifest()
        m=json.loads(manifest.read_text())
        self.assertEqual([x["id"] for x in m["tracks"]],list(range(1,7)))
        ids=[x["id"] for x in m["cases"]]
        self.assertEqual(len(ids),len(set(ids)))
        for row in m["cases"]:
            if row["status"]=="ready":
                self.assertTrue(all(0 < a < b < row["frames"] for a,b in row["eval_pairs"]))
                if row.get("targets"):
                    self.assertTrue(row["old_site_pose_equal"])
                    self.assertEqual(len(row["exact_pose_old_site_pairs"]), len(row["targets"]))
                else:
                    self.assertTrue(all(row["pose_equal"]))
                if row.get("reference") == "shared_first_visit":
                    needed = {str(a) for a,_ in row["eval_pairs"]+row.get("state_eval_pairs",[])}
                    self.assertEqual(set(row["reference_rgb_sha256"]), needed)
                self.assertEqual(len(row["sha256"]),64)


if __name__ == "__main__":
    unittest.main()
