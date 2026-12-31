from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))

from common.audio_features import SAMPLE_RATE, WINDOW_SAMPLES, compute_log_mel, load_audio_16k_mono  # noqa: E402
from db.sync_translations import sync_from_csv  # noqa: E402
from runtime.audio_capture import WasapiLoopbackCapture, validate_wasapi_loopback_device  # noqa: E402
from runtime.inference_engine import (  # noqa: E402
    InferenceResult,
    OnnxVoiceEngine,
    TriggerGuard,
    compute_labels_sha256,
    validate_labels_manifest,
)
from train.augment_gpu import LogMelFrontend  # noqa: E402


def _make_res(
    class_idx: int = 1,
    label_key: str = "pg_test",
    top1_prob: float = 0.92,
    bg_prob: float = 0.02,
    rms: float = 0.01,
    active_rms: float = 0.02,
    dur: float = 2.5,
) -> InferenceResult:
    return InferenceResult(
        class_idx=class_idx,
        label_key=label_key,
        category="un_voice",
        en_text="test",
        zh_text="测试",
        bg_prob=bg_prob,
        top1_prob=top1_prob,
        top2_prob=0.01,
        rms=rms,
        infer_ms=1.0,
        action_type="command",
        priority="high",
        needs_manual_review=False,
        active_rms=active_rms,
        clip_duration_sec=dur,
    )


class PipelineRegressionTests(unittest.TestCase):
    def test_stale_capture_no_retrigger(self) -> None:
        guard = TriggerGuard(cooldown_sec=5.0)
        res = _make_res(top1_prob=0.98, bg_prob=0.01, rms=0.02, active_rms=0.03)
        # First fresh frame triggers once
        self.assertTrue(guard.update(res, 1.0))
        # Simulate frozen snapshot generation for 30s -> reset_state called, never retriggers
        last_gen = 5
        triggers = 0
        for t in np.arange(1.25, 31.0, 0.25):
            gen = 5  # unchanged!
            if gen == last_gen:
                guard.reset_state(reset_floor=False)
                continue
            if guard.update(res, float(t)):
                triggers += 1
        self.assertEqual(triggers, 0)
        self.assertEqual(guard._streak, 0)

    def test_non_loopback_device_rejected_and_terminated(self) -> None:
        mic_dev = {
            "index": 3,
            "name": "USB Microphone",
            "hostApi": 2,
            "isLoopbackDevice": False,
            "maxInputChannels": 1,
            "defaultSampleRate": 48000.0,
        }
        with self.assertRaises(ValueError):
            validate_wasapi_loopback_device(mic_dev, wasapi_idx=2)

        non_wasapi = {**mic_dev, "hostApi": 0, "isLoopbackDevice": True}
        with self.assertRaises(ValueError):
            validate_wasapi_loopback_device(non_wasapi, wasapi_idx=2)

        fake_pa = mock.MagicMock()
        fake_pa.get_host_api_info_by_type.return_value = {"index": 2}
        fake_pa.get_device_info_by_index.return_value = mic_dev
        with mock.patch("runtime.audio_capture.pyaudio.PyAudio", return_value=fake_pa):
            cap = WasapiLoopbackCapture(device_index=3)
            with self.assertRaises(ValueError):
                cap.start()
        fake_pa.terminate.assert_called_once()
        fake_pa.open.assert_not_called()

    def test_runtime_label_integrity_guards(self) -> None:
        good_labels = [
            {"class_idx": 0, "label_key": "__BACKGROUND__"},
            {"class_idx": 1, "label_key": "pg_a"},
            {"class_idx": 2, "label_key": "pg_b"},
        ]
        good_meta = {"labels": good_labels, "labels_sha256": compute_labels_sha256(good_labels)}
        self.assertEqual(len(validate_labels_manifest(good_meta, onnx_num_classes=3)), 3)

        # Wrong class count
        with self.assertRaises(ValueError):
            validate_labels_manifest(good_meta, onnx_num_classes=4)

        # Reordered equal-size labels with stale hash
        reordered = [good_labels[0], {"class_idx": 1, "label_key": "pg_b"}, {"class_idx": 2, "label_key": "pg_a"}]
        with self.assertRaises(ValueError):
            validate_labels_manifest({"labels": reordered, "labels_sha256": good_meta["labels_sha256"]}, onnx_num_classes=3)

        # Wrong background index
        bad_bg = [{"class_idx": 0, "label_key": "not_bg"}, good_labels[1]]
        with self.assertRaises(ValueError):
            validate_labels_manifest({"labels": bad_bg}, onnx_num_classes=2)

    @unittest.skipUnless(
        (ROOT / "data" / "eft_subs.sqlite").is_file()
        and (ROOT / "data" / "translations_edit.csv").is_file()
        and (ROOT / "models" / "labels.json").is_file(),
        "Requires local private dataset files (gitignored)",
    )
    def test_sync_csv_validation_rejects_malformed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            db_copy = tdir / "eft_subs.sqlite"
            csv_copy = tdir / "translations_edit.csv"
            json_copy = tdir / "eft_subs.json"
            lbl_copy = tdir / "labels.json"
            shutil.copy2(ROOT / "data" / "eft_subs.sqlite", db_copy)
            shutil.copy2(ROOT / "data" / "translations_edit.csv", csv_copy)
            shutil.copy2(ROOT / "models" / "labels.json", lbl_copy)

            c = sqlite3.connect(str(db_copy))
            try:
                before = c.execute("SELECT zh_text FROM audio_entries WHERE audio_id='aud_0001'").fetchone()[0]
            finally:
                c.close()

            with csv_copy.open("r", encoding="utf-8-sig", newline="") as f:
                r = csv.DictReader(f)
                cols = list(r.fieldnames or [])
                rows = list(r)

            # 1. Missing required column
            bad1 = tdir / "bad_col.csv"
            with bad1.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[c for c in cols if c != "zh_text"])
                w.writeheader()
                for row in rows[:5]:
                    w.writerow({k: v for k, v in row.items() if k != "zh_text"})
            with self.assertRaises(ValueError):
                sync_from_csv(db_copy, bad1, json_copy, lbl_copy)

            # 2. Duplicate ID
            bad2 = tdir / "bad_dup.csv"
            with bad2.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerow(rows[0])
                w.writerow(rows[0])
            with self.assertRaises(ValueError):
                sync_from_csv(db_copy, bad2, json_copy, lbl_copy)

            # 3. Invalid enum & invalid bool
            bad3 = tdir / "bad_enum.csv"
            mut = dict(rows[0])
            mut["action_type"] = "bogus"
            with bad3.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerow(mut)
            with self.assertRaises(ValueError):
                sync_from_csv(db_copy, bad3, json_copy, lbl_copy)

            bad4 = tdir / "bad_bool.csv"
            mut2 = dict(rows[0])
            mut2["needs_manual_review"] = "maybe"
            with bad4.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerow(mut2)
            with self.assertRaises(ValueError):
                sync_from_csv(db_copy, bad4, json_copy, lbl_copy)

            c = sqlite3.connect(str(db_copy))
            try:
                after = c.execute("SELECT zh_text FROM audio_entries WHERE audio_id='aud_0001'").fetchone()[0]
            finally:
                c.close()
            self.assertEqual(before, after)

    def test_triggerguard_adaptive_floor_freeze_and_rearm(self) -> None:
        g = TriggerGuard(
            energy_threshold=0.0015,
            adaptive_energy_gate=True,
            adaptive_floor_margin=1.35,
            energy_threshold_max=0.006,
            short_clip_sec=1.5,
            short_clip_conf_threshold=0.90,
            short_clip_min_hits=2,
            short_clip_fast_path_conf=None,
            cooldown_sec=5.0,
        )
        # Sustained loud target speech (cls!=0, high prob) must NOT inflate ambient floor
        for i in range(20):
            g.update(_make_res(class_idx=1, label_key="pg_loud", top1_prob=0.92, rms=0.01, dur=2.5), float(i) * 0.25)
        self.assertEqual(len(g._rms_history), 0)
        self.assertAlmostEqual(g.effective_energy_threshold(), 0.0015, places=6)

        # Short clip (< 1.5s) at 0.99 conf MUST NOT bypass min_hits=2 when short_clip_fast_path_conf=None
        short_res = _make_res(class_idx=2, label_key="pg_short", top1_prob=0.99, bg_prob=0.001, dur=1.1)
        self.assertFalse(g.update(short_res, 10.0))
        self.assertTrue(g.update(short_res, 10.25))
        # Streak must be reset after trigger so after cooldown it requires 2 fresh hits again
        self.assertEqual(g._streak, 0)
        self.assertFalse(g.update(short_res, 20.0))
        self.assertTrue(g.update(short_res, 20.25))

    def test_logmel_feature_parity_edge_cases(self) -> None:
        fe = LogMelFrontend().to("cpu")
        t = np.arange(WINDOW_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        impulse = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        impulse[WINDOW_SAMPLES // 2] = 0.8
        rng = np.random.default_rng(7)
        quiet_tone = (0.015 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        wav_path = ROOT / "reports" / "e2e_test_mix.wav"
        cases = {
            "silence": np.zeros(WINDOW_SAMPLES, dtype=np.float32),
            "impulse": impulse,
            "quiet_tone": quiet_tone,
            "noise": rng.normal(0.0, 0.05, size=WINDOW_SAMPLES).astype(np.float32),
        }
        if wav_path.is_file():
            cases["real_wav"] = load_audio_16k_mono(wav_path)[:WINDOW_SAMPLES]
        for name, sig in cases.items():
            ref = compute_log_mel(sig, cmvn=True)
            with torch.no_grad():
                out = fe(torch.from_numpy(sig).unsqueeze(0), cmvn=True).squeeze(0).squeeze(0).numpy()
            self.assertTrue(np.all(np.isfinite(ref)), f"Non-finite numpy logmel on {name}")
            self.assertTrue(np.all(np.isfinite(out)), f"Non-finite torch logmel on {name}")
            self.assertLess(float(np.max(np.abs(ref - out))), 5e-4, f"Parity diff too large on {name}")

    def test_runtime_anti_cheat_boundary(self) -> None:
        pattern = re.compile(
            r"\b(OpenProcess|ReadProcessMemory|WriteProcessMemory|EnumProcesses|"
            r"CreateToolhelp32Snapshot|FindWindow|SetWindowsHookEx|d3d11|dxgi|"
            r"BitBlt|Present|GetAsyncKeyState|SendInput)\b"
        )
        hits = []
        for p in sorted((ROOT / "src" / "runtime").glob("*.py")):
            for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
                if pattern.search(line):
                    hits.append(f"{p.name}:{ln}: {line}")
        self.assertEqual(hits, [], f"Forbidden APIs found: {hits}")

    @unittest.skipUnless(
        (ROOT / "data" / "eft_subs.sqlite").is_file()
        and (ROOT / "models" / "eft_voice_cls.onnx").is_file()
        and (ROOT / "models" / "labels.json").is_file(),
        "Requires local private dataset and trained ONNX model (gitignored)",
    )
    def test_calibrated_text_safety_invariants(self) -> None:
        conn = sqlite3.connect(str(ROOT / "data" / "eft_subs.sqlite"))
        conn.row_factory = sqlite3.Row
        missing_zh = conn.execute(
            "SELECT COUNT(*) FROM audio_entries WHERE role IN ('target','long_tape_baseline','duplicate_alias') AND TRIM(COALESCE(zh_text,''))=''"
        ).fetchone()[0]
        self.assertEqual(missing_zh, 0)

        for pg in ("pg_un_voice_0348",):
            r = conn.execute("SELECT needs_manual_review, zh_text FROM audio_entries WHERE phrase_group_id=? LIMIT 1", (pg,)).fetchone()
            self.assertEqual(int(r["needs_manual_review"]), 0, f"{pg} should be resolved after direct audio listening")
            self.assertEqual(r["zh_text"], "【警告开火】拒不服从，开火！")

        high_rev = conn.execute(
            "SELECT COUNT(*) FROM audio_entries WHERE role IN ('target','long_tape_baseline') AND priority='high' AND needs_manual_review=1"
        ).fetchone()[0]
        self.assertEqual(high_rev, 0, "All high-priority manual reviews should be resolved")

        split_expected = {
            "pg_un_voice_0515": "status",
            "pg_un_voice_0515_add": "status",
            "pg_un_voice_0786": "prohibition",
            "pg_un_voice_0786_clr": "status",
            "pg_un_voice_1058": "prohibition",
            "pg_un_voice_1058_cnf": "status",
        }
        for pg, exp_act in split_expected.items():
            r = conn.execute(
                "SELECT needs_manual_review, action_type FROM audio_entries WHERE phrase_group_id=? AND role IN ('target','long_tape_baseline') LIMIT 1",
                (pg,),
            ).fetchone()
            self.assertIsNotNone(r, f"Missing split group {pg}")
            self.assertEqual(int(r["needs_manual_review"]), 0, f"{pg} should be resolved")
            self.assertEqual(r["action_type"], exp_act, f"{pg} action_type mismatch")

        r_2201 = conn.execute("SELECT needs_manual_review FROM audio_entries WHERE phrase_group_id='pg_raw_aud_2201' LIMIT 1").fetchone()
        self.assertEqual(int(r_2201["needs_manual_review"]), 1, "pg_raw_aud_2201 should stay flagged for manual review")

        bad_disarm = conn.execute(
            "SELECT COUNT(*) FROM audio_entries WHERE role='target' AND tag_banks='Disarm' AND needs_manual_review=0 AND zh_text LIKE '【禁持械】%'"
        ).fetchone()[0]
        self.assertEqual(bad_disarm, 0)

        for pg in ("pg_un_voice_0508", "pg_un_voice_0511"):
            zh = conn.execute("SELECT zh_text FROM audio_entries WHERE phrase_group_id=? LIMIT 1", (pg,)).fetchone()[0]
            self.assertIn("启动审查", zh)

        for pg in ("pg_un_voice_0055", "pg_un_voice_0064", "pg_un_voice_0687"):
            act = conn.execute("SELECT action_type FROM audio_entries WHERE phrase_group_id=? LIMIT 1", (pg,)).fetchone()[0]
            self.assertEqual(act, "command")
        conn.close()

        # Verify live labels.json integrity, 1287 classes, split keys & max_duration_sec via OnnxVoiceEngine
        engine = OnnxVoiceEngine()
        meta = json.loads((ROOT / "models" / "labels.json").read_text(encoding="utf-8"))
        self.assertEqual(int(meta["num_classes"]), 1287)
        self.assertIn("labels_sha256", meta)
        self.assertEqual(meta["labels_sha256"], compute_labels_sha256(meta["labels"]))
        label_keys = {x["label_key"] for x in engine.labels}
        for pg in split_expected:
            self.assertIn(pg, label_keys, f"Split key {pg} missing in labels.json")
        mixed = next(x for x in engine.labels if x["label_key"] == "pg_un_voice_0031")
        self.assertGreater(float(mixed["max_duration_sec"]), 1.5)


if __name__ == "__main__":
    unittest.main()
