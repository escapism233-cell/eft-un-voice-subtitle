from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import UnityPy

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
SRC_RAW = Path(os.environ.get("EFT_RAW_BUNDLES", str(ROOT / "raw_bundles")))
DB_PATH = ROOT / "data" / "eft_subs.sqlite"
NOISE_ROOT = ROOT / "data" / "noise_pool"
NEG_ROOT = ROOT / "data" / "hard_negatives"
MANIFEST_OUT = ROOT / "data" / "noise_manifest.json"

sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import SAMPLE_RATE, load_audio_16k_mono, resample_to_16k  # noqa: E402
from data.unitypy_v23_patch import apply_unity6000_5_mhtt_patch  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

INVALID_WIN_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize(name: str) -> str:
    s = INVALID_WIN_CHARS_RE.sub("_", name).strip().rstrip(". ")
    return s or "clip"


def write_wav_16k(audio_16k: np.ndarray, out_path: Path) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio_16k, -1.0, 1.0).astype(np.float32)
    sf.write(str(out_path), clipped, SAMPLE_RATE, subtype="PCM_16", format="WAV")
    return float(len(clipped)) / SAMPLE_RATE


def extract_bundle_worker(bundle_path: Path, out_dir: Path, max_count: int, mode: str, seed: int, out_json: Path) -> None:
    apply_unity6000_5_mhtt_patch()
    rng = random.Random(seed)
    env = UnityPy.load(str(bundle_path))
    objs = [o for o in env.objects if o.type.name == "AudioClip"]

    # Group by prefix for diverse sampling
    by_prefix: dict[str, list[tuple[Any, str]]] = defaultdict(list)
    for o in objs:
        try:
            c = o.read()
        except Exception:
            continue
        name = str(getattr(c, "m_Name", "") or "")
        if mode == "movement":
            if "recorder_button" in name.lower():
                continue
        prefix = name.split("_")[0].lower() if name else "x"
        by_prefix[prefix].append((o, name))

    for lst in by_prefix.values():
        rng.shuffle(lst)

    selected: list[tuple[Any, str]] = []
    if max_count <= 0 or sum(len(v) for v in by_prefix.values()) <= max_count:
        for lst in by_prefix.values():
            selected.extend(lst)
    else:
        # Round-robin across prefixes for maximum diversity
        keys = sorted(by_prefix.keys())
        rng.shuffle(keys)
        pos = {k: 0 for k in keys}
        while len(selected) < max_count:
            progressed = False
            for k in keys:
                if pos[k] < len(by_prefix[k]):
                    selected.append(by_prefix[k][pos[k]])
                    pos[k] += 1
                    progressed = True
                    if len(selected) >= max_count:
                        break
            if not progressed:
                break

    exported = 0
    failed = 0
    total_dur = 0.0
    for idx, (o, name) in enumerate(selected):
        try:
            c = o.read()
            sd = c.samples
            if not sd:
                raise RuntimeError("empty samples")
            _, payload = next(iter(sd.items()))
            raw, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
            if raw.ndim == 2:
                raw = np.mean(raw, axis=1, dtype=np.float32)
            # Cap single clip at 12s to keep noise pool compact and fast
            if len(raw) > int(sr * 12):
                raw = raw[: int(sr * 12)]
            a16 = resample_to_16k(raw, sr)
            if len(a16) < int(SAMPLE_RATE * 0.10):
                continue
            out_path = out_dir / f"{idx:04d}_{sanitize(name)}.wav"
            total_dur += write_wav_16k(a16, out_path)
            exported += 1
        except Exception:
            failed += 1

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"bundle": str(bundle_path), "exported": exported, "failed": failed, "duration_sec": round(total_dur, 2)}),
        encoding="utf-8",
    )
    print(f"  [WORKER] {out_dir.name:<18} | exported={exported:>3} | failed={failed} | dur={total_dur:.1f}s", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def run_worker(bundle_rel: str, out_dir: Path, max_count: int, mode: str, seed: int, tmp_dir: Path) -> dict[str, Any]:
    bp = SRC_RAW / bundle_rel
    if not bp.is_file():
        raise FileNotFoundError(f"Missing raw bundle copy: {bp}")
    out_json = tmp_dir / f"{out_dir.name}_{bp.stem}.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str(bp),
            "--out-dir",
            str(out_dir),
            "--max-count",
            str(max_count),
            "--mode",
            mode,
            "--seed",
            str(seed),
            "--out-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.stdout:
        print(proc.stdout.strip(), flush=True)
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(f"Worker crashed for {bundle_rel} rc={proc.returncode}: {proc.stderr[-500:]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def copy_from_db_roles(conn: sqlite3.Connection, sub_source_filter: str | None, category_filter: str | None, role_filter: str, out_dir: Path) -> dict[str, Any]:
    clauses = ["role=?"]
    params: list[Any] = [role_filter]
    if sub_source_filter is not None:
        clauses.append("sub_source=?")
        params.append(sub_source_filter)
    if category_filter is not None:
        clauses.append("category=?")
        params.append(category_filter)
    rows = conn.execute(
        f"SELECT audio_id, clip_name, file_path FROM audio_entries WHERE {' AND '.join(clauses)} ORDER BY audio_id",
        params,
    ).fetchall()
    exported = 0
    total_dur = 0.0
    for aid, cname, rel_fp in rows:
        a16 = load_audio_16k_mono(ROOT / rel_fp)
        if len(a16) > SAMPLE_RATE * 15:
            a16 = a16[: SAMPLE_RATE * 15]
        out_path = out_dir / f"{aid}_{sanitize(cname)}.wav"
        total_dur += write_wav_16k(a16, out_path)
        exported += 1
    return {"exported": exported, "duration_sec": round(total_dur, 2)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--max-count", type=int, default=0)
    parser.add_argument("--mode", type=str, default="generic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    if args.worker is not None:
        extract_bundle_worker(args.worker, args.out_dir, args.max_count, args.mode, args.seed, args.out_json)
        return 0

    t0 = time.perf_counter()
    tmp_dir = ROOT / "cache" / "tmp" / "noise_workers"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {"noise_pool": {}, "hard_negatives": {}}

    try:
        print("=== BUILDING NOISE POOL (16kHz mono PCM_16) ===", flush=True)
        # 1. Gunshots (200 from sharedassets786.assets)
        stats["noise_pool"]["gunshots"] = run_worker(
            "eft_data/sharedassets786.assets", NOISE_ROOT / "gunshots", 200, "gunshots", 42, tmp_dir
        )
        # 2. Movement (180 from sounds.bundle)
        stats["noise_pool"]["movement"] = run_worker(
            "extra_bundles/audio/prefabs/movement/sounds.bundle", NOISE_ROOT / "movement", 180, "movement", 43, tmp_dir
        )
        # 3. Explosions (all 11 artillery + all 11 tripwire)
        exp_a = run_worker(
            "extra_bundles/audio/data/soundcontainers/artilleryshellingsounds.bundle", NOISE_ROOT / "explosions", 0, "explosions", 44, tmp_dir
        )
        exp_b = run_worker(
            "extra_bundles/audio/data/soundcontainers/tripwiresoundstorage.bundle", NOISE_ROOT / "explosions", 0, "explosions", 45, tmp_dir
        )
        stats["noise_pool"]["explosions"] = {
            "exported": exp_a["exported"] + exp_b["exported"],
            "failed": exp_a["failed"] + exp_b["failed"],
            "duration_sec": round(exp_a["duration_sec"] + exp_b["duration_sec"], 2),
        }
        # 4. Item drops (50)
        stats["noise_pool"]["item_drops"] = run_worker(
            "extra_bundles/audio/prefabs/items/itemdropsounds.bundle", NOISE_ROOT / "item_drops", 50, "items", 46, tmp_dir
        )

        # 5. Radio static & ambience from already-extracted D: WAVs
        conn = sqlite3.connect(str(DB_PATH))
        static_rows = conn.execute(
            "SELECT audio_id, clip_name, file_path FROM audio_entries WHERE role='noise_aug' AND sub_source != 'menu_ambience' ORDER BY audio_id"
        ).fetchall()
        st_dur = 0.0
        for aid, cname, rel_fp in static_rows:
            a16 = load_audio_16k_mono(ROOT / rel_fp)
            st_dur += write_wav_16k(a16, NOISE_ROOT / "radio_static" / f"{aid}_{sanitize(cname)}.wav")
        stats["noise_pool"]["radio_static"] = {"exported": len(static_rows), "duration_sec": round(st_dur, 2)}

        # 6. Ambience: 40 non-overlapping 5-second slices from amb_menu_untar_01 & 02
        amb_rows = conn.execute(
            "SELECT audio_id, clip_name, file_path FROM audio_entries WHERE sub_source='menu_ambience' ORDER BY audio_id"
        ).fetchall()
        amb_cnt = 0
        amb_dur = 0.0
        slice_len = SAMPLE_RATE * 5
        for aid, cname, rel_fp in amb_rows:
            a16 = load_audio_16k_mono(ROOT / rel_fp)
            step = max(slice_len, len(a16) // 20)
            for si in range(20):
                start = si * step
                if start + slice_len > len(a16):
                    break
                amb_dur += write_wav_16k(a16[start : start + slice_len], NOISE_ROOT / "ambience" / f"{aid}_s{si:02d}.wav")
                amb_cnt += 1
        stats["noise_pool"]["ambience"] = {"exported": amb_cnt, "duration_sec": round(amb_dur, 2)}

        print("\n=== BUILDING HARD NEGATIVES POOL (non-target human speech) ===", flush=True)
        # 1. Boss / Scav / Zombie (300 from phrases.bundle)
        stats["hard_negatives"]["boss_scav_zombie"] = run_worker(
            "extra_bundles/audio/prefabs/phrases/phrases.bundle", NEG_ROOT / "boss_scav_zombie", 300, "phrases", 47, tmp_dir
        )
        # 2. Excluded BTR voice lines (110)
        stats["hard_negatives"]["btr_voice"] = copy_from_db_roles(conn, "btr_voice", None, "hard_negative", NEG_ROOT / "btr_voice")
        # 3. UN non-speech (83 breath/agony/death/hurt)
        stats["hard_negatives"]["un_nonspeech"] = copy_from_db_roles(conn, None, "non_speech", "hard_negative", NEG_ROOT / "un_nonspeech")
        # 4. Terminal VSRF other voices (14)
        stats["hard_negatives"]["terminal_other"] = copy_from_db_roles(conn, "terminal_other", None, "hard_negative", NEG_ROOT / "terminal_other")
        conn.close()
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Note: explosions subfolder holds merged files from 2 workers; recount actual WAVs on disk for ground truth
    for group_name, base_dir in (("noise_pool", NOISE_ROOT), ("hard_negatives", NEG_ROOT)):
        for sub_dir in sorted(base_dir.iterdir()):
            if not sub_dir.is_dir():
                continue
            wavs = list(sub_dir.glob("*.wav"))
            dur = sum(sf.info(str(w)).duration for w in wavs)
            stats[group_name][sub_dir.name] = {"file_count": len(wavs), "duration_sec": round(dur, 2)}

    stats["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    MANIFEST_OUT.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== NOISE & HARD-NEGATIVE SUMMARY ===")
    for grp in ("noise_pool", "hard_negatives"):
        tot_n = sum(v["file_count"] for v in stats[grp].values())
        tot_d = sum(v["duration_sec"] for v in stats[grp].values())
        print(f"  [{grp}] total={tot_n} files, {tot_d:.1f}s")
        for k, v in stats[grp].items():
            print(f"    - {k:<18}: {v['file_count']:>4} files | {v['duration_sec']:>7.1f}s")
    print(f"Saved: {MANIFEST_OUT} ({stats['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
