from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

# Register PyTorch CUDA DLLs before importing faster_whisper / ctranslate2
import torch

_torch_lib = Path(torch.__file__).parent / "lib"
if _torch_lib.is_dir():
    os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(_torch_lib))
        except OSError:
            pass

from faster_whisper import WhisperModel  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import load_audio_16k_mono  # noqa: E402
DB_PATH = ROOT / "data" / "eft_subs.sqlite"
JSON_PATH = ROOT / "data" / "eft_subs.json"
EDIT_CSV_PATH = ROOT / "data" / "translations_edit.csv"
REPORT_PATH = ROOT / "reports" / "whisper_report.json"
HF_CACHE = ROOT / "cache" / "hf"

EDIT_COLUMNS = [
    "audio_id",
    "category",
    "sub_source",
    "clip_name",
    "tag_banks",
    "lang_hint",
    "duration_sec",
    "phrase_group_id",
    "en_text",
    "zh_text",
    "asr_needs_review",
    "verified",
    "file_path",
]

# Keep apostrophes inside contractions, strip other punctuation
_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_phrase_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).lower().strip()
    s = s.replace("’", "'").replace("`", "'")
    s = _PUNCT_RE.sub(" ", s)
    s = re.sub(r"(?<!\w)'|'(?!\w)", " ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def load_whisper_model(model_name: str) -> tuple[WhisperModel, str]:
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        try:
            print(f"Loading Whisper '{model_name}' on CUDA (float16)...", flush=True)
            model = WhisperModel(
                model_name,
                device="cuda",
                compute_type="float16",
                download_root=str(HF_CACHE),
            )
            return model, f"cuda:float16 ({torch.cuda.get_device_name(0)})"
        except Exception as exc:
            print(f"[WARN] CUDA init failed ({exc}); falling back to CPU int8...", flush=True)
    print(f"Loading Whisper '{model_name}' on CPU (int8, 12 threads)...", flush=True)
    model = WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        cpu_threads=12,
        download_root=str(HF_CACHE),
    )
    return model, "cpu:int8"


def export_views(conn: sqlite3.Connection) -> None:
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM audio_entries ORDER BY category, sub_source, audio_id")]
    JSON_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with EDIT_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EDIT_COLUMNS)
        writer.writeheader()
        for r in rows:
            if r["role"] in ("target", "long_tape_baseline", "duplicate_alias"):
                writer.writerow({k: r.get(k, "") for k in EDIT_COLUMNS})


def assign_phrase_groups(conn: sqlite3.Connection) -> dict[str, Any]:
    conn.row_factory = sqlite3.Row
    targets = conn.execute(
        "SELECT audio_id, category, sub_source, clip_name, lang_hint, detected_lang, en_text, asr_needs_review "
        "FROM audio_entries WHERE role='target' ORDER BY category, audio_id"
    ).fetchall()

    group_map: dict[tuple[str, str, str], str] = {}
    cat_counter: Counter[str] = Counter()
    updates: list[tuple[str, str]] = []

    for r in targets:
        aid = r["audio_id"]
        cat = r["category"]
        if cat == "radio_cue":
            pg_id = f"cue_{r['clip_name'].lower()}"
            updates.append((pg_id, aid))
            continue

        norm = normalize_phrase_text(r["en_text"] or "")
        lang = r["detected_lang"] or r["lang_hint"] or "unk"
        if len(norm.replace(" ", "")) < 2 or int(r["asr_needs_review"] or 0) == 1:
            pg_id = f"pg_raw_{aid}"
        else:
            key = (cat, lang, norm)
            if key not in group_map:
                cat_counter[cat] += 1
                group_map[key] = f"pg_{cat}_{cat_counter[cat]:04d}"
            pg_id = group_map[key]
        updates.append((pg_id, aid))

    conn.executemany("UPDATE audio_entries SET phrase_group_id=? WHERE audio_id=?", updates)

    # Also assign unique pg IDs for long_tape_baseline rows
    tapes = conn.execute("SELECT audio_id, clip_name FROM audio_entries WHERE role='long_tape_baseline'").fetchall()
    conn.executemany(
        "UPDATE audio_entries SET phrase_group_id=? WHERE audio_id=?",
        [(f"tape_{r['clip_name'].lower()}", r["audio_id"]) for r in tapes],
    )

    # Propagate to duplicate_alias
    conn.execute(
        """
        UPDATE audio_entries
        SET en_text = (SELECT c.en_text FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
            detected_lang = (SELECT c.detected_lang FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
            asr_avg_logprob = (SELECT c.asr_avg_logprob FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
            asr_needs_review = (SELECT c.asr_needs_review FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
            phrase_group_id = (SELECT c.phrase_group_id FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id)
        WHERE role = 'duplicate_alias' AND canonical_id != audio_id
        """
    )
    conn.commit()

    # Stats
    pg_rows = conn.execute(
        "SELECT phrase_group_id, category, en_text FROM audio_entries WHERE role='target'"
    ).fetchall()
    pg_counts = Counter(r["phrase_group_id"] for r in pg_rows)
    pg_sample_text = {}
    for r in pg_rows:
        pg_sample_text.setdefault(r["phrase_group_id"], (r["category"], r["en_text"]))
    top_dup = [
        {"phrase_group_id": pg, "clip_count": cnt, "category": pg_sample_text[pg][0], "text": pg_sample_text[pg][1]}
        for pg, cnt in pg_counts.most_common(20)
        if cnt > 1
    ]
    return {
        "total_target_clips": len(pg_rows),
        "distinct_phrase_groups": len(pg_counts),
        "multi_clip_groups": sum(1 for c in pg_counts.values() if c > 1),
        "top_repeated_phrases": top_dup,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--force", action="store_true", help="Re-transcribe already transcribed rows")
    args = parser.parse_args()

    t0 = time.perf_counter()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row

    if args.force:
        todo = conn.execute(
            "SELECT * FROM audio_entries WHERE role IN ('target', 'long_tape_baseline') AND lang_hint != 'cue' ORDER BY duration_sec ASC"
        ).fetchall()
    else:
        todo = conn.execute(
            "SELECT * FROM audio_entries WHERE role IN ('target', 'long_tape_baseline') AND lang_hint != 'cue' "
            "AND (en_text IS NULL OR en_text = '') AND asr_avg_logprob IS NULL ORDER BY duration_sec ASC"
        ).fetchall()

    print(f"Found {len(todo)} clip(s) to transcribe.", flush=True)
    device_desc = "skipped (all already transcribed)"

    if todo:
        model, device_desc = load_whisper_model(args.model)
        batch_updates: list[tuple[Any, ...]] = []
        errors = 0

        for idx, r in enumerate(todo, 1):
            wav_path = ROOT / r["file_path"]
            lang_arg = r["lang_hint"] if r["lang_hint"] in ("en", "ru") else None
            dur = float(r["duration_sec"])
            use_vad = dur >= 15.0

            try:
                audio_16k = load_audio_16k_mono(wav_path)
                segments, info = model.transcribe(
                    audio_16k,
                    language=lang_arg,
                    beam_size=5,
                    condition_on_previous_text=False,
                    vad_filter=use_vad,
                    no_speech_threshold=0.7,
                )
                seg_list = list(segments)
                text = " ".join(s.text.strip() for s in seg_list if s.text.strip()).strip()
                det_lang = str(info.language or lang_arg or "")
                if seg_list:
                    weights = [max(0.05, float(s.end - s.start)) for s in seg_list]
                    wsum = sum(weights)
                    avg_lp = sum(float(s.avg_logprob) * w for s, w in zip(seg_list, weights)) / wsum
                    max_nsp = max(float(s.no_speech_prob) for s in seg_list)
                else:
                    avg_lp = -5.0
                    max_nsp = 1.0
                needs_review = 1 if (not text or avg_lp < -0.75 or max_nsp > 0.7) else 0
            except Exception as exc:
                errors += 1
                print(f"  [ERR] {r['audio_id']} {r['clip_name']}: {exc}", flush=True)
                text = ""
                det_lang = lang_arg or ""
                avg_lp = -9.9
                needs_review = 1

            batch_updates.append((text, det_lang, round(avg_lp, 4), needs_review, r["audio_id"]))

            if len(batch_updates) >= 100 or idx == len(todo):
                conn.executemany(
                    "UPDATE audio_entries SET en_text=?, detected_lang=?, asr_avg_logprob=?, asr_needs_review=? WHERE audio_id=?",
                    batch_updates,
                )
                conn.commit()
                batch_updates.clear()
                print(f"  transcribed {idx}/{len(todo)} ({time.perf_counter() - t0:.1f}s, errs={errors})...", flush=True)

    pg_stats = assign_phrase_groups(conn)
    export_views(conn)

    # Gather report stats
    lang_counts = Counter(
        r["detected_lang"]
        for r in conn.execute("SELECT detected_lang FROM audio_entries WHERE role IN ('target','long_tape_baseline') AND lang_hint!='cue'")
    )
    empty_cnt = conn.execute(
        "SELECT COUNT(*) FROM audio_entries WHERE role IN ('target','long_tape_baseline') AND lang_hint!='cue' AND (en_text='' OR en_text IS NULL)"
    ).fetchone()[0]
    review_cnt = conn.execute(
        "SELECT COUNT(*) FROM audio_entries WHERE role IN ('target','long_tape_baseline') AND lang_hint!='cue' AND asr_needs_review=1"
    ).fetchone()[0]

    # Sample transcriptions across diverse sub-sources
    samples: list[dict[str, Any]] = []
    for label, where_sql, lim in [
        ("un_en", "category='un_voice' AND lang_hint='en' AND role='target'", 6),
        ("un_ru", "category='un_voice' AND lang_hint='ru' AND role='target'", 5),
        ("intercom", "sub_source='intercom' AND role='target'", 3),
        ("announcer", "sub_source='announcer' AND role='target'", 3),
        ("halloween_radio", "sub_source='halloween_radio' AND role='target'", 3),
        ("mechanik_radio", "sub_source='mechanik_radio' AND role='target'", 3),
        ("toxin_radio", "sub_source='toxin_radio' AND role='target'", 2),
    ]:
        rows = conn.execute(
            f"SELECT audio_id, clip_name, detected_lang, duration_sec, asr_avg_logprob, asr_needs_review, en_text "
            f"FROM audio_entries WHERE {where_sql} ORDER BY audio_id LIMIT {lim}"
        ).fetchall()
        for r in rows:
            samples.append({"group": label, **dict(r)})

    conn.close()

    report = {
        "model": args.model,
        "device": device_desc,
        "transcribed_this_run": len(todo),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "detected_lang_counts": dict(lang_counts),
        "empty_text_count": int(empty_cnt),
        "needs_review_count": int(review_cnt),
        "phrase_grouping": pg_stats,
        "samples": samples,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print("WHISPER REPORT SUMMARY")
    print(f"  Device: {device_desc} | Elapsed: {report['elapsed_sec']}s")
    print(f"  Detected languages: {dict(lang_counts)}")
    print(f"  Empty text: {empty_cnt} | Needs review (low conf / empty / high no_speech): {review_cnt}")
    print(
        f"  Target clips: {pg_stats['total_target_clips']} -> Distinct phrase_group_id: "
        f"{pg_stats['distinct_phrase_groups']} (multi-clip groups: {pg_stats['multi_clip_groups']})"
    )
    print(f"  Top 10 repeated phrases:")
    for item in pg_stats["top_repeated_phrases"][:10]:
        print(f"    [{item['clip_count']:>2}x] {item['category']} | {item['text']!r}")
    print(f"  Report written: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
