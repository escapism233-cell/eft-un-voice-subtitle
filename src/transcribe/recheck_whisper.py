from __future__ import annotations

import argparse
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
HF_CACHE = ROOT / "cache" / "hf"
OUT_PATH = ROOT / "reports" / "whisper_recheck_pass2.json"

HIGH_BANKS = {
    "StopAiming", "Disarm", "NoRunning", "CeaseFire", "CeaseFireAll",
    "BackOff", "SlowDown", "LeaveRestrictedArea", "Unauthorized", "CheckpointApproach", "GoForward",
    "Warning", "NonCompliance", "SelfDefenseRejected", "AccessViolation;SelfDefenseRejected", "CheckpointBreach",
    "Compliance", "SelfDefenseCheckStart", "SelfDefenseCheckAdditional", "SelfDefenseConfirmed", "SelfDefenseCleared",
    "resources",
}

PROHIBITION_BANKS = {"StopAiming", "Disarm", "NoRunning", "CeaseFire", "CeaseFireAll"}

PROMPT_EN = (
    "UNTAR checkpoint, restricted area, cease fire, hold your fire, unload your weapon, "
    "holster, sling, drop your weapon, lower your weapon, stop aiming, no running, walk, "
    "slow down, freeze, halt, step back, stay back, stand down, prone, kneel, hands visible, "
    "bolt open, self-defense confirmed, hostile status active, PMC, Scav, Tarkov."
)
PROMPT_RU = (
    "UNTAR checkpoint, cease fire, stop aiming, unload weapon, no running, slow down, "
    "step back, hands visible, self-defense. ООН, прекратите огонь, не стрелять, не целься, "
    "разряди оружие, затвор открыт, не беги, шагом, медленнее, отойди, стой, руки на виду, "
    "запретная зона, враждебный, дикий."
)

HALLUCINATION_RES = [
    re.compile(r"а\.\s*семкин", re.I),
    re.compile(r"dimatorzok", re.I),
    re.compile(r"субтитры\s+(создавал|сделал|редактор)", re.I),
    re.compile(r"редактор\s+субтитров", re.I),
    re.compile(r"продолжение\s+следует", re.I),
    re.compile(r"we'?ll be right back", re.I),
    re.compile(r"i'?ll see you next time", re.I),
    re.compile(r"birds\s+chirp", re.I),
    re.compile(r"^\s*(thank you\.?|you\.?|oh\.?|bye\.?|конец\.?|субтитры\.?)\s*$", re.I),
]

NEG_RE = re.compile(
    r"\b(no|not|don't|dont|do not|never|can't|cant|won't|wont|stop|cease|unload|disarm|не|ни|без|стоп|прекрат|хватит)\w*\b",
    re.I,
)
PROHIB_CUE_RE = re.compile(
    r"\b(no|not|don't|dont|do not|never|stop|cease|hold|quit|unload|disarm|clear|open|drop|lower|down|put|holster|sling|walk|slow|stand|back|не|ни|стоп|прекрат|разряд|опуст|убер|брось|хватит|шагом|медлен|держи|остав)\w*\b",
    re.I,
)
TRANSLIT_EN_HINT_RE = re.compile(
    r"(унтер|унта|сисфайр|вейпон|вэпон|муззл|вакон|ворнинг|варниг|стоп\s*шут|оллрайт|редюс|турнер|стиль\s*реф|ордер\s*игн|ласт\s*вар|но\s*ран|сесть\s*файр)",
    re.I,
)
PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)
SPACE_RE = re.compile(r"\s+")


def is_hallucination(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    return any(p.search(t) for p in HALLUCINATION_RES)


def norm_words(text: str) -> set[str]:
    s = unicodedata.normalize("NFKC", text or "").lower().strip()
    s = s.replace("’", "'").replace("`", "'")
    s = PUNCT_RE.sub(" ", s)
    s = re.sub(r"(?<!\w)'|'(?!\w)", " ", s)
    s = SPACE_RE.sub(" ", s).strip()
    return set(s.split()) if s else set()


def jaccard(a: str, b: str) -> float:
    sa, sb = norm_words(a), norm_words(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def is_high_clip(row: sqlite3.Row) -> bool:
    return (row["category"] == "un_voice" and row["tag_banks"] in HIGH_BANKS) or row["sub_source"] == "intercom"


def select_candidates(conn: sqlite3.Connection) -> tuple[list[sqlite3.Row], dict[str, int]]:
    rows = conn.execute(
        """
        SELECT audio_id, phrase_group_id, role, category, sub_source, tag_banks,
               clip_name, lang_hint, detected_lang, duration_sec, likely_radio_filtered,
               asr_avg_logprob, asr_needs_review, en_text, zh_text, file_path
        FROM audio_entries
        WHERE role IN ('target', 'long_tape_baseline') AND category != 'radio_cue'
        ORDER BY duration_sec ASC, audio_id ASC
        """
    ).fetchall()

    selected: list[sqlite3.Row] = []
    reasons_count: Counter[str] = Counter()
    for r in rows:
        dur = float(r["duration_sec"] or 0.0)
        lp = float(r["asr_avg_logprob"] if r["asr_avg_logprob"] is not None else -9.9)
        rev = int(r["asr_needs_review"] or 0)
        rad = str(r["likely_radio_filtered"] or "").lower() == "true"
        en_t = r["en_text"] or ""

        if is_high_clip(r):
            selected.append(r)
            reasons_count["high_priority"] += 1
        elif rev == 1:
            selected.append(r)
            reasons_count["asr_needs_review"] += 1
        elif is_hallucination(en_t):
            selected.append(r)
            reasons_count["hallucination_v1"] += 1
        elif rad:
            selected.append(r)
            reasons_count["radio_filtered"] += 1
        elif lp < -0.45:
            selected.append(r)
            reasons_count["low_logprob_v1"] += 1
        elif dur < 3.0 and lp < -0.35:
            selected.append(r)
            reasons_count["short_borderline"] += 1
    return selected, dict(reasons_count)


def load_best_model(preferred: str, fallback: str) -> tuple[WhisperModel, str, str]:
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    candidates = [preferred] if preferred == fallback else [preferred, fallback]
    for model_name in candidates:
        if torch.cuda.is_available():
            for ctype in ("float16", "int8_float16"):
                try:
                    print(f"Loading Whisper '{model_name}' on CUDA ({ctype}) [cache={HF_CACHE}]...", flush=True)
                    m = WhisperModel(
                        model_name,
                        device="cuda",
                        compute_type=ctype,
                        download_root=str(HF_CACHE),
                    )
                    return m, model_name, f"cuda:{ctype} ({torch.cuda.get_device_name(0)})"
                except Exception as exc:
                    print(f"[WARN] Failed '{model_name}' on CUDA ({ctype}): {exc}", flush=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        try:
            print(f"Loading Whisper '{model_name}' on CPU (int8, 12 threads)...", flush=True)
            m = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=12,
                download_root=str(HF_CACHE),
            )
            return m, model_name, "cpu:int8"
        except Exception as exc:
            print(f"[WARN] Failed '{model_name}' on CPU: {exc}", flush=True)
    raise RuntimeError("Could not load any Whisper model (preferred or fallback).")


def transcribe_once(model: WhisperModel, audio_16k: Any, lang: str | None, prompt: str) -> dict[str, Any]:
    segments, info = model.transcribe(
        audio_16k,
        language=lang,
        initial_prompt=prompt,
        beam_size=10,
        best_of=5,
        patience=2.0,
        temperature=(0.0, 0.2, 0.4),
        condition_on_previous_text=False,
        vad_filter=False,
        no_speech_threshold=0.95,
        compression_ratio_threshold=2.8,
    )
    seg_list = list(segments)
    text = " ".join(s.text.strip() for s in seg_list if s.text.strip()).strip()
    if seg_list:
        weights = [max(0.05, float(s.end - s.start)) for s in seg_list]
        wsum = sum(weights)
        avg_lp = sum(float(s.avg_logprob) * w for s, w in zip(seg_list, weights)) / wsum
        max_nsp = max(float(s.no_speech_prob) for s in seg_list)
    else:
        avg_lp = -5.0
        max_nsp = 1.0
    return {
        "text": text,
        "lang": str(info.language or lang or ""),
        "avg_logprob": round(avg_lp, 4),
        "max_no_speech_prob": round(max_nsp, 4),
    }


def score_candidate(res: dict[str, Any], prefer_non_halluc: bool = True) -> tuple[int, int, float]:
    h = 0 if is_hallucination(res["text"]) else 1
    non_tr = 0 if TRANSLIT_EN_HINT_RE.search(res["text"]) else 1
    return (h if prefer_non_halluc else 1, non_tr, float(res["avg_logprob"]))


def compute_risk_flags(row: sqlite3.Row, text_v2: str, lp_v2: float, nsp_v2: float) -> list[str]:
    flags: list[str] = []
    high = is_high_clip(row)
    en_v1 = row["en_text"] or ""

    if is_hallucination(text_v2):
        flags.append("hallucination_v2")
    if (high and lp_v2 < -0.65) or ((not high) and lp_v2 < -0.80) or nsp_v2 > 0.70:
        flags.append("low_conf_v2")
    if bool(NEG_RE.search(en_v1)) != bool(NEG_RE.search(text_v2)):
        flags.append("negation_conflict")
    if row["category"] == "un_voice" and row["tag_banks"] in PROHIBITION_BANKS:
        if not PROHIB_CUE_RE.search(text_v2):
            flags.append("missing_prohibition_cue")
    if high and jaccard(en_v1, text_v2) < 0.35:
        flags.append("large_text_diff")
    return flags


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--fallback-model", default="large-v3-turbo")
    parser.add_argument("--limit", type=int, default=0, help="Debug limit (0 = all candidates)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    candidates, sel_reasons = select_candidates(conn)
    conn.close()

    if args.limit > 0:
        candidates = candidates[: args.limit]
    print(f"Selected {len(candidates)} candidate clips for Whisper Pass-2 recheck: {sel_reasons}", flush=True)

    model, used_model, device_desc = load_best_model(args.model, args.fallback_model)
    print(f"Using model='{used_model}' on {device_desc}", flush=True)

    results: dict[str, dict[str, Any]] = {}
    flag_counts: Counter[str] = Counter()
    dual_pass_count = 0
    errors = 0
    improved_lp = 0

    for idx, r in enumerate(candidates, 1):
        aid = r["audio_id"]
        wav_path = ROOT / r["file_path"]
        clip_name = r["clip_name"] or ""
        lang_hint = (r["lang_hint"] or "").lower()
        is_ru_bilingual = (r["category"] == "un_voice" and ("_ru_" in clip_name.lower() or lang_hint == "ru"))
        is_ru_pure = (lang_hint == "ru" and r["category"] != "un_voice")
        prompt = PROMPT_RU if (is_ru_bilingual or is_ru_pure) else PROMPT_EN

        try:
            audio_16k = load_audio_16k_mono(wav_path)
            if is_ru_bilingual:
                res_ru = transcribe_once(model, audio_16k, "ru", PROMPT_RU)
                chosen = res_ru
                alt_auto = None
                if (
                    res_ru["avg_logprob"] < -0.45
                    or len(res_ru["text"].strip()) < 8
                    or is_hallucination(res_ru["text"])
                    or TRANSLIT_EN_HINT_RE.search(res_ru["text"])
                ):
                    dual_pass_count += 1
                    alt_auto = transcribe_once(model, audio_16k, None, PROMPT_RU)
                    if score_candidate(alt_auto) > score_candidate(res_ru):
                        chosen = alt_auto
            elif is_ru_pure:
                chosen = transcribe_once(model, audio_16k, "ru", PROMPT_RU)
                alt_auto = None
            elif lang_hint == "en":
                chosen = transcribe_once(model, audio_16k, "en", PROMPT_EN)
                alt_auto = None
            else:
                chosen = transcribe_once(model, audio_16k, None, PROMPT_RU)
                alt_auto = None

            flags = compute_risk_flags(r, chosen["text"], chosen["avg_logprob"], chosen["max_no_speech_prob"])
            lp_v1 = float(r["asr_avg_logprob"] if r["asr_avg_logprob"] is not None else -9.9)
            if chosen["avg_logprob"] > lp_v1 + 0.05:
                improved_lp += 1

            for fl in flags:
                flag_counts[fl] += 1

            entry: dict[str, Any] = {
                "audio_id": aid,
                "phrase_group_id": r["phrase_group_id"],
                "clip_name": clip_name,
                "sub_source": r["sub_source"],
                "tag_banks": r["tag_banks"],
                "is_high": is_high_clip(r),
                "duration_sec": float(r["duration_sec"] or 0.0),
                "en_text_v1": r["en_text"] or "",
                "en_text_v2": chosen["text"],
                "detected_lang_v2": chosen["lang"],
                "avg_logprob_v1": round(lp_v1, 4),
                "avg_logprob_v2": chosen["avg_logprob"],
                "no_speech_prob_v2": chosen["max_no_speech_prob"],
                "risk_flags": flags,
            }
            if alt_auto is not None:
                entry["alt_auto_text"] = alt_auto["text"]
                entry["alt_auto_logprob"] = alt_auto["avg_logprob"]
            results[aid] = entry

        except Exception as exc:
            errors += 1
            print(f"  [ERR] {aid} {clip_name}: {exc}", flush=True)
            results[aid] = {
                "audio_id": aid,
                "phrase_group_id": r["phrase_group_id"],
                "clip_name": clip_name,
                "sub_source": r["sub_source"],
                "tag_banks": r["tag_banks"],
                "is_high": is_high_clip(r),
                "duration_sec": float(r["duration_sec"] or 0.0),
                "en_text_v1": r["en_text"] or "",
                "en_text_v2": "",
                "detected_lang_v2": "",
                "avg_logprob_v1": float(r["asr_avg_logprob"] or -9.9),
                "avg_logprob_v2": -9.9,
                "no_speech_prob_v2": 1.0,
                "risk_flags": ["transcribe_error"],
                "error": str(exc),
            }
            flag_counts["transcribe_error"] += 1

        if idx % 100 == 0 or idx == len(candidates):
            elapsed = time.perf_counter() - t0
            print(
                f"  rechecked {idx}/{len(candidates)} ({elapsed:.1f}s, dual_pass={dual_pass_count}, "
                f"errs={errors}, flagged={sum(1 for v in results.values() if v['risk_flags'])})",
                flush=True,
            )

    # Aggregate summary by phrase_group_id
    group_flagged = len({v["phrase_group_id"] for v in results.values() if v["risk_flags"]})
    high_flagged_groups = len({v["phrase_group_id"] for v in results.values() if v["is_high"] and v["risk_flags"]})

    payload = {
        "model_used": used_model,
        "device": device_desc,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_candidates": len(candidates),
        "selection_reasons": sel_reasons,
        "dual_pass_bilingual_count": dual_pass_count,
        "improved_logprob_count": improved_lp,
        "errors": errors,
        "flag_counts_clips": dict(flag_counts),
        "flagged_clips": sum(1 for v in results.values() if v["risk_flags"]),
        "flagged_groups": group_flagged,
        "high_flagged_groups": high_flagged_groups,
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 80)
    print("WHISPER PASS-2 RECHECK SUMMARY")
    print(f"  Model: {used_model} ({device_desc}) | Elapsed: {payload['elapsed_sec']}s")
    print(f"  Rechecked: {len(candidates)} clips | Dual-pass bilingual: {dual_pass_count} | Improved logprob (>+0.05): {improved_lp} | Errors: {errors}")
    print(f"  Risk flags (clips): {dict(flag_counts)}")
    print(f"  Flagged clips: {payload['flagged_clips']} | Flagged groups: {group_flagged} (high-priority flagged groups: {high_flagged_groups})")
    print(f"  Output: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
