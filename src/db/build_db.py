from __future__ import annotations
import os

import csv
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
MANIFEST_PATH = ROOT / "manifest.csv"
DB_PATH = ROOT / "data" / "eft_subs.sqlite"
JSON_PATH = ROOT / "data" / "eft_subs.json"
EDIT_CSV_PATH = ROOT / "data" / "translations_edit.csv"

NON_SPEECH_TAGS = {
    "OnBreath",
    "OnAgony",
    "OnDeath",
    "OnBeingHurt",
    "OnBeingHurtDissapoinment",
    "HurtLight",
    "HurtMedium",
    "HurtHeavy",
    "HurtNearDeath",
}
NON_SPEECH_KEYWORDS = ("breath", "agony", "death", "hurt")

NOISE_AUG_CUES = {
    "amb_intercom_static_noise_loop",
    "icenter_level2_radio_working",
}

PRESET_CUES: dict[str, tuple[str, str]] = {
    "radio_click_start": ("[Radio Click On]", "[对讲机开启提示音]"),
    "radio_click_end": ("[Radio Click Off]", "[对讲机关闭提示音]"),
    "item_baofeng": ("[Walkie-Talkie Beep]", "[宝峰对讲机提示音]"),
    "baofeng_button_click_01": ("[Walkie-Talkie Button]", "[对讲机按键音]"),
    "keeper_transmit_radio": ("[Radio Transmit Beep]", "[无线电发射提示音]"),
    "entity_elevator_beep": ("[Elevator Beep]", "[电梯提示音]"),
    "amb_terminal_siren": ("[Terminal Siren]", "[终端警报声]"),
    "passcode_correct": ("[Passcode Accepted]", "[密码正确提示音]"),
    "passcode_incorrect": ("[Passcode Denied]", "[密码错误提示音]"),
    "passcode_enter": ("[Passcode Keypress]", "[密码输入按键音]"),
    "passcode_delete": ("[Passcode Delete]", "[密码删除按键音]"),
    "item_mobile_phone_vibration_oneshot": ("[Phone Vibration]", "[手机震动声]"),
    "schizophrenia_phone_call": ("[Phone Ringing]", "[电话铃声]"),
    "recorder_button_off_with_cloth": ("[Recorder Stop Click]", "[录音机关闭按键音]"),
    "item_jammer_switch": ("[Jammer Switch]", "[干扰器开关声]"),
    "item_beacon_switch": ("[Beacon Switch]", "[信标开关声]"),
}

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


def detect_sub_source(bundle_name: str, clip_name: str) -> str:
    bn = bundle_name.lower()
    nl = clip_name.lower()
    if bn.startswith("phrases/untar_1"):
        return "untar_1"
    if bn.startswith("phrases/untar_2"):
        return "untar_2"
    if bn.startswith("phrases/untar_3"):
        return "untar_3"
    if nl.startswith("untar_1_"):
        return "untar_resources"
    if nl.startswith("btr_"):
        return "btr_voice"
    if nl.startswith("real btr signal"):
        return "btr_signal"
    if "recorder_tape" in nl:
        return "recorder_tape"
    if nl.startswith("intercom_"):
        return "intercom"
    if nl.startswith("event_halloween_radio_"):
        return "halloween_radio"
    if nl.startswith("mechanik_"):
        return "mechanik_radio"
    if nl.startswith("announcer_"):
        return "announcer"
    if nl.startswith("toxin_hallucination_radio_"):
        return "toxin_radio"
    if nl.startswith("radiostation_hideout_npc_radio_"):
        return "hideout_radiostation"
    if nl.startswith("radiostation_hideout_default_"):
        return "hideout_radio_static"
    if nl == "keeper_tangenta_speech":
        return "keeper_radio"
    if nl.startswith(("radio_click_", "radio_noise_", "radio_heavy_noise_")):
        return "radio_fx"
    if nl.startswith("amb_menu_untar_"):
        return "menu_ambience"
    if nl.startswith(("vsrf_door_open_voice_", "after_1.2_", "pre_1.2_")):
        return "terminal_other"
    if nl in {"keeper_take_radio", "keeper_put_radio"}:
        return "item_handling"
    return Path(bundle_name).stem


def classify_row(row: dict[str, str]) -> dict[str, Any]:
    raw_cat = row["category"]
    cname = row["clip_name"]
    nl = cname.lower()
    bname = row["bundle_name"]
    tb_set = {t.strip() for t in (row.get("tag_banks") or "").split(";") if t.strip()}
    sub_source = detect_sub_source(bname, cname)

    en_text = ""
    zh_text = ""
    phrase_group_id = ""
    verified = 0

    # BTR excluded per user request
    if nl.startswith("btr_"):
        return {
            "category": "btr_ignore",
            "sub_source": "btr_voice",
            "lang_hint": "ru",
            "role": "hard_negative",
            "enabled_for_train": 0,
            "en_text": en_text,
            "zh_text": zh_text,
            "phrase_group_id": phrase_group_id,
            "verified": verified,
        }
    if nl.startswith("real btr signal"):
        return {
            "category": "btr_ignore",
            "sub_source": "btr_signal",
            "lang_hint": "none",
            "role": "noise_aug",
            "enabled_for_train": 0,
            "en_text": en_text,
            "zh_text": zh_text,
            "phrase_group_id": phrase_group_id,
            "verified": verified,
        }

    if raw_cat == "un_voice":
        is_non_speech = bool(tb_set & NON_SPEECH_TAGS) or any(kw in nl for kw in NON_SPEECH_KEYWORDS)
        if is_non_speech:
            return {
                "category": "non_speech",
                "sub_source": sub_source,
                "lang_hint": "none",
                "role": "hard_negative",
                "enabled_for_train": 0,
                "en_text": en_text,
                "zh_text": zh_text,
                "phrase_group_id": phrase_group_id,
                "verified": verified,
            }
        lang = "ru" if ("_ru_" in nl or nl.endswith("_ru")) else "en"
        return {
            "category": "un_voice",
            "sub_source": sub_source,
            "lang_hint": lang,
            "role": "target",
            "enabled_for_train": 1,
            "en_text": en_text,
            "zh_text": zh_text,
            "phrase_group_id": phrase_group_id,
            "verified": verified,
        }

    if raw_cat == "radio_dialogue":
        if "recorder_tape" in nl:
            return {
                "category": "radio_dialogue",
                "sub_source": "recorder_tape",
                "lang_hint": "auto",
                "role": "long_tape_baseline",
                "enabled_for_train": 0,
                "en_text": en_text,
                "zh_text": zh_text,
                "phrase_group_id": phrase_group_id,
                "verified": verified,
            }
        lang = "ru" if nl.startswith("mechanik_") else "auto"
        return {
            "category": "radio_dialogue",
            "sub_source": sub_source,
            "lang_hint": lang,
            "role": "target",
            "enabled_for_train": 1,
            "en_text": en_text,
            "zh_text": zh_text,
            "phrase_group_id": phrase_group_id,
            "verified": verified,
        }

    if raw_cat == "radio_cue_or_beep":
        is_static = (
            nl.startswith(("radio_noise_", "radio_heavy_noise_", "radiostation_hideout_default_"))
            or nl in NOISE_AUG_CUES
        )
        if is_static:
            return {
                "category": "radio_cue",
                "sub_source": sub_source,
                "lang_hint": "none",
                "role": "noise_aug",
                "enabled_for_train": 0,
                "en_text": "",
                "zh_text": "",
                "phrase_group_id": "",
                "verified": 0,
            }
        if nl in PRESET_CUES:
            en_text, zh_text = PRESET_CUES[nl]
            phrase_group_id = f"cue_{nl}"
            verified = 1
        else:
            en_text = f"[{cname}]"
            zh_text = f"[提示音: {cname}]"
            phrase_group_id = f"cue_{nl}"
        return {
            "category": "radio_cue",
            "sub_source": sub_source,
            "lang_hint": "cue",
            "role": "target",
            "enabled_for_train": 1,
            "en_text": en_text,
            "zh_text": zh_text,
            "phrase_group_id": phrase_group_id,
            "verified": verified,
        }

    # other
    if nl.startswith(("amb_menu_untar_",)) or nl in {"keeper_take_radio", "keeper_put_radio"}:
        role = "noise_aug"
    elif nl.startswith(("vsrf_door_open_voice_", "after_1.2_", "pre_1.2_")):
        role = "hard_negative"
    else:
        role = "ignore"
    return {
        "category": "other_ignore",
        "sub_source": sub_source,
        "lang_hint": "none",
        "role": role,
        "enabled_for_train": 0,
        "en_text": "",
        "zh_text": "",
        "phrase_group_id": "",
        "verified": 0,
    }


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


def main() -> int:
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        raw_rows = list(csv.DictReader(f))

    # Deterministic ordering so canonical sha256 choice matches prior manifest
    raw_rows.sort(key=lambda r: (r["category"] != "un_voice", r["bundle_name"], r["file_path"]))

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        """
        CREATE TABLE audio_entries (
            audio_id TEXT PRIMARY KEY,
            canonical_id TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            file_path TEXT NOT NULL,
            bundle_name TEXT NOT NULL,
            clip_name TEXT NOT NULL,
            category TEXT NOT NULL,
            sub_source TEXT NOT NULL,
            tag_banks TEXT,
            lang_hint TEXT NOT NULL,
            duration_sec REAL NOT NULL,
            sample_rate INTEGER NOT NULL,
            channels INTEGER NOT NULL,
            likely_radio_filtered TEXT,
            en_text TEXT DEFAULT '',
            detected_lang TEXT DEFAULT '',
            asr_avg_logprob REAL,
            asr_needs_review INTEGER DEFAULT 0,
            zh_text TEXT DEFAULT '',
            phrase_group_id TEXT DEFAULT '',
            role TEXT NOT NULL,
            enabled_for_train INTEGER NOT NULL DEFAULT 0,
            verified INTEGER NOT NULL DEFAULT 0
        )
        """
    )

    seen_sha: dict[str, tuple[str, dict[str, Any]]] = {}
    records: list[tuple[Any, ...]] = []
    counts = Counter()

    for idx, row in enumerate(raw_rows, 1):
        audio_id = f"aud_{idx:04d}"
        sha = row["sha256"]
        info = classify_row(row)
        if sha in seen_sha:
            canon_id, canon_info = seen_sha[sha]
            info = dict(canon_info)
            info["role"] = "duplicate_alias"
            info["enabled_for_train"] = 0
        else:
            canon_id = audio_id
            seen_sha[sha] = (audio_id, info)

        counts[(info["category"], info["role"], info["enabled_for_train"])] += 1
        records.append(
            (
                audio_id,
                canon_id,
                sha,
                row["file_path"],
                row["bundle_name"],
                row["clip_name"],
                info["category"],
                info["sub_source"],
                row.get("tag_banks", ""),
                info["lang_hint"],
                float(row["duration_sec"]),
                int(row["sample_rate"]),
                int(row["channels"]),
                row.get("likely_radio_filtered", ""),
                info["en_text"],
                "",
                None,
                0,
                info["zh_text"],
                info["phrase_group_id"],
                info["role"],
                int(info["enabled_for_train"]),
                int(info["verified"]),
            )
        )

    conn.executemany(
        """
        INSERT INTO audio_entries (
            audio_id, canonical_id, sha256, file_path, bundle_name, clip_name,
            category, sub_source, tag_banks, lang_hint, duration_sec, sample_rate,
            channels, likely_radio_filtered, en_text, detected_lang, asr_avg_logprob,
            asr_needs_review, zh_text, phrase_group_id, role, enabled_for_train, verified
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        records,
    )
    conn.execute("CREATE INDEX idx_role ON audio_entries(role)")
    conn.execute("CREATE INDEX idx_sha ON audio_entries(sha256)")
    conn.execute("CREATE INDEX idx_pg ON audio_entries(phrase_group_id)")
    conn.commit()
    export_views(conn)
    conn.close()

    print(f"DB created: {DB_PATH} ({len(records)} rows)")
    print("Breakdown (category, role, enabled_for_train):")
    for (cat, role, en), cnt in sorted(counts.items()):
        print(f"  {cat:<16} | {role:<20} | train={en} | count={cnt:>4}")
    total_train = sum(v for (_, _, en), v in counts.items() if en == 1)
    print(f"Total enabled_for_train (target unique clips): {total_train}")
    print(f"JSON exported: {JSON_PATH}")
    print(f"Editable CSV exported: {EDIT_CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
