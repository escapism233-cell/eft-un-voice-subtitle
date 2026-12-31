from __future__ import annotations
import os

import json
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
DB_PATH = ROOT / "data" / "eft_subs.sqlite"
RECHECK_PATH = ROOT / "reports" / "whisper_recheck_pass2.json"
SHARDS_DIR = ROOT / "data" / "calib_shards"

# Default (priority, action_type) mapping by un_voice tag_banks
UN_BANK_DEFAULTS: dict[str, tuple[str, str]] = {
    # HIGH - prohibition
    "StopAiming": ("high", "prohibition"),
    "Disarm": ("high", "prohibition"),
    "NoRunning": ("high", "prohibition"),
    "CeaseFire": ("high", "prohibition"),
    "CeaseFireAll": ("high", "prohibition"),
    # HIGH - command
    "BackOff": ("high", "command"),
    "SlowDown": ("high", "command"),
    "LeaveRestrictedArea": ("high", "command"),
    "Unauthorized": ("high", "command"),
    "CheckpointApproach": ("high", "command"),
    "GoForward": ("high", "command"),
    # HIGH - warning
    "Warning": ("high", "warning"),
    "NonCompliance": ("high", "warning"),
    "SelfDefenseRejected": ("high", "warning"),
    "AccessViolation;SelfDefenseRejected": ("high", "warning"),
    "CheckpointBreach": ("high", "warning"),
    "resources": ("high", "warning"),
    # HIGH - status
    "Compliance": ("high", "status"),
    "SelfDefenseCheckStart": ("high", "status"),
    "SelfDefenseCheckAdditional": ("high", "status"),
    "SelfDefenseConfirmed": ("high", "status"),
    "SelfDefenseCleared": ("high", "status"),
    # MEDIUM
    "Fire": ("medium", "warning"),
    "OnEnemyGrenade": ("medium", "warning"),
    "OnGrenade": ("medium", "warning"),
    "UnderFire": ("medium", "warning"),
    "HVTSpotted": ("medium", "warning"),
    "LocateHostiles": ("medium", "warning"),
    "InTheFront": ("medium", "warning"),
    "OnFirstContact": ("medium", "warning"),
    "SupportAlly": ("medium", "status"),
    "RespondToGunfire": ("medium", "status"),
    "AreaSecure": ("medium", "status"),
    "Clear": ("medium", "status"),
    "Scav": ("medium", "status"),
    "ScavDown": ("medium", "status"),
    "EnemyHit": ("medium", "status"),
    "EnemyDown;OnEnemyDown": ("medium", "status"),
    "OnEnemyDown": ("medium", "status"),
    "HVTDown": ("medium", "status"),
    "LostVisual;OnLostVisual": ("medium", "status"),
    "NeedHelp": ("medium", "status"),
    "CoverMe": ("medium", "command"),
    "FightBad": ("medium", "status"),
    "Bleeding": ("medium", "status"),
    "HandBroken": ("medium", "status"),
    "LegBroken": ("medium", "status"),
    "StartHeal": ("medium", "status"),
    "OnWeaponReload": ("medium", "status"),
    "Gogogo": ("medium", "command"),
    "GetInCover": ("medium", "command"),
    # LOW
    "OnMutter": ("low", "chatter"),
    "OnFight": ("low", "chatter"),
    "PatrolMove": ("low", "status"),
    "Going": ("low", "status"),
    "OnPosition": ("low", "status"),
    "Roger": ("low", "status"),
    "Look": ("low", "status"),
    "NoisePhrase": ("low", "chatter"),
}


def default_classification(category: str, sub_source: str, tag_banks: str, clip_name: str) -> tuple[str, str]:
    cn = (clip_name or "").lower()
    if category == "un_voice":
        if tag_banks in UN_BANK_DEFAULTS:
            return UN_BANK_DEFAULTS[tag_banks]
        return ("medium", "status")
    if category == "radio_cue":
        if "siren" in cn:
            return ("medium", "warning")
        if "elevator_beep" in cn:
            return ("medium", "status")
        return ("low", "status")
    if sub_source == "intercom":
        if cn.startswith("intercom_group_") or cn.startswith("intercom_time_") or cn == "intercom_get_out_02":
            return ("high", "prohibition")
        if cn == "intercom_card_accepted_01" or cn.startswith("intercom_no_key_pass_"):
            return ("high", "command")
        if cn.startswith("intercom_get_out_") or cn.startswith("intercom_no_key_stop_"):
            return ("high", "warning")
        if cn == "intercom_card_denied_01":
            return ("high", "status")
        return ("high", "command")
    if sub_source == "announcer":
        if "lights_out" in cn:
            return ("medium", "warning")
        if "security" in cn:
            return ("medium", "warning")
        return ("medium", "status")
    if sub_source == "hideout_radiostation":
        return ("medium", "warning")
    if sub_source in {"mechanik_radio", "recorder_tape", "keeper_radio", "halloween_radio", "toxin_radio"}:
        return ("low", "chatter")
    return ("low", "chatter")


def split_even(items: list[dict[str, Any]], n_parts: int) -> list[list[dict[str, Any]]]:
    base, rem = divmod(len(items), n_parts)
    out: list[list[dict[str, Any]]] = []
    idx = 0
    for i in range(n_parts):
        sz = base + (1 if i < rem else 0)
        out.append(items[idx : idx + sz])
        idx += sz
    return out


def main() -> int:
    if not RECHECK_PATH.is_file():
        raise FileNotFoundError(f"Missing Pass-2 recheck file: {RECHECK_PATH}")

    recheck_data = json.loads(RECHECK_PATH.read_text(encoding="utf-8"))
    rc_by_aid: dict[str, dict[str, Any]] = recheck_data.get("results", {})
    rc_by_pg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for aid, rec in rc_by_aid.items():
        rc_by_pg[rec["phrase_group_id"]].append(rec)

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT audio_id, phrase_group_id, role, category, sub_source, tag_banks,
               clip_name, lang_hint, detected_lang, duration_sec, likely_radio_filtered,
               asr_avg_logprob, asr_needs_review, en_text, zh_text
        FROM audio_entries
        WHERE role IN ('target', 'long_tape_baseline')
        ORDER BY category, sub_source, tag_banks, phrase_group_id, audio_id
        """
    ).fetchall()
    conn.close()

    grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        grouped[r["phrase_group_id"]].append(r)

    high_items: list[dict[str, Any]] = []
    med_risky_items: list[dict[str, Any]] = []
    passthrough: dict[str, dict[str, Any]] = {}

    for pg_id in sorted(grouped.keys()):
        g_rows = grouped[pg_id]
        # Representative row: prefer one present in rc_by_aid with highest avg_logprob_v2, else highest v1 logprob
        rep_rc_list = rc_by_pg.get(pg_id, [])
        if rep_rc_list:
            best_rc = max(rep_rc_list, key=lambda x: float(x.get("avg_logprob_v2", -9.9)))
            rep_row = next((r for r in g_rows if r["audio_id"] == best_rc["audio_id"]), g_rows[0])
            en_v2 = best_rc.get("en_text_v2", "")
            lp_v2 = best_rc.get("avg_logprob_v2")
            nsp_v2 = best_rc.get("no_speech_prob_v2")
            all_flags = sorted({fl for rc in rep_rc_list for fl in rc.get("risk_flags", [])})
            rechecked = True
            alt_auto_text = best_rc.get("alt_auto_text", "")
        else:
            rep_row = g_rows[0]
            en_v2 = ""
            lp_v2 = None
            nsp_v2 = None
            all_flags = []
            rechecked = False
            alt_auto_text = ""

        cat = rep_row["category"]
        sub = rep_row["sub_source"]
        tags = rep_row["tag_banks"] or ""
        clip = rep_row["clip_name"] or ""
        def_prio, def_act = default_classification(cat, sub, tags, clip)
        max_rev_v1 = max(int(r["asr_needs_review"] or 0) for r in g_rows)
        any_radio = any(str(r["likely_radio_filtered"] or "").lower() == "true" for r in g_rows)
        min_dur = min(float(r["duration_sec"] or 0.0) for r in g_rows)
        zh_v1 = (rep_row["zh_text"] or "").strip()
        en_v1 = (rep_row["en_text"] or "").strip()
        lp_v1 = rep_row["asr_avg_logprob"]

        # Collect distinct v2 variants within multi-clip group if any differ materially
        v2_variants = sorted({(rc.get("en_text_v2") or "").strip() for rc in rep_rc_list if (rc.get("en_text_v2") or "").strip()})
        if en_v2.strip() in v2_variants:
            v2_variants = [v for v in v2_variants if v != en_v2.strip()]
        v2_variants = v2_variants[:2]

        item: dict[str, Any] = {
            "phrase_group_id": pg_id,
            "category": cat,
            "sub_source": sub,
            "tag_banks": tags,
            "clip_name": clip,
            "clip_count": len(g_rows),
            "duration_sec": round(min_dur, 2),
            "likely_radio_filtered": any_radio,
            "asr_needs_review_v1": max_rev_v1,
            "en_text_v1": en_v1,
            "en_text_v2": en_v2,
            "avg_logprob_v1": lp_v1,
            "avg_logprob_v2": lp_v2,
            "no_speech_prob_v2": nsp_v2,
            "auto_risk_flags": all_flags,
            "zh_text_v1": zh_v1,
            "default_priority": def_prio,
            "default_action_type": def_act,
            "rechecked": rechecked,
        }
        if v2_variants:
            item["v2_variants"] = v2_variants
        if alt_auto_text:
            item["alt_auto_text"] = alt_auto_text

        if def_prio == "high":
            high_items.append(item)
        elif cat == "radio_cue":
            passthrough[pg_id] = {
                "zh_text": zh_v1,
                "action_type": def_act,
                "priority": def_prio,
                "needs_manual_review": False,
                "manual_review_reason": "",
            }
        elif def_prio == "medium" or bool(all_flags) or max_rev_v1 == 1 or sub in {"keeper_radio", "toxin_radio", "halloween_radio"}:
            med_risky_items.append(item)
        else:
            passthrough[pg_id] = {
                "zh_text": zh_v1,
                "action_type": def_act,
                "priority": def_prio,
                "needs_manual_review": False,
                "manual_review_reason": "",
            }

    act_order = {"prohibition": 0, "command": 1, "warning": 2, "status": 3, "chatter": 4}
    high_items.sort(key=lambda x: (act_order.get(x["default_action_type"], 9), x["tag_banks"], x["phrase_group_id"]))
    med_risky_items.sort(key=lambda x: (0 if x["default_priority"] == "medium" else 1, x["sub_source"], x["tag_banks"], x["phrase_group_id"]))

    if SHARDS_DIR.exists():
        shutil.rmtree(SHARDS_DIR)
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    n_high_shards = 6
    n_med_shards = 3 if len(med_risky_items) > 450 else 2
    manifest_shards: list[dict[str, Any]] = []

    shard_idx = 1
    for part in split_even(high_items, n_high_shards):
        fname = f"calib_{shard_idx:02d}.json"
        (SHARDS_DIR / fname).write_text(json.dumps(part, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_shards.append({"shard": fname, "bucket": "high", "count": len(part), "flagged": sum(1 for x in part if x["auto_risk_flags"])})
        print(f"Wrote {fname}: {len(part)} items (high, flagged={manifest_shards[-1]['flagged']})")
        shard_idx += 1

    for part in split_even(med_risky_items, n_med_shards):
        fname = f"calib_{shard_idx:02d}.json"
        (SHARDS_DIR / fname).write_text(json.dumps(part, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_shards.append({"shard": fname, "bucket": "medium_and_risky_low", "count": len(part), "flagged": sum(1 for x in part if x["auto_risk_flags"])})
        print(f"Wrote {fname}: {len(part)} items (medium+risky_low, flagged={manifest_shards[-1]['flagged']})")
        shard_idx += 1

    (SHARDS_DIR / "calib_passthrough.json").write_text(json.dumps(passthrough, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "total_groups": len(grouped),
        "high_count": len(high_items),
        "medium_and_risky_low_count": len(med_risky_items),
        "passthrough_count": len(passthrough),
        "shards": manifest_shards,
    }
    (SHARDS_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote calib_passthrough.json: {len(passthrough)} clean low/cue items")
    print(f"TOTAL GROUPS: {len(grouped)} = high({len(high_items)}) + med/risky_low({len(med_risky_items)}) + passthrough({len(passthrough)})")
    assert len(high_items) + len(med_risky_items) + len(passthrough) == len(grouped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
