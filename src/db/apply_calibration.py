from __future__ import annotations
import os

import csv
import json
import re
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
DB_PATH = ROOT / "data" / "eft_subs.sqlite"
JSON_PATH = ROOT / "data" / "eft_subs.json"
EDIT_CSV_PATH = ROOT / "data" / "translations_edit.csv"
LABELS_PATH = ROOT / "models" / "labels.json"
RECHECK_PATH = ROOT / "reports" / "whisper_recheck_pass2.json"
SHARDS_DIR = ROOT / "data" / "calib_shards"
CAL_MAP_PATH = ROOT / "data" / "zh_translations_calibrated_map.json"
BACKUP_DIR = ROOT / "data" / "backup_v1_pre_calibration"

HIGH_CSV_PATH = ROOT / "reports" / "high_priority_extraction_commands.csv"
HIGH_MD_PATH = ROOT / "reports" / "high_priority_extraction_commands.md"
REV_CSV_PATH = ROOT / "reports" / "manual_review_queue.csv"
REV_MD_PATH = ROOT / "reports" / "manual_review_queue.md"

VALID_ACTIONS = {"prohibition", "command", "warning", "status", "chatter"}
VALID_PRIORITIES = {"high", "medium", "low"}
REQ_FIELDS = {"zh_text", "action_type", "priority", "needs_manual_review", "manual_review_reason"}
FORBIDDEN_TERMS = ["泰拉组", "清道夫", "机械师", "灯光守护者", "灯塔守护者"]
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

NEW_COLS = [
    ("en_text_recheck", "TEXT DEFAULT ''"),
    ("action_type", "TEXT DEFAULT ''"),
    ("priority", "TEXT DEFAULT ''"),
    ("needs_manual_review", "INTEGER DEFAULT 0"),
    ("manual_review_reason", "TEXT DEFAULT ''"),
]

EDIT_COLUMNS = [
    "audio_id", "category", "sub_source", "clip_name", "tag_banks",
    "lang_hint", "duration_sec", "phrase_group_id", "en_text", "en_text_recheck",
    "zh_text", "action_type", "priority", "needs_manual_review",
    "manual_review_reason", "asr_needs_review", "verified", "file_path",
]

ACTION_ORDER = {"prohibition": 0, "command": 1, "warning": 2, "status": 3, "chatter": 4}
PRIO_ORDER = {"high": 0, "medium": 1, "low": 2}


def md_escape(val: Any) -> str:
    s = str(val if val is not None else "").replace("\r", " ").replace("\n", " ").strip()
    return s.replace("|", "\\|")


def load_merged_calibration() -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}
    files = sorted(SHARDS_DIR.glob("calib_*_out.json"))
    if len(files) != 9:
        raise AssertionError(f"Expected 9 calib_*_out.json files, found {len(files)}: {[f.name for f in files]}")
    passthrough_path = SHARDS_DIR / "calib_passthrough.json"
    if not passthrough_path.is_file():
        raise FileNotFoundError(f"Missing {passthrough_path}")

    for f in [*files, passthrough_path]:
        data = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise AssertionError(f"{f.name} is not a JSON object")
        for pg_id, obj in data.items():
            if pg_id in merged:
                raise AssertionError(f"Duplicate phrase_group_id {pg_id} in {f.name} and {sources[pg_id]}")
            merged[pg_id] = obj
            sources[pg_id] = f.name
        print(f"Loaded {f.name}: {len(data)} entries")
    print(f"Merged calibration total: {len(merged)} groups")
    return merged


def run_qa(conn: sqlite3.Connection, cal_map: dict[str, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    expected = {
        r[0]
        for r in conn.execute("SELECT DISTINCT phrase_group_id FROM audio_entries WHERE role IN ('target','long_tape_baseline')")
    }
    got = set(cal_map.keys())
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    if missing:
        errors.append(f"Missing {len(missing)} phrase_group_id(s): {missing[:10]}")
    if extra:
        errors.append(f"Extra {len(extra)} phrase_group_id(s): {extra[:10]}")

    high_total_lens: list[int] = []
    high_body_lens: list[int] = []
    long_high: list[tuple[str, int, str]] = []

    for pg_id in sorted(expected & got):
        obj = cal_map[pg_id]
        if not isinstance(obj, dict) or set(obj.keys()) != REQ_FIELDS:
            errors.append(f"Bad schema for {pg_id}: {list(obj.keys()) if isinstance(obj, dict) else type(obj)}")
            continue
        zh = str(obj["zh_text"]).strip()
        act = obj["action_type"]
        prio = obj["priority"]
        nmr = obj["needs_manual_review"]
        reason = str(obj["manual_review_reason"]).strip()

        if not zh:
            errors.append(f"Empty zh_text for {pg_id}")
        if CYRILLIC_RE.search(zh):
            errors.append(f"Cyrillic residue in zh_text for {pg_id}: {zh}")
        if not CJK_RE.search(zh):
            errors.append(f"No CJK in zh_text for {pg_id}: {zh}")
        for term in FORBIDDEN_TERMS:
            if term in zh:
                errors.append(f"Forbidden term '{term}' in {pg_id}: {zh}")
        if act not in VALID_ACTIONS:
            errors.append(f"Invalid action_type '{act}' for {pg_id}")
        if prio not in VALID_PRIORITIES:
            errors.append(f"Invalid priority '{prio}' for {pg_id}")
        if not isinstance(nmr, bool):
            errors.append(f"needs_manual_review not bool for {pg_id}: {type(nmr)}")
        if nmr and not reason:
            errors.append(f"Missing manual_review_reason for {pg_id}")
        if (not nmr) and reason:
            errors.append(f"Non-empty manual_review_reason while false for {pg_id}: {reason}")
        if prio == "high":
            high_total_lens.append(len(zh))
            body = zh.split("】", 1)[1] if "】" in zh else zh
            high_body_lens.append(len(body))
            if len(zh) > 22:
                long_high.append((pg_id, len(zh), zh))

    if high_total_lens:
        print(
            f"HIGH zh_text lengths: count={len(high_total_lens)} | "
            f"total min={min(high_total_lens)}, median={statistics.median(high_total_lens):.1f}, "
            f"mean={statistics.mean(high_total_lens):.2f}, max={max(high_total_lens)} | "
            f"body min={min(high_body_lens)}, mean={statistics.mean(high_body_lens):.2f}, max={max(high_body_lens)}"
        )
    if long_high:
        print(f"WARNING: {len(long_high)} HIGH entries > 22 chars: {long_high[:10]}")
    return errors


def ensure_columns(conn: sqlite3.Connection) -> None:
    existing = {r[1] for r in conn.execute("PRAGMA table_info(audio_entries)")}
    for col, spec in NEW_COLS:
        if col not in existing:
            conn.execute(f"ALTER TABLE audio_entries ADD COLUMN {col} {spec}")
            print(f"Added column: {col} ({spec})")


def refresh_labels_json(conn: sqlite3.Connection) -> int:
    if not LABELS_PATH.is_file():
        return 0
    meta = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    pg_lookup: dict[str, dict[str, Any]] = {}
    for r in conn.execute(
        """
        SELECT phrase_group_id, COALESCE(en_text,'') AS en_text, COALESCE(en_text_recheck,'') AS en_text_recheck,
               COALESCE(zh_text,'') AS zh_text, COALESCE(action_type,'') AS action_type,
               COALESCE(priority,'') AS priority, COALESCE(needs_manual_review,0) AS needs_manual_review
        FROM audio_entries
        WHERE role IN ('target', 'long_tape_baseline') AND phrase_group_id != ''
        """
    ):
        pg = r["phrase_group_id"]
        cur = pg_lookup.get(pg)
        if cur is None or (not cur["en_text_recheck"] and r["en_text_recheck"]):
            pg_lookup[pg] = {
                "en_text": r["en_text"] or (cur["en_text"] if cur else ""),
                "en_text_recheck": r["en_text_recheck"] or (cur["en_text_recheck"] if cur else ""),
                "zh_text": r["zh_text"] or (cur["zh_text"] if cur else ""),
                "action_type": r["action_type"] or (cur["action_type"] if cur else "chatter"),
                "priority": r["priority"] or (cur["priority"] if cur else "low"),
                "needs_manual_review": bool(r["needs_manual_review"]) or (cur["needs_manual_review"] if cur else False),
            }
        else:
            cur["needs_manual_review"] = cur["needs_manual_review"] or bool(r["needs_manual_review"])

    updated = 0
    for item in meta.get("labels", []):
        key = item.get("label_key", "")
        if key in pg_lookup:
            info = pg_lookup[key]
            if info["en_text"]:
                item["en_text"] = info["en_text"]
            if info["zh_text"]:
                item["zh_text"] = info["zh_text"]
            item["action_type"] = info["action_type"]
            item["priority"] = info["priority"]
            item["needs_manual_review"] = bool(info["needs_manual_review"])
            updated += 1
    LABELS_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return updated


def write_reports(conn: sqlite3.Connection, recheck_meta: dict[str, Any]) -> tuple[int, int]:
    rows = conn.execute(
        """
        SELECT audio_id, phrase_group_id, category, sub_source, tag_banks, clip_name,
               duration_sec, likely_radio_filtered, en_text, en_text_recheck, zh_text,
               action_type, priority, needs_manual_review, manual_review_reason, file_path
        FROM audio_entries
        WHERE role IN ('target', 'long_tape_baseline')
        ORDER BY phrase_group_id, audio_id
        """
    ).fetchall()

    grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        grouped[r["phrase_group_id"]].append(r)

    rep_groups: list[dict[str, Any]] = []
    for pg_id, g_rows in grouped.items():
        # Prefer row with en_text_recheck populated
        rep = next((r for r in g_rows if (r["en_text_recheck"] or "").strip()), g_rows[0])
        any_radio = any(str(r["likely_radio_filtered"] or "").lower() == "true" for r in g_rows)
        min_dur = min(float(r["duration_sec"] or 0.0) for r in g_rows)
        rep_groups.append(
            {
                "phrase_group_id": pg_id,
                "category": rep["category"],
                "sub_source": rep["sub_source"],
                "tag_banks": rep["tag_banks"] or "",
                "clip_name": rep["clip_name"],
                "clip_count": len(g_rows),
                "duration_sec": round(min_dur, 2),
                "likely_radio_filtered": any_radio,
                "en_text": (rep["en_text"] or "").strip(),
                "en_text_recheck": (rep["en_text_recheck"] or "").strip(),
                "zh_text": (rep["zh_text"] or "").strip(),
                "action_type": rep["action_type"] or "chatter",
                "priority": rep["priority"] or "low",
                "needs_manual_review": bool(rep["needs_manual_review"]),
                "manual_review_reason": (rep["manual_review_reason"] or "").strip(),
                "file_path": rep["file_path"] or "",
            }
        )

    # 1. HIGH priority extraction & ROE commands
    high_groups = sorted(
        [g for g in rep_groups if g["priority"] == "high"],
        key=lambda x: (ACTION_ORDER.get(x["action_type"], 9), x["tag_banks"], x["clip_name"]),
    )
    high_cols = [
        "phrase_group_id", "clip_name", "clip_count", "tag_banks", "en_text",
        "en_text_recheck", "zh_text", "action_type", "needs_manual_review", "file_path",
    ]
    with HIGH_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=high_cols)
        w.writeheader()
        for g in high_groups:
            row_out = {k: g[k] for k in high_cols}
            row_out["needs_manual_review"] = "true" if g["needs_manual_review"] else "false"
            w.writerow(row_out)

    act_counts = Counter(g["action_type"] for g in high_groups)
    md_lines = [
        "# 《逃离塔科夫》高优先级撤离规则与动作指令汇总表 (`priority = high`)",
        "",
        f"- **总台词组数**：`{len(high_groups)}`（覆盖 `{sum(g['clip_count'] for g in high_groups)}` 条音频）",
        f"- **动作分级**：`prohibition`={act_counts['prohibition']} | `command`={act_counts['command']} | `warning`={act_counts['warning']} | `status`={act_counts['status']}",
        f"- **待人工试听 (`needs_manual_review=true`)**：`{sum(1 for g in high_groups if g['needs_manual_review'])}`",
        f"- **Pass-2 复核模型**：`{recheck_meta.get('model_used', 'unknown')}`（关闭 VAD、`beam_size=10`、带战术词 prompt）",
        "",
        "| `clip_name` | `tag_banks` | `action_type` | `en_text` (Pass-1) | `en_text_recheck` (Pass-2) | `zh_text` (HUD短指令) | `needs_manual_review` |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for g in high_groups:
        flag = "true" if g["needs_manual_review"] else "false"
        md_lines.append(
            f"| `{md_escape(g['clip_name'])}` | `{md_escape(g['tag_banks'])}` | `{g['action_type']}` | "
            f"{md_escape(g['en_text'])} | {md_escape(g['en_text_recheck'])} | **{md_escape(g['zh_text'])}** | `{flag}` |"
        )
    HIGH_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 2. Manual review queue
    rev_groups = sorted(
        [g for g in rep_groups if g["needs_manual_review"]],
        key=lambda x: (PRIO_ORDER.get(x["priority"], 9), ACTION_ORDER.get(x["action_type"], 9), x["sub_source"], x["clip_name"]),
    )
    rev_cols = [
        "phrase_group_id", "priority", "action_type", "sub_source", "tag_banks",
        "clip_name", "clip_count", "duration_sec", "likely_radio_filtered",
        "en_text", "en_text_recheck", "zh_text", "manual_review_reason", "file_path",
    ]
    with REV_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rev_cols)
        w.writeheader()
        for g in rev_groups:
            row_out = {k: g[k] for k in rev_cols}
            row_out["likely_radio_filtered"] = "true" if g["likely_radio_filtered"] else "false"
            w.writerow(row_out)

    p_counts = Counter(g["priority"] for g in rev_groups)
    rmd = [
        "# 人工试听复核清单 (`needs_manual_review = true`)",
        "",
        f"- **待复核台词组总数**：`{len(rev_groups)}`（`high`={p_counts['high']} | `medium`={p_counts['medium']} | `low`={p_counts['low']}）",
        "- **原则**：凡否定词/动作词听不清、初稿与二次复核冲突、字幕署名/prompt 串词幻觉，均**不硬猜**并列于此处供试听拍板。",
        "- **特别提示**：`pg_un_voice_0786` 与 `pg_un_voice_1058` 在初版因同为俄语字幕署名幻觉导致不同音频被误并一组，试听时请按 CSV 中音频路径逐条核对。",
        "",
        "| `priority` | `action_type` | `sub_source` / `tag_banks` | `clip_name` | 时长/滤波 | `en_text` (v1) | `en_text_recheck` (v2) | 当前 `zh_text` | 待核原因 | 音频文件 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for g in rev_groups:
        rad_tag = "radio" if g["likely_radio_filtered"] else "dry"
        abs_wav = (ROOT / g["file_path"]).as_posix()
        rmd.append(
            f"| `{g['priority']}` | `{g['action_type']}` | `{md_escape(g['sub_source'])}` / `{md_escape(g['tag_banks'])}` | "
            f"`{md_escape(g['clip_name'])}` | {g['duration_sec']:.2f}s / {rad_tag} | "
            f"{md_escape(g['en_text'])[:90]} | {md_escape(g['en_text_recheck'])[:90]} | "
            f"{md_escape(g['zh_text'])} | {md_escape(g['manual_review_reason'])} | "
            f"[wav](file:///{abs_wav}) |"
        )
    REV_MD_PATH.write_text("\n".join(rmd) + "\n", encoding="utf-8")

    return len(high_groups), len(rev_groups)


def main() -> int:
    # Verify backup exists and is untouched before modifying anything
    for fname in ("eft_subs.sqlite", "eft_subs.json", "translations_edit.csv", "zh_translations_map.json", "labels.json"):
        bp = BACKUP_DIR / fname
        if not bp.is_file():
            raise FileNotFoundError(f"Safety stop: missing v1 backup {bp}")

    cal_map = load_merged_calibration()
    recheck_data = json.loads(RECHECK_PATH.read_text(encoding="utf-8"))
    rc_by_aid: dict[str, dict[str, Any]] = recheck_data.get("results", {})

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row

    errors = run_qa(conn, cal_map)
    if errors:
        print(f"QA FAILED with {len(errors)} error(s):")
        for e in errors[:50]:
            print("  ERROR:", e)
        conn.close()
        return 2
    print("GLOBAL QA PASSED: 0 errors!")

    ensure_columns(conn)

    # Save permanent calibrated map backup
    CAL_MAP_PATH.write_text(
        json.dumps(dict(sorted(cal_map.items())), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved calibrated map: {CAL_MAP_PATH} ({len(cal_map)} groups)")

    with conn:
        # Update phrase-group calibration fields on target & long_tape_baseline
        updated_pg_rows = 0
        for pg_id, obj in cal_map.items():
            cur = conn.execute(
                """
                UPDATE audio_entries
                SET zh_text=?, action_type=?, priority=?, needs_manual_review=?, manual_review_reason=?
                WHERE phrase_group_id=? AND role IN ('target', 'long_tape_baseline')
                """,
                (
                    obj["zh_text"].strip(),
                    obj["action_type"],
                    obj["priority"],
                    1 if obj["needs_manual_review"] else 0,
                    obj["manual_review_reason"].strip(),
                    pg_id,
                ),
            )
            updated_pg_rows += cur.rowcount

        # Update per-clip en_text_recheck from Pass-2 JSON
        rc_updates = [(rec.get("en_text_v2", ""), aid) for aid, rec in rc_by_aid.items()]
        conn.executemany(
            "UPDATE audio_entries SET en_text_recheck=? WHERE audio_id=? AND role IN ('target', 'long_tape_baseline')",
            rc_updates,
        )

        # Propagate all calibrated fields to duplicate_alias rows
        alias_cur = conn.execute(
            """
            UPDATE audio_entries
            SET en_text = (SELECT c.en_text FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                en_text_recheck = (SELECT c.en_text_recheck FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                zh_text = (SELECT c.zh_text FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                action_type = (SELECT c.action_type FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                priority = (SELECT c.priority FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                needs_manual_review = (SELECT c.needs_manual_review FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                manual_review_reason = (SELECT c.manual_review_reason FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                verified = (SELECT c.verified FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id)
            WHERE role = 'duplicate_alias' AND canonical_id != audio_id
            """
        )
        print(f"Updated SQLite: {updated_pg_rows} target/long_tape rows, {len(rc_updates)} Pass-2 texts, {alias_cur.rowcount} duplicate_alias rows")

    # Regenerate translations_edit.csv (UTF-8-SIG, 18 columns, needs_manual_review as true/false)
    edit_rows = conn.execute(
        f"""
        SELECT {", ".join(EDIT_COLUMNS)}
        FROM audio_entries
        WHERE role IN ('target', 'long_tape_baseline', 'duplicate_alias')
        ORDER BY
            CASE priority WHEN 'high' THEN 0 WHEN 'medium' THEN 1 WHEN 'low' THEN 2 ELSE 3 END,
            CASE action_type WHEN 'prohibition' THEN 0 WHEN 'command' THEN 1 WHEN 'warning' THEN 2 WHEN 'status' THEN 3 WHEN 'chatter' THEN 4 ELSE 5 END,
            category, sub_source, audio_id
        """
    ).fetchall()
    with EDIT_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EDIT_COLUMNS)
        writer.writeheader()
        for r in edit_rows:
            d = dict(r)
            d["needs_manual_review"] = "true" if int(d.get("needs_manual_review") or 0) else "false"
            writer.writerow(d)
    print(f"Refreshed {EDIT_CSV_PATH}: {len(edit_rows)} data rows, {len(EDIT_COLUMNS)} columns")

    # Regenerate eft_subs.json (serialize needs_manual_review as JSON bool)
    all_rows = []
    for r in conn.execute("SELECT * FROM audio_entries ORDER BY category, sub_source, audio_id"):
        d = dict(r)
        d["needs_manual_review"] = bool(int(d.get("needs_manual_review") or 0))
        all_rows.append(d)
    JSON_PATH.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Refreshed {JSON_PATH}: {len(all_rows)} rows")

    # Update models/labels.json
    lbl_updated = refresh_labels_json(conn)
    print(f"Refreshed {LABELS_PATH}: {lbl_updated} non-background entries")

    # Generate reports
    n_high, n_rev = write_reports(conn, recheck_data)
    print(f"Generated HIGH report: {HIGH_CSV_PATH} & {HIGH_MD_PATH} ({n_high} groups)")
    print(f"Generated REVIEW report: {REV_CSV_PATH} & {REV_MD_PATH} ({n_rev} groups)")

    # Print final distribution summary
    prio_dist = Counter(v["priority"] for v in cal_map.values())
    act_dist = Counter(v["action_type"] for v in cal_map.values())
    nmr_by_prio = Counter((v["priority"], v["needs_manual_review"]) for v in cal_map.values())
    print(f"PRIORITY DIST (groups): {dict(prio_dist)}")
    print(f"ACTION_TYPE DIST (groups): {dict(act_dist)}")
    print(f"MANUAL_REVIEW BY PRIORITY: {dict(sorted(nmr_by_prio.items()))}")

    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
