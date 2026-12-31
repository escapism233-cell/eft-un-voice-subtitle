from __future__ import annotations
import os

import csv
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
DB_PATH = ROOT / "data" / "eft_subs.sqlite"
JSON_PATH = ROOT / "data" / "eft_subs.json"
EDIT_CSV_PATH = ROOT / "data" / "translations_edit.csv"
MAP_BACKUP_PATH = ROOT / "data" / "zh_translations_map.json"
LABELS_PATH = ROOT / "models" / "labels.json"
SHARDS_DIR = ROOT / "data" / "translate_shards"

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]*")

FORBIDDEN_TERMS = ["泰拉组", "清道夫", "机械师", "灯光守护者", "灯塔守护者"]
ALLOWED_LATIN = {
    "UNTAR", "UN", "PMC", "USEC", "BEAR", "Scav", "BTR", "HVT", "ROE",
    "EMP", "GPS", "VIP", "Lab", "Labs", "Radio", "OK", "AK", "M4", "RPG",
    "RPG-7", "C4", "UAV", "NATO", "TerraGroup", "Paradigm", "ID", "PTT",
    "EXFIL", "TG-Ci", "TG-y", "United", "Security", "Y", "O", "R", "B", "G",
}
BAD_LITERAL_HALLUCINATIONS = {"谢谢", "谢谢。", "你", "你。", "哦", "哦。", "鸟叫", "鸟叫声", "再见", "再见。"}
EDIT_COLUMNS = [
    "audio_id", "category", "sub_source", "clip_name", "tag_banks",
    "lang_hint", "duration_sec", "phrase_group_id", "en_text", "zh_text",
    "asr_needs_review", "verified", "file_path",
]


def load_merged_shards() -> dict[str, str]:
    merged: dict[str, str] = {}
    shard_sources: dict[str, str] = {}
    files = sorted(SHARDS_DIR.glob("shard_*_zh.json"))
    if len(files) != 11:
        raise AssertionError(f"Expected 11 shard_*_zh.json files, found {len(files)}: {[f.name for f in files]}")

    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise AssertionError(f"{f.name} is not a JSON object")
        for k, v in data.items():
            if not isinstance(v, str):
                raise AssertionError(f"{f.name} key {k} has non-string value: {type(v)}")
            if k in merged:
                raise AssertionError(f"Duplicate key {k} in {f.name} and {shard_sources[k]}")
            merged[k] = v.strip()
            shard_sources[k] = f.name
        print(f"Loaded {f.name}: {len(data)} entries")
    print(f"Merged total entries: {len(merged)}")
    return merged


def run_qa(conn: sqlite3.Connection, zh_map: dict[str, str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    rows = conn.execute(
        """
        SELECT phrase_group_id, role, category, sub_source, clip_name, asr_needs_review, en_text
        FROM audio_entries
        WHERE role IN ('target', 'long_tape_baseline')
          AND (zh_text IS NULL OR TRIM(zh_text) = '')
        """
    ).fetchall()
    expected_meta: dict[str, list[sqlite3.Row]] = {}
    for r in rows:
        expected_meta.setdefault(r["phrase_group_id"], []).append(r)

    expected_keys = set(expected_meta.keys())
    got_keys = set(zh_map.keys())
    missing = sorted(expected_keys - got_keys)
    extra = sorted(got_keys - expected_keys)
    if missing:
        errors.append(f"Missing {len(missing)} phrase_group_id(s): {missing[:10]}")
    if extra:
        errors.append(f"Extra {len(extra)} unexpected phrase_group_id(s): {extra[:10]}")

    latin_counter: Counter[str] = Counter()
    for pg_id in sorted(got_keys & expected_keys):
        zh = zh_map[pg_id]
        if not zh or not zh.strip():
            errors.append(f"Empty zh_text for {pg_id}")
            continue
        if CYRILLIC_RE.search(zh):
            errors.append(f"Cyrillic residue in {pg_id}: {zh}")
        if not CJK_RE.search(zh):
            errors.append(f"No CJK characters in {pg_id}: {zh}")
        for term in FORBIDDEN_TERMS:
            if term in zh:
                errors.append(f"Forbidden term '{term}' in {pg_id}: {zh}")

        sample_row = expected_meta[pg_id][0]
        max_review = max(int(r["asr_needs_review"] or 0) for r in expected_meta[pg_id])
        if sample_row["sub_source"] in {"toxin_radio", "halloween_radio"} and max_review == 1:
            if zh.strip() in BAD_LITERAL_HALLUCINATIONS:
                errors.append(f"Literal hallucination translation in {pg_id} ({sample_row['clip_name']}): {zh}")

        # Check raw Latin words
        for tok in LATIN_WORD_RE.findall(zh):
            if tok not in ALLOWED_LATIN:
                latin_counter[tok] += 1
                warnings.append(f"Unlisted Latin token '{tok}' in {pg_id}: {zh[:100]}")

    if latin_counter:
        print(f"Unlisted Latin tokens summary: {dict(latin_counter.most_common(20))}")
    return errors, warnings


def refresh_labels_json(conn: sqlite3.Connection) -> int:
    if not LABELS_PATH.is_file():
        print(f"WARNING: {LABELS_PATH} not found, skipping.")
        return 0
    meta = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    pg_lookup: dict[str, tuple[str, str]] = {}
    for r in conn.execute(
        "SELECT phrase_group_id, COALESCE(en_text,'') AS en_text, COALESCE(zh_text,'') AS zh_text "
        "FROM audio_entries WHERE role IN ('target', 'long_tape_baseline') AND phrase_group_id != ''"
    ):
        pg = r["phrase_group_id"]
        cur_en, cur_zh = pg_lookup.get(pg, ("", ""))
        if not cur_zh and r["zh_text"]:
            pg_lookup[pg] = (r["en_text"] or cur_en, r["zh_text"])
        elif pg not in pg_lookup:
            pg_lookup[pg] = (r["en_text"], r["zh_text"])

    updated = 0
    for item in meta.get("labels", []):
        key = item.get("label_key", "")
        if key in pg_lookup:
            en_t, zh_t = pg_lookup[key]
            if en_t:
                item["en_text"] = en_t
            if zh_t:
                item["zh_text"] = zh_t
                updated += 1
    LABELS_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return updated


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Only run QA checks without modifying DB/files")
    args = parser.parse_args()

    zh_map = load_merged_shards()

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row

    # Check if already applied (idempotency notice)
    remaining = conn.execute(
        "SELECT COUNT(DISTINCT phrase_group_id) FROM audio_entries "
        "WHERE role IN ('target', 'long_tape_baseline') AND (zh_text IS NULL OR TRIM(zh_text) = '')"
    ).fetchone()[0]
    print(f"Untranslated phrase_group_id count currently in DB: {remaining}")

    errors, warnings = run_qa(conn, zh_map)
    print(f"QA result: {len(errors)} error(s), {len(warnings)} warning(s)")
    for w in warnings[:30]:
        print(f"  WARN: {w}")
    if len(warnings) > 30:
        print(f"  ... ({len(warnings) - 30} more warnings)")
    if errors:
        for e in errors[:50]:
            print(f"  ERROR: {e}")
        conn.close()
        return 2

    if args.dry_run:
        print("DRY RUN complete (0 errors). No files modified.")
        conn.close()
        return 0

    # 1. Permanent backup map
    MAP_BACKUP_PATH.write_text(
        json.dumps(dict(sorted(zh_map.items())), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved backup map: {MAP_BACKUP_PATH} ({len(zh_map)} keys)")

    # 2. Update SQLite transactionally (keep original en_text and verified=0 untouched)
    updated_rows = 0
    with conn:
        for pg_id, zh_text in zh_map.items():
            cur = conn.execute(
                "UPDATE audio_entries SET zh_text = ? "
                "WHERE phrase_group_id = ? AND role IN ('target', 'long_tape_baseline')",
                (zh_text, pg_id),
            )
            updated_rows += cur.rowcount

        alias_cur = conn.execute(
            """
            UPDATE audio_entries
            SET en_text = (SELECT c.en_text FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                zh_text = (SELECT c.zh_text FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                verified = (SELECT c.verified FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id)
            WHERE role = 'duplicate_alias' AND canonical_id != audio_id
            """
        )
        alias_updated = alias_cur.rowcount
    print(f"Updated SQLite: {updated_rows} target/long_tape rows, {alias_updated} duplicate_alias rows")

    # 3. Regenerate translations_edit.csv (UTF-8-SIG for Excel)
    edit_rows = conn.execute(
        f"""
        SELECT {", ".join(EDIT_COLUMNS)}
        FROM audio_entries
        WHERE role IN ('target', 'long_tape_baseline', 'duplicate_alias')
        ORDER BY category, sub_source, audio_id
        """
    ).fetchall()
    with EDIT_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EDIT_COLUMNS)
        writer.writeheader()
        for r in edit_rows:
            writer.writerow(dict(r))
    print(f"Refreshed {EDIT_CSV_PATH}: {len(edit_rows)} data rows")

    # 4. Regenerate eft_subs.json (all rows)
    all_rows = [dict(r) for r in conn.execute("SELECT * FROM audio_entries ORDER BY category, sub_source, audio_id")]
    JSON_PATH.write_text(json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Refreshed {JSON_PATH}: {len(all_rows)} rows")

    # 5. Update models/labels.json
    labels_updated = refresh_labels_json(conn)
    print(f"Refreshed {LABELS_PATH}: {labels_updated} non-background entries with zh_text")

    conn.close()
    print("WRITEBACK COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
