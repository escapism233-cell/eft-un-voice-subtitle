from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from runtime.inference_engine import compute_labels_sha256  # noqa: E402

DB_PATH = ROOT / "data" / "eft_subs.sqlite"
JSON_PATH = ROOT / "data" / "eft_subs.json"
EDIT_CSV_PATH = ROOT / "data" / "translations_edit.csv"
LABELS_PATH = ROOT / "models" / "labels.json"

VALID_ACTIONS = {"prohibition", "command", "warning", "status", "chatter"}
VALID_PRIORITIES = {"high", "medium", "low"}
EDITABLE_ROLES = {"target", "long_tape_baseline", "duplicate_alias"}
TRUE_TOKENS = {"1", "true", "yes", "y"}
FALSE_TOKENS = {"0", "false", "no", "n"}


def parse_bool_strict(val: Any, field: str, aid: str) -> int:
    s = str(val if val is not None else "").strip().lower()
    if s in TRUE_TOKENS:
        return 1
    if s in FALSE_TOKENS:
        return 0
    raise ValueError(f"Invalid boolean {field}={val!r} for audio_id={aid}")


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def refresh_labels_json(conn: sqlite3.Connection, labels_path: Path = LABELS_PATH) -> int:
    if not labels_path.is_file():
        return 0
    meta = json.loads(labels_path.read_text(encoding="utf-8"))
    cols = {r[1] for r in conn.execute("PRAGMA table_info(audio_entries)")}
    has_cal = {"action_type", "priority", "needs_manual_review"}.issubset(cols)
    select_sql = (
        "SELECT phrase_group_id, COALESCE(en_text,'') AS en_text, COALESCE(zh_text,'') AS zh_text, duration_sec, "
        + (
            "COALESCE(action_type,'') AS action_type, COALESCE(priority,'') AS priority, COALESCE(needs_manual_review,0) AS needs_manual_review "
            if has_cal
            else "'chatter' AS action_type, 'low' AS priority, 0 AS needs_manual_review "
        )
        + "FROM audio_entries WHERE role IN ('target', 'long_tape_baseline') AND phrase_group_id != '' "
        + "ORDER BY phrase_group_id, audio_id"
    )
    pg_lookup: dict[str, dict[str, Any]] = {}
    for r in conn.execute(select_sql):
        pg = r["phrase_group_id"]
        dur = float(r["duration_sec"] or 2.0)
        cur = pg_lookup.get(pg)
        if cur is None:
            pg_lookup[pg] = {
                "en_text": r["en_text"],
                "zh_text": r["zh_text"],
                "action_type": r["action_type"] or "chatter",
                "priority": r["priority"] or "low",
                "needs_manual_review": bool(r["needs_manual_review"]),
                "min_duration_sec": dur,
                "max_duration_sec": dur,
            }
        else:
            if not cur["zh_text"] and r["zh_text"]:
                cur["zh_text"] = r["zh_text"]
                cur["en_text"] = r["en_text"] or cur["en_text"]
            if r["action_type"]:
                cur["action_type"] = r["action_type"]
            if r["priority"]:
                cur["priority"] = r["priority"]
            cur["needs_manual_review"] = cur["needs_manual_review"] or bool(r["needs_manual_review"])
            cur["min_duration_sec"] = min(cur["min_duration_sec"], dur)
            cur["max_duration_sec"] = max(cur["max_duration_sec"], dur)

    updated = 0
    for item in meta.get("labels", []):
        key = item.get("label_key", "")
        if key in pg_lookup:
            info = pg_lookup[key]
            if info["en_text"]:
                item["en_text"] = info["en_text"]
            if info["zh_text"]:
                item["zh_text"] = info["zh_text"]
            item["duration_sec"] = round(info["min_duration_sec"], 4)
            item["max_duration_sec"] = round(info["max_duration_sec"], 4)
            if has_cal:
                item["action_type"] = info["action_type"]
                item["priority"] = info["priority"]
                item["needs_manual_review"] = bool(info["needs_manual_review"])
            updated += 1
    meta["labels_sha256"] = compute_labels_sha256(meta["labels"])
    atomic_write_text(labels_path, json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return updated


def sync_from_csv(
    db_path: Path = DB_PATH,
    csv_path: Path = EDIT_CSV_PATH,
    json_path: Path = JSON_PATH,
    labels_path: Path = LABELS_PATH,
) -> int:
    if not db_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError(f"Missing {db_path} or {csv_path}")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        db_cols = {r[1] for r in conn.execute("PRAGMA table_info(audio_entries)")}
        has_cal_cols = {
            "en_text_recheck", "action_type", "priority", "needs_manual_review", "manual_review_reason"
        }.issubset(db_cols)

        known_rows = {
            r["audio_id"]: {"role": r["role"], "canonical_id": r["canonical_id"]}
            for r in conn.execute("SELECT audio_id, role, canonical_id FROM audio_entries")
        }

        required_cols = {"audio_id", "en_text", "zh_text", "verified"}
        if has_cal_cols:
            required_cols |= {
                "en_text_recheck", "action_type", "priority", "needs_manual_review", "manual_review_reason"
            }

        validated: list[tuple[Any, ...]] = []
        seen_ids: set[str] = set()
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            csv_fields = set(reader.fieldnames or [])
            missing_cols = sorted(required_cols - csv_fields)
            if missing_cols:
                raise ValueError(f"CSV missing required column(s): {missing_cols}")

            for line_no, row in enumerate(reader, start=2):
                aid = (row.get("audio_id") or "").strip()
                if not aid:
                    raise ValueError(f"CSV line {line_no}: empty audio_id")
                if aid in seen_ids:
                    raise ValueError(f"CSV line {line_no}: duplicate audio_id={aid}")
                if aid not in known_rows:
                    raise ValueError(f"CSV line {line_no}: unknown audio_id={aid}")
                role = known_rows[aid]["role"]
                if role not in EDITABLE_ROLES:
                    raise ValueError(f"CSV line {line_no}: audio_id={aid} has non-editable role={role!r}")
                seen_ids.add(aid)

                en_text = row["en_text"] if row["en_text"] is not None else ""
                zh_text = row["zh_text"] if row["zh_text"] is not None else ""
                verified = parse_bool_strict(row["verified"], "verified", aid)

                if has_cal_cols:
                    en_recheck = row["en_text_recheck"] if row["en_text_recheck"] is not None else ""
                    action_type = (row["action_type"] or "").strip()
                    priority = (row["priority"] or "").strip()
                    if action_type not in VALID_ACTIONS:
                        raise ValueError(f"CSV line {line_no} ({aid}): invalid action_type={action_type!r}")
                    if priority not in VALID_PRIORITIES:
                        raise ValueError(f"CSV line {line_no} ({aid}): invalid priority={priority!r}")
                    nmr = parse_bool_strict(row["needs_manual_review"], "needs_manual_review", aid)
                    reason = (row["manual_review_reason"] or "").strip()
                    if nmr == 1 and not reason:
                        raise ValueError(f"CSV line {line_no} ({aid}): needs_manual_review=true requires non-empty manual_review_reason")
                    validated.append((en_text, en_recheck, zh_text, action_type, priority, nmr, reason, verified, aid))
                else:
                    validated.append((en_text, zh_text, verified, aid))

        # Apply all validated edits atomically inside a single transaction
        with conn:
            if has_cal_cols:
                conn.executemany(
                    """
                    UPDATE audio_entries
                    SET en_text=?, en_text_recheck=?, zh_text=?, action_type=?, priority=?,
                        needs_manual_review=?, manual_review_reason=?, verified=?
                    WHERE audio_id=?
                    """,
                    validated,
                )
                conn.execute(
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
            else:
                conn.executemany(
                    "UPDATE audio_entries SET en_text=?, zh_text=?, verified=? WHERE audio_id=?",
                    validated,
                )
                conn.execute(
                    """
                    UPDATE audio_entries
                    SET en_text = (SELECT c.en_text FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                        zh_text = (SELECT c.zh_text FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id),
                        verified = (SELECT c.verified FROM audio_entries c WHERE c.audio_id = audio_entries.canonical_id)
                    WHERE role = 'duplicate_alias' AND canonical_id != audio_id
                    """
                )

        all_rows = []
        for r in conn.execute("SELECT * FROM audio_entries ORDER BY category, sub_source, audio_id"):
            d = dict(r)
            if "needs_manual_review" in d:
                d["needs_manual_review"] = bool(int(d.get("needs_manual_review") or 0))
            all_rows.append(d)
        atomic_write_text(json_path, json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")
        labels_updated = refresh_labels_json(conn, labels_path=labels_path)
        print(
            f"Synced {len(validated)} row(s) from {csv_path} into {db_path}, "
            f"refreshed {json_path}, and updated {labels_updated} entries in {labels_path}"
        )
        return len(validated)
    finally:
        conn.close()


def main() -> int:
    sync_from_csv()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
