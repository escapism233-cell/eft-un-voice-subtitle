from __future__ import annotations
import os

import json
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
DB_PATH = ROOT / "data" / "eft_subs.sqlite"
SHARDS_DIR = ROOT / "data" / "translate_shards"


def split_even(items: list[dict], n_parts: int) -> list[list[dict]]:
    total = len(items)
    base, rem = divmod(total, n_parts)
    parts: list[list[dict]] = []
    idx = 0
    for i in range(n_parts):
        size = base + (1 if i < rem else 0)
        parts.append(items[idx : idx + size])
        idx += size
    return parts


def balance_by_chars(items: list[dict], n_parts: int) -> list[list[dict]]:
    buckets: list[list[dict]] = [[] for _ in range(n_parts)]
    totals = [0] * n_parts
    for item in sorted(items, key=lambda x: len(x["en_text"]), reverse=True):
        k = min(range(n_parts), key=lambda i: totals[i])
        buckets[k].append(item)
        totals[k] += len(item["en_text"])
    for b in buckets:
        b.sort(key=lambda x: (x["sub_source"], x["phrase_group_id"]))
    return buckets


def main() -> int:
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"Missing DB: {DB_PATH}")

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(audio_entries)")}
    lang_expr = "COALESCE(NULLIF(TRIM(detected_lang), ''), NULLIF(TRIM(lang_hint), ''), 'unknown')" if "detected_lang" in cols else "COALESCE(NULLIF(TRIM(lang_hint), ''), 'unknown')"

    query = f"""
        SELECT
            phrase_group_id,
            role,
            category,
            sub_source,
            tag_banks,
            clip_name,
            {lang_expr} AS lang,
            COALESCE(asr_needs_review, 0) AS asr_needs_review,
            COALESCE(en_text, '') AS en_text
        FROM audio_entries
        WHERE role IN ('target', 'long_tape_baseline')
          AND (zh_text IS NULL OR TRIM(zh_text) = '')
        ORDER BY category, sub_source, phrase_group_id, audio_id
    """
    rows = conn.execute(query).fetchall()
    conn.close()

    if not rows:
        print("No untranslated rows found.")
        return 1

    grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        pg = (r["phrase_group_id"] or "").strip()
        if not pg:
            raise AssertionError(f"Found row with empty phrase_group_id: {dict(r)}")
        grouped[pg].append(r)

    groups: list[dict] = []
    for pg_id in sorted(grouped.keys()):
        g_rows = grouped[pg_id]
        roles = {r["role"] for r in g_rows}
        cats = Counter(r["category"] for r in g_rows)
        subs = Counter(r["sub_source"] for r in g_rows)
        langs = Counter((r["lang"] or "").lower() for r in g_rows)
        tags_set = sorted({(r["tag_banks"] or "").strip() for r in g_rows if (r["tag_banks"] or "").strip()})

        texts = [r["en_text"].strip() for r in g_rows if (r["en_text"] or "").strip()]
        if texts:
            text_counts = Counter(texts)
            canonical_text = text_counts.most_common(1)[0][0]
            alt_texts = [t for t, _ in text_counts.most_common() if t != canonical_text][:2]
        else:
            canonical_text = ""
            alt_texts = []

        role = "long_tape_baseline" if "long_tape_baseline" in roles else "target"
        entry = {
            "phrase_group_id": pg_id,
            "role": role,
            "category": cats.most_common(1)[0][0],
            "sub_source": subs.most_common(1)[0][0],
            "tag_banks": ", ".join(tags_set),
            "clip_name": g_rows[0]["clip_name"],
            "lang": langs.most_common(1)[0][0],
            "asr_needs_review": int(max(int(r["asr_needs_review"] or 0) for r in g_rows)),
            "en_text": canonical_text,
        }
        if alt_texts:
            entry["alt_texts"] = alt_texts
        groups.append(entry)

    total_groups = len(groups)
    print(f"Total untranslated rows: {len(rows)}, distinct phrase_group_id: {total_groups}")
    cat_lang_counts = Counter((g["role"], g["category"], g["lang"]) for g in groups)
    for k, v in sorted(cat_lang_counts.items()):
        print(f"  {k}: {v}")

    un_en = sorted(
        [g for g in groups if g["role"] == "target" and g["category"] == "un_voice" and g["lang"] != "ru"],
        key=lambda x: (x["sub_source"], x["phrase_group_id"]),
    )
    un_ru = sorted(
        [g for g in groups if g["role"] == "target" and g["category"] == "un_voice" and g["lang"] == "ru"],
        key=lambda x: (x["sub_source"], x["phrase_group_id"]),
    )
    radio_short = sorted(
        [g for g in groups if g["role"] == "target" and g["category"] == "radio_dialogue"],
        key=lambda x: (x["sub_source"], x["phrase_group_id"]),
    )
    long_tapes = sorted(
        [g for g in groups if g["role"] == "long_tape_baseline"],
        key=lambda x: (x["sub_source"], x["phrase_group_id"]),
    )
    others = [
        g for g in groups
        if g not in un_en and g not in un_ru and g not in radio_short and g not in long_tapes
    ]
    if others:
        raise AssertionError(f"Unclassified groups found: {len(others)} e.g. {others[:3]}")

    shards_spec: list[tuple[str, str, list[dict]]] = []
    for i, part in enumerate(split_even(un_en, 6), start=1):
        shards_spec.append((f"shard_{i:02d}.json", "un_voice_en", part))
    for i, part in enumerate(split_even(un_ru, 2), start=7):
        shards_spec.append((f"shard_{i:02d}.json", "un_voice_ru", part))
    shards_spec.append(("shard_09.json", "radio_dialogue", radio_short))
    for i, part in enumerate(balance_by_chars(long_tapes, 2), start=10):
        shards_spec.append((f"shard_{i:02d}.json", "long_tape_baseline", part))

    # Recreate clean shards dir
    if SHARDS_DIR.exists():
        shutil.rmtree(SHARDS_DIR)
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    manifest_entries: list[dict] = []
    for fname, bucket_type, items in shards_spec:
        # Remove internal 'role' only? Keep it for translator clarity
        out_path = SHARDS_DIR / fname
        out_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        char_count = sum(len(x["en_text"]) for x in items)
        asr_flagged = sum(1 for x in items if x["asr_needs_review"])
        for x in items:
            if x["phrase_group_id"] in seen_ids:
                raise AssertionError(f"Duplicate phrase_group_id across shards: {x['phrase_group_id']}")
            seen_ids.add(x["phrase_group_id"])
        manifest_entries.append(
            {
                "shard": fname,
                "path": str(out_path),
                "bucket": bucket_type,
                "count": len(items),
                "chars": char_count,
                "asr_needs_review_count": asr_flagged,
            }
        )
        print(f"Wrote {fname}: {len(items)} items, {char_count} chars, asr_review={asr_flagged} ({bucket_type})")

    assert len(seen_ids) == total_groups, f"Mismatch: {len(seen_ids)} != {total_groups}"
    manifest = {
        "total_groups": total_groups,
        "total_chars": sum(m["chars"] for m in manifest_entries),
        "shards": manifest_entries,
    }
    (SHARDS_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TOTAL: {manifest['total_groups']} groups, {manifest['total_chars']} chars across {len(manifest_entries)} shards.")
    if total_groups != 1288:
        print(f"WARNING: expected 1288 groups, got {total_groups}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
