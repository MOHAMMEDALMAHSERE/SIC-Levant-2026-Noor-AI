"""Build a SQLite metadata database from signs_template.json.

This database stores sign metadata and relative video paths only.
The MP4 files remain in the project's videos/ directory.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_JSON = PROJECT_DIR / "signs_template.json"
DEFAULT_DB = PROJECT_DIR / "signs.db"


def normalize_arabic(text: str) -> str:
    """Apply the same basic Arabic normalization used by the retrieval module."""
    text = text.strip()
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = re.sub(r"[\u064B-\u065F\u0670ـ]", "", text)
    return text


def build_database(json_path: Path, db_path: Path) -> tuple[int, int]:
    if not json_path.is_file():
        raise FileNotFoundError(f"Sign dictionary not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as file:
        signs = json.load(file)

    if not isinstance(signs, dict):
        raise ValueError("The root of signs_template.json must be a JSON object.")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)

    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS signs (
                    sign_id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    meaning TEXT NOT NULL DEFAULT '',
                    video_path TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sign_phrases (
                    phrase_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sign_id TEXT NOT NULL,
                    phrase TEXT NOT NULL,
                    normalized_phrase TEXT NOT NULL,
                    phrase_type TEXT NOT NULL
                        CHECK (phrase_type IN ('meaning', 'alias')),
                    FOREIGN KEY (sign_id) REFERENCES signs(sign_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_sign_phrases_normalized
                    ON sign_phrases(normalized_phrase);
                CREATE INDEX IF NOT EXISTS idx_sign_phrases_sign_id
                    ON sign_phrases(sign_id);
                """
            )

            # Rebuild these two tables from the JSON source on every run.
            connection.execute("DELETE FROM sign_phrases")
            connection.execute("DELETE FROM signs")

            sign_rows = []
            phrase_rows = []

            for sign_id, data in signs.items():
                if not isinstance(data, dict):
                    raise ValueError(f"Invalid sign record: {sign_id}")

                video_path = str(data.get("video", "")).strip().replace("\\", "/")
                if not video_path:
                    raise ValueError(f"Missing video path for sign: {sign_id}")

                canonical_name = str(data.get("canonical_name") or sign_id).strip()
                meaning = str(data.get("meaning") or "").strip()
                phrases = data.get("phrases", [])
                if not isinstance(phrases, list):
                    raise ValueError(f"Phrases must be a list for sign: {sign_id}")

                sign_rows.append((sign_id, canonical_name, meaning, video_path))

                if meaning:
                    phrase_rows.append(
                        (sign_id, meaning, normalize_arabic(meaning), "meaning")
                    )

                for phrase in phrases:
                    phrase = str(phrase).strip()
                    if phrase:
                        phrase_rows.append(
                            (sign_id, phrase, normalize_arabic(phrase), "alias")
                        )

            connection.executemany(
                """INSERT INTO signs
                   (sign_id, canonical_name, meaning, video_path)
                   VALUES (?, ?, ?, ?)""",
                sign_rows,
            )
            connection.executemany(
                """INSERT INTO sign_phrases
                   (sign_id, phrase, normalized_phrase, phrase_type)
                   VALUES (?, ?, ?, ?)""",
                phrase_rows,
            )

        return len(sign_rows), len(phrase_rows)
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the sign metadata SQLite database.")
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON,
                        help="Path to signs_template.json")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB,
                        help="Output SQLite database path (default: signs.db)")
    args = parser.parse_args()

    sign_count, phrase_count = build_database(args.json, args.db)
    print("SQLite database created successfully.")
    print(f"Database: {args.db.resolve()}")
    print(f"Signs inserted: {sign_count}")
    print(f"Meaning/alias rows inserted: {phrase_count}")
    print("Video files were not copied into the database.")


if __name__ == "__main__":
    main()
