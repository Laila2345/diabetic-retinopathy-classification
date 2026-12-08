"""History of the analyses, stored in SQLite (one row per analysed image)."""

import base64
import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT    NOT NULL,
    filename      TEXT    NOT NULL,
    grade         INTEGER NOT NULL,
    label         TEXT    NOT NULL,
    confidence    REAL    NOT NULL,
    probabilities TEXT    NOT NULL,
    thumbnail     TEXT
)
"""


def default_db_path() -> Path:
    return Path(os.getenv("HISTORY_DB", "data/history.db"))


def thumbnail_base64(image: Image.Image, size: int = 96) -> str:
    thumb = image.copy()
    thumb.thumbnail((size, size))
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


class History:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or default_db_path())
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, filename: str, result: Dict, image: Optional[Image.Image] = None) -> int:
        best = result["prediction"]
        probabilities = {row["class"]: round(row["probability"], 6) for row in result["probabilities"]}
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO analyses (created_at, filename, grade, label, confidence, probabilities, thumbnail) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), filename or "image",
                 best["grade"], best["label"], best["probability"], json.dumps(probabilities),
                 thumbnail_base64(image) if image is not None else None))
            return int(cursor.lastrowid)

    def list(self, limit: int = 50, with_thumbnails: bool = False) -> List[Dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        entries = []
        for row in rows:
            entry = dict(row)
            entry["probabilities"] = json.loads(entry["probabilities"])
            if not with_thumbnails:
                entry.pop("thumbnail")
            entries.append(entry)
        return entries

    def stats(self) -> Dict:
        with closing(self._connect()) as conn:
            total = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            by_grade = dict(conn.execute("SELECT grade, COUNT(*) FROM analyses GROUP BY grade").fetchall())
        return {"total": total, "by_grade": {grade: by_grade.get(grade, 0) for grade in range(5)}}

    def delete(self, entry_id: int) -> bool:
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM analyses WHERE id = ?", (entry_id,)).rowcount > 0

    def clear(self) -> int:
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM analyses").rowcount
