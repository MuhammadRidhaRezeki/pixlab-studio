from __future__ import annotations

from contextlib import closing
import csv
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


class HistoryManager:
    """SQLite-backed processing history manager."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processing_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_name TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    parameters TEXT NOT NULL,
                    processed_at TEXT NOT NULL,
                    output_path TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'Success'
                )
                """
            )
            conn.commit()

    def add_record(
        self,
        image_name: str,
        operation: str,
        parameters: dict[str, Any] | str,
        output_path: str = "",
        status: str = "Success",
    ) -> int:
        if isinstance(parameters, dict):
            clean_params = {k: v for k, v in parameters.items() if not str(k).startswith("_")}
            param_str = json.dumps(clean_params, ensure_ascii=False)
        else:
            param_str = str(parameters)

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO processing_history
                    (image_name, operation, parameters, processed_at, output_path, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (image_name, operation, param_str, now, output_path, status),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM processing_history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_all(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM processing_history ORDER BY id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def search(self, query: str) -> list[dict[str, Any]]:
        q = f"%{query.strip()}%"
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT * FROM processing_history
                WHERE image_name LIKE ? OR operation LIKE ? OR status LIKE ?
                ORDER BY id DESC
                """,
                (q, q, q),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_record(self, record_id: int) -> None:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM processing_history WHERE id = ?", (record_id,))
            conn.commit()

    def clear_all(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM processing_history")
            conn.commit()

    def count(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM processing_history").fetchone()
            return int(row["cnt"]) if row else 0

    def export_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = self.get_all()
        fieldnames = ["id", "image_name", "operation", "parameters", "processed_at", "output_path", "status"]
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        return out

    def export_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.get_all(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out
