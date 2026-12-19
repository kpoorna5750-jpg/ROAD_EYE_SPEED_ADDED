import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Mapping


DATABASE_PATH = Path(__file__).with_name("road_reports.db")


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(str(DATABASE_PATH))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    with closing(_connect()) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS road_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    issue_type TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    severity TEXT NOT NULL,
                    location TEXT NOT NULL,
                    latitude REAL,
                    longitude REAL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            existing_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(road_reports)"
                ).fetchall()
            }
            if "status" not in existing_columns:
                connection.execute(
                    """
                    ALTER TABLE road_reports
                    ADD COLUMN status TEXT NOT NULL DEFAULT 'Open'
                    """
                )
            if "image_data" not in existing_columns:
                connection.execute(
                    """
                    ALTER TABLE road_reports
                    ADD COLUMN image_data BLOB
                    """
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions (id)
                        ON DELETE CASCADE
                )
                """
            )


def save_report(report_data: Mapping[str, Any]) -> int:
    with closing(_connect()) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO road_reports (
                    issue_type, description, severity, location, latitude, longitude,
                    status, image_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_data["issue_type"],
                    report_data.get("description", ""),
                    report_data["severity"],
                    report_data["location"],
                    report_data.get("latitude"),
                    report_data.get("longitude"),
                    report_data.get("status", "Open"),
                    report_data.get("image_data"),
                ),
            )
            return int(cursor.lastrowid)


def get_all_reports() -> List[Dict[str, Any]]:
    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT * FROM road_reports ORDER BY created_at DESC, id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def update_report_status(report_id: int, status: str) -> None:
    if not isinstance(report_id, int) or isinstance(report_id, bool) or report_id < 1:
        raise ValueError("A valid report ID is required.")
    if status not in ("Open", "In Review", "Resolved"):
        raise ValueError("Report status must be Open, In Review, or Resolved.")

    with closing(_connect()) as connection:
        with connection:
            cursor = connection.execute(
                "UPDATE road_reports SET status = ? WHERE id = ?",
                (status, report_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("The report was not found.")


def delete_report(report_id: int) -> None:
    if not isinstance(report_id, int) or isinstance(report_id, bool) or report_id < 1:
        raise ValueError("A valid report ID is required.")

    with closing(_connect()) as connection:
        with connection:
            cursor = connection.execute(
                "DELETE FROM road_reports WHERE id = ?",
                (report_id,),
            )
            if cursor.rowcount != 1:
                raise ValueError("The report was not found.")


def create_chat_session() -> int:
    with closing(_connect()) as connection:
        with connection:
            cursor = connection.execute("INSERT INTO chat_sessions DEFAULT VALUES")
            return int(cursor.lastrowid)


def save_chat_message(session_id: int, role: str, content: str) -> int:
    if not isinstance(session_id, int) or isinstance(session_id, bool) or session_id < 1:
        raise ValueError("A valid chat session ID is required.")
    if role not in ("user", "assistant"):
        raise ValueError("Chat message role must be user or assistant.")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Chat message content is required.")

    with closing(_connect()) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO chat_messages (session_id, role, content)
                VALUES (?, ?, ?)
                """,
                (session_id, role, content.strip()),
            )
            return int(cursor.lastrowid)


def get_chat_messages(session_id: int) -> List[Dict[str, Any]]:
    if not isinstance(session_id, int) or isinstance(session_id, bool) or session_id < 1:
        raise ValueError("A valid chat session ID is required.")

    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT role, content, created_at
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY id
            """,
            (session_id,),
        ).fetchall()
    return [dict(row) for row in rows]
