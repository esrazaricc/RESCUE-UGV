"""Persistent STOP latch for mock mission management."""

import sqlite3
from contextlib import closing


class StopStore:

    def __init__(self, path):
        self.path = str(path)

        with closing(sqlite3.connect(self.path)) as db:
            with db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS stop_latches (
                        mission_id TEXT PRIMARY KEY,
                        stamp_ns INTEGER NOT NULL,
                        reason_code TEXT NOT NULL
                    )
                """)

    def is_latched(self, mission_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                """
                SELECT mission_id
                FROM stop_latches
                WHERE mission_id = ?
                """,
                (mission_id,),
            ).fetchone()

        return row is not None

    def latch(self, mission_id, stamp_ns, reason_code):
        with closing(sqlite3.connect(self.path)) as db:
            with db:
                db.execute(
                    """
                    INSERT OR IGNORE INTO stop_latches
                    (mission_id, stamp_ns, reason_code)
                    VALUES (?, ?, ?)
                    """,
                    (mission_id, stamp_ns, reason_code),
                )
