"""Lưu sự kiện vào SQLite (data/events.db) + ảnh chụp. Một dòng / sự kiện: ghi lúc bắt đầu, cập nhật lúc kết thúc."""
import csv
import io
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from .config import ROOT

FIELDS = ["id", "type", "detail", "track_id", "source", "start_wall", "end_wall",
          "start_s", "end_s", "duration_s", "snapshot", "ongoing"]


def now():
    return datetime.now().isoformat(timespec="seconds")


class EventStore:
    def __init__(self, db_path: Path, snap_dir: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snap_dir = snap_dir
        self.lock = threading.Lock()
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock, self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, type TEXT, detail TEXT, track_id INTEGER, source TEXT,
                start_wall TEXT, end_wall TEXT, start_s REAL, end_s REAL, duration_s REAL, snapshot TEXT,
                ongoing INTEGER)""")
            self.db.execute("UPDATE events SET ongoing = 0 WHERE ongoing = 1")  # lần chạy trước tắt đột ngột
        self.session_start = now()

    def start(self, type_, detail, track_id, source, t, jpg=None):
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO events (type, detail, track_id, source, start_wall, start_s, ongoing) "
                "VALUES (?, ?, ?, ?, ?, ?, 1)", (type_, detail, track_id, source, now(), round(t, 2)))
            eid = cur.lastrowid
            if jpg is not None:
                self.snap_dir.mkdir(parents=True, exist_ok=True)
                p = self.snap_dir / f"{eid:06d}_{type_}_{detail}.jpg"
                p.write_bytes(jpg)
                self.db.execute("UPDATE events SET snapshot = ? WHERE id = ?",
                                (p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p), eid))
        return self.get(eid)

    def end(self, eid, t_start, t_end):
        with self.lock, self.db:
            self.db.execute("UPDATE events SET end_wall = ?, end_s = ?, duration_s = ?, ongoing = 0 WHERE id = ?",
                            (now(), round(t_end, 2), round(max(t_end - t_start, 0), 2), eid))
        return self.get(eid)

    def get(self, eid):
        with self.lock:
            r = self.db.execute("SELECT * FROM events WHERE id = ?", (eid,)).fetchone()
        return dict(r) if r else None

    def recent(self, limit=50, type_=None, since=None):
        """since: chỉ lấy sự kiện bắt đầu từ mốc này (chuỗi ISO) + sự kiện còn đang diễn ra."""
        conds, args = [], []
        if type_:
            conds, args = ["type = ?"], [type_]
        if since:
            conds.append("(start_wall >= ? OR ongoing = 1)"); args.append(since)
        q = "SELECT * FROM events" + (" WHERE " + " AND ".join(conds) if conds else "")
        with self.lock:
            return [dict(r) for r in self.db.execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit))]

    def new_session(self):
        """Bắt đầu phiên mới: danh sách cảnh báo + đếm 'phiên này' tính lại từ bây giờ (DB/CSV vẫn giữ hết)."""
        self.session_start = now()
        return self.session_start

    def count_since(self, wall):
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM events WHERE start_wall >= ?", (wall,)).fetchone()[0]

    def to_csv(self):
        buf = io.StringIO()
        w = csv.DictWriter(buf, FIELDS)
        w.writeheader()
        with self.lock:
            w.writerows(dict(r) for r in self.db.execute("SELECT * FROM events ORDER BY id"))
        return buf.getvalue()
