"""Engine: frame -> phát hiện người + ByteTrack (ID; có pose thì thêm 17 keypoint) -> model PPE -> gán PPE theo
keypoint -> luật (thiếu PPE, vùng cấm, té ngã) -> vẽ -> sự kiện (SQLite + ảnh). Dùng chung cho run.py và dashboard.
Phần nào chạy do `features` trong config quyết định (mặc định chỉ vùng cấm)."""
import time

import cv2
import numpy as np
from ultralytics import YOLO

from .config import model_path, resolve
from .draw import draw
from .events import EventStore
from .ppe import ITEMS, PPEDetector, assign, item_state
from .rules import Debouncer, foot_point, is_lying
from .zones import zone_of

KINDS = ("ppe", "zone", "fall")


class Engine:
    def __init__(self, cfg, frame_size, zones=None, store: EventStore = None, source=""):
        pc, qc = cfg["pose"], cfg["ppe"]
        f = cfg.get("features", {})
        self.feat = {k: bool(f.get(k, True)) for k in ("pose", "ppe", "fall")}
        self.feat["pose"] |= self.feat["ppe"] or self.feat["fall"]   # PPE / té ngã cần keypoint
        self.pc, self.kc = pc, pc["kpt_conf"]
        self.pose = YOLO(model_path(pc["weights"] if self.feat["pose"] else pc.get("detector", "yolo11n.pt")))
        self.tracker = str(resolve(pc["tracker"]))
        self.ppe = PPEDetector(model_path(qc["weights"], required=True), qc["imgsz"], qc["conf"]) \
            if self.feat["ppe"] and qc.get("weights") else None
        self.ppe_every = max(1, int(qc.get("every", 1)))
        self.required = []
        if self.ppe:
            for it in qc.get("required", []):
                if it in ITEMS and ITEMS[it][0] in self.ppe.classes:
                    self.required.append(it)
                else:
                    print(f"[warn] Bỏ mục PPE '{it}': model không có lớp {ITEMS.get(it, ('?',))[0]}")
        self.fall_cfg = {k: cfg["rules"]["fall"][k] for k in ("torso_deg", "aspect")}
        self.deb = {k: Debouncer(**cfg["rules"][k]) for k in KINDS}
        self.zones = zones or []      # list đa giác pixel; gán list mới để đổi vùng (an toàn giữa các thread)
        self.w, self.h = frame_size
        self.store, self.source = store, source
        self.open = {}                # (kind, key) -> (event_id, t_start)
        self.seen_ids = set()
        self.fps = self.latency_ms = 0.0
        self._prev, self._n, self._ppe_dets = None, 0, []

    # ------------------------------------------------------------------ suy luận
    def _persons(self, frame):
        r = self.pose.track(frame, persist=True, tracker=self.tracker, imgsz=self.pc["imgsz"], conf=self.pc["conf"],
                            classes=[0], verbose=False)[0]
        b = r.boxes
        if b is None or b.id is None:
            return []
        if r.keypoints is not None:
            kpts = r.keypoints.data.cpu().numpy()
        else:  # detector thường: không có keypoint -> điểm chân lấy giữa cạnh dưới box
            kpts = np.zeros((len(b), 17, 3), np.float32)
        return [{"id": int(i), "box": x, "conf": float(c), "kpts": k} for i, x, c, k in
                zip(b.id.cpu().numpy(), b.xyxy.cpu().numpy().tolist(), b.conf.cpu().numpy(), kpts)]

    def step(self, frame, t):
        """Frame BGR (bị vẽ đè) + thời điểm t (giây). -> dict kết quả gồm 'started' / 'ended' (sự kiện mới)."""
        t0 = time.time()
        persons = self._persons(frame)
        if self.ppe and self._n % self.ppe_every == 0:
            self._ppe_dets = self.ppe(frame)
        self._n += 1
        slots = assign(persons, self._ppe_dets, self.kc) if self.ppe else {}

        zones = self.zones
        obs = {k: {} for k in KINDS}
        for p in persons:
            tid = p["id"]
            self.seen_ids.add(tid)
            p["slots"] = slots.get(tid, {})
            p["foot"] = foot_point(p, self.kc)
            big = (p["box"][3] - p["box"][1]) >= self.pc["max_box_h"] * self.h
            for it in self.required:
                st = item_state(it, p["slots"], p, self.kc, self.ppe.classes)
                if st is not None:
                    obs["ppe"][(tid, "no_" + it)] = st == "missing"
            z = None if big else zone_of(zones, p["foot"])
            for zi in range(len(zones)):
                obs["zone"][(tid, f"Z{zi + 1}")] = z == zi
            ly = None if big or not self.feat["fall"] else is_lying(p, self.kc, **self.fall_cfg)
            if ly is not None:
                obs["fall"][(tid, "fall")] = ly

        started, ended = [], []
        for kind in KINDS:
            s, e = self.deb[kind].update(t, obs[kind])
            started += [(kind, k) for k in s]
            ended += [(kind, k, t1, t2) for k, t1, t2 in e]
        for p in persons:
            mine = [(kind, k) for kind in KINDS for k in self.deb[kind].st if k[0] == p["id"]]
            p["alerts"] = [(kind, k[1]) for kind, k in mine if self.deb[kind].is_on(k)]
            p["pending"] = [(kind, k[1]) for kind, k in mine if self.deb[kind].is_pending(k, t)]

        now = time.time()
        self.latency_ms = (now - t0) * 1000
        if self._prev is not None:
            inst = 1.0 / max(now - self._prev, 1e-6)
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self._prev = now

        hot = {int(d[1:]) - 1 for p in persons for kind, d in p["alerts"] if kind == "zone"}
        res = {"persons": persons, "ppe_dets": self._ppe_dets, "hot_zones": hot, "fps": self.fps}
        draw(frame, res, zones, self.kc)
        res["started"], res["ended"] = self._record(frame, t, started, ended)
        return res

    # ------------------------------------------------------------------ sự kiện
    def _record(self, frame, t, started, ended):
        new, closed = [], []
        jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes() if started else None
        for kind, (tid, detail) in started:
            ev = self.store.start(kind, detail, tid, self.source, t, jpg) if self.store else \
                {"id": None, "type": kind, "detail": detail, "track_id": tid, "start_s": round(t, 2)}
            self.open[(kind, (tid, detail))] = ev["id"]
            new.append(ev)
            print(f"[{t:7.1f}s] BAT DAU {kind:4s} #{tid} {detail}")
        for kind, key, t1, t2 in ended:
            eid = self.open.pop((kind, key), None)
            ev = self.store.end(eid, t1, t2) if self.store and eid else \
                {"id": eid, "type": kind, "detail": key[1], "track_id": key[0], "duration_s": round(t2 - t1, 2)}
            closed.append(ev)
            print(f"[{t:7.1f}s] KET THUC {kind:4s} #{key[0]} {key[1]} ({t2 - t1:.1f}s)")
        return new, closed

    def close_all(self, t):
        ended = [(kind, k, t1, t2) for kind in KINDS for k, t1, t2 in self.deb[kind].close_all()]
        return self._record(None, t, [], ended)[1]

    def active(self, persons):
        return [{"id": p["id"], "type": kind, "detail": d} for p in persons for kind, d in p["alerts"]]


def person_summary(p):
    """Gọn cho API: không gửi keypoint."""
    return {"id": p["id"], "box": [round(v) for v in p["box"]], "alerts": p["alerts"],
            "ppe": sorted({s[0] for s in p["slots"].values()})}

