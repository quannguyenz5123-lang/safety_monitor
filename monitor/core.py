"""Engine: frame -> phát hiện người + ByteTrack (ID; có pose thì thêm 17 keypoint) -> model PPE -> gán PPE theo
keypoint -> luật (thiếu PPE, vùng cấm, té ngã) -> vẽ -> sự kiện (SQLite + ảnh). Dùng chung cho run.py và dashboard.
Phần nào chạy do `features` trong config quyết định (mặc định chỉ vùng cấm)."""
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .config import model_path, prefer_engine, resolve
from .draw import LABEL, PPE_COLORS, _label, draw
from .events import EventStore
from .measured import PERSON_CONF, TRACK_CONF, TRACKER, Relinker, VoteRules, is_fallen, violations
from .ppe import CLASS_PART, ITEMS, PPE9, LabelSmoother, PPEDetector, assign, has_head, item_state, limb_filter
from .rules import Debouncer, foot_point, is_lying
from .vehicles import IDLE_SUFFIX, VehicleDetector, VehicleTracker, is_driver, near_vehicle

from .posture import seated as is_seated   # tư thế ngồi từ keypoint (session pose): True / False / None
from .zones import draw_zones, zone_of

KINDS = ("ppe", "zone", "fall", "vehicle")


class Engine:
    def __init__(self, cfg, frame_size, zones=None, store: EventStore = None, source=""):
        pc, qc = cfg["pose"], cfg["ppe"]
        self.pc, self.qc, self.kc = dict(pc), dict(qc), pc["kpt_conf"]
        self.vc = dict(cfg.get("vehicle", {}))
        self.veh, self._veh_dets, self._vtracks, self._drv = None, [], [], {}
        vr = cfg["rules"].get("vehicle", {})
        self.vtrack = VehicleTracker(move_on=vr.get("move_on", 0.12), move_off=vr.get("move_off", 0.06))
        self.veh_margin = cfg["rules"].get("vehicle", {}).get("margin", 0.3)
        self.veh_min_h = cfg["rules"].get("vehicle", {}).get("min_h", 0.0)   # tỉ lệ chiều cao khung
        self.measured = cfg["rules"].get("mode", "measured") == "measured"   # luật giống bản đo (monitor/measured.py)
        self.mc = dict(cfg["rules"].get("measured", {}))
        self.tracker = str(resolve(pc["tracker"]))
        self.relink, self.down = Relinker(), None
        self.ppe_every = max(1, int(qc.get("every", 1)))
        self.lock = threading.Lock()
        self.pose = self.ppe = self._pose_kind = None
        self.feat = {"pose": False, "ppe": False, "fall": False, "vehicle": False}
        self.required, self._ppe_dets = [], []
        f = cfg.get("features", {})
        self.configure(features={k: bool(f.get(k, k != "vehicle")) for k in self.feat})
        self.fall_cfg = {k: cfg["rules"]["fall"][k] for k in ("torso_deg", "aspect")}
        self.deb = {k: Debouncer(**cfg["rules"].get(k, {})) for k in KINDS}
        if self.measured:
            vote = {k: self.mc[k] for k in ("min_frames", "window", "max_gap", "reopen_s", "vote_fps") if k in self.mc}
            # té ngã: bỏ phiếu mọi frame như infer.py (DownDetector đã tự lấy mẫu 10 lần / giây và xác nhận 0,5 s)
            self.deb.update({"ppe": VoteRules(**vote), "fall": VoteRules(**{**vote, "vote_fps": 0})})
        self.zones = zones or []      # list đa giác pixel; gán list mới để đổi vùng (an toàn giữa các thread)
        self.zone_tol = cfg["rules"]["zone"].get("tol", 0.02)   # dung sai mép vùng, tỉ lệ chiều cao khung
        self.w, self.h = frame_size
        self.store, self.source = store, source
        self.open = {}                # (kind, key) -> (event_id, t_start)
        self.seen_ids = set()
        self.smooth = LabelSmoother(float(qc.get("smooth_s", 1.0)), float(qc.get("smooth_body_s", 2.0)),
                                    float(qc.get("smooth_margin", 1.5)), float(qc.get("hold_s", 3.0)))
        self.fps = self.latency_ms = 0.0
        self._prev, self._n = None, 0

    def configure(self, features=None, ppe_weights=None, ppe_conf=None, ppe_imgsz=None, ppe_runtime=None, person_conf=None,
                  required=None, vehicle_conf=None):
        """Đổi cài đặt khi đang chạy (dashboard gọi từ thread khác).
        Chuẩn bị bản sao config và nạp model mới hoàn tất rồi mới commit vào self -> nếu nạp lỗi, cấu hình cũ vẫn nguyên vẹn.
        Sự kiện của phần bị tắt tự đóng sau exit_s."""
        with self.lock:
            feat = {**self.feat, **{k: bool(v) for k, v in (features or {}).items() if k in self.feat}}
            feat["pose"] = feat["pose"] or feat["ppe"] or feat["fall"]   # PPE / té ngã cần keypoint
            kind = "pose" if feat["pose"] else "detector"

            pc = dict(self.pc)
            qc = dict(self.qc)
            vc = dict(self.vc)

            if person_conf is not None:
                pc["conf"] = float(person_conf)
            if ppe_conf is not None:
                qc["conf"] = float(ppe_conf)
            if ppe_imgsz:
                qc["imgsz"] = int(ppe_imgsz)
            if ppe_weights:
                qc["weights"] = ppe_weights
            if ppe_runtime:
                qc["runtime"] = ppe_runtime
            if required is not None:
                qc["required"] = list(required)
            if vehicle_conf is not None:
                vc["conf"] = float(vehicle_conf)

            veh = self.veh
            if feat["vehicle"] and veh is None:
                w, cls, sz = model_path(vc.get("weights", "yolo11n.pt")), vc.get("classes"), vc.get("imgsz", 640)
                if not resolve(w).exists() and vc.get("fallback_weights"):   # chưa có models/vehicle.pt
                    w, cls, sz = model_path(vc["fallback_weights"]), vc.get("fallback_classes"), 640
                    print(f"[warn] Chưa có {vc.get('weights')} -> tạm dùng {w} (COCO)")
                veh = VehicleDetector(prefer_engine(w), cls, sz, vc.get("conf", 0.35))

            pose = self.pose
            if kind != self._pose_kind:   # model mới -> tracker mới, ID bắt đầu lại
                pose = YOLO(prefer_engine(model_path(pc["weights"] if kind == "pose" else pc.get("detector", "yolo11n.pt"))),
                            task="pose" if kind == "pose" else "detect")

            down = self.down
            if feat["fall"] and self.measured and down is None:
                down = self._load_down()

            ppe = self.ppe
            if feat["ppe"] and qc.get("weights"):
                path = model_path(qc["weights"], required=True)
                rt = "trt" if path.endswith(".engine") else qc.get("runtime", "gpu")
                if rt in ("gpu", "gpu_fp16") and not torch.cuda.is_available():   # máy không có GPU
                    rt = "cpu"
                if ppe is None or ppe.weights != path or ppe.runtime != rt:
                    ppe = PPEDetector(path, qc["imgsz"], qc["conf"], qc.get("postproc", True), rt)

            # Toàn bộ model đã nạp thành công -> mới cập nhật tham số và commit atomic vào self
            if veh:
                veh.conf = vc.get("conf", 0.35)
            if ppe:
                ppe.conf, ppe.imgsz = qc["conf"], qc["imgsz"]

            req = []
            for it in qc.get("required", []):
                if it in ITEMS and ppe and ITEMS[it][0] in ppe.classes:
                    req.append(it)
                elif ppe:
                    print(f"[warn] Bỏ mục PPE '{it}': model không có lớp {ITEMS.get(it, ('?',))[0]}")

            if pose is not self.pose:           # ID đếm lại từ 1
                self.relink = Relinker()
            self.pc, self.qc, self.vc = pc, qc, vc
            self.pose, self._pose_kind, self.ppe, self.required, self.feat = pose, kind, ppe, req, feat
            self.veh, self.down = veh, down
            if not feat["vehicle"]:
                self._veh_dets, self._vtracks = [], []
            if not feat["ppe"]:
                self._ppe_dets = []

    def _load_down(self):
        path = resolve(self.mc.get("fall_model", "models/fall_down.joblib"))
        try:
            from .action import DownDetector
            return DownDetector(path)
        except Exception as e:      # thiếu file / scikit-learn / khác phiên bản: vẫn chạy, nhưng không còn là luật đã đo
            print(f"[warn] Không nạp được model té ngã {path} ({e}) -> dùng luật góc thân")
            return None

    def _person_conf(self):
        """pose.conf để trống -> theo chế độ luật: 0,4 (giống bản đo) hoặc 0,25."""
        c = self.pc.get("conf")
        return c if c is not None else PERSON_CONF if self.measured and self._pose_kind == "pose" else 0.25

    def settings(self):
        """Cài đặt hiện tại cho dashboard."""
        return {"features": dict(self.feat), "ppe_weights": self.qc.get("weights"), "ppe_conf": self.qc["conf"],
                "ppe_imgsz": self.qc["imgsz"], "ppe_runtime": self.ppe.runtime if self.ppe else self.qc.get("runtime", "gpu"),
                "vehicle_conf": self.vc.get("conf", 0.35),
                "vehicle_model": str(self.vc.get("weights", "")), "vehicle_classes": self.vc.get("classes"),
                "ppe_classes": sorted(self.ppe.classes) if self.ppe else PPE9,
                "rules_mode": "measured" if self.measured else "classic", "person_conf": self._person_conf(),
                "required": list(self.qc.get("required", [])),
                "items": [it for it, (pos, _, _) in ITEMS.items() if self.ppe and pos in self.ppe.classes]
                if self.ppe else list(ITEMS)}

    # ------------------------------------------------------------------ suy luận
    def _persons(self, frame, pose, t):
        conf = self._person_conf()
        meas = self.measured and pose.task == "pose"     # không đọc self._pose_kind: có thể vừa đổi giữa frame
        r = pose.track(frame, persist=True, tracker=TRACKER if meas else self.tracker, imgsz=self.pc["imgsz"],
                       conf=min(TRACK_CONF, conf) if meas else conf, classes=[0], verbose=False)[0]
        b = r.boxes
        if meas:
            if b is None or len(b) == 0:
                box, ids, kpts = np.zeros((0, 5)), np.zeros(0, int), np.zeros((0, 17, 3))
            else:
                box = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], 1)
                ids = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(b), -1)
                kpts = r.keypoints.data.cpu().numpy()
                k = box[:, 4] >= conf
                box, ids, kpts = box[k], ids[k], kpts[k]
            return [{"id": int(i), "box": x[:4].tolist(), "conf": float(x[4]), "kpts": q}
                    for i, x, q in zip(self.relink(box, ids, t), box, kpts)]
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
        pose, ppe, feat, required = self.pose, self.ppe, self.feat, self.required   # cài đặt có thể đổi giữa chừng
        ppe = ppe if feat["ppe"] else None
        veh = self.veh if feat["vehicle"] else None
        persons = self._persons(frame, pose, t)
        ppe_ran = bool(ppe) and self._n % self.ppe_every == 0
        if ppe_ran:
            self._ppe_dets = ppe(frame)
        if veh and self._n % self.ppe_every == 0:   # model 2 chạy cùng nhịp với PPE
            self._veh_dets = veh(frame)
            self._vtracks = self.vtrack.update(t, self._veh_dets)
        vdets = self._veh_dets if veh else []
        vtracks = self._vtracks if veh else []
        self._n += 1
        dets = limb_filter(persons, self._ppe_dets, self.kc) if ppe and self.qc.get("limb_filter", True) \
            else (self._ppe_dets if ppe else [])
        slots = assign(persons, dets, self.kc) if ppe else {}

        for p in persons:
            p["slots"] = slots.get(p["id"], {})
        if ppe:
            self.smooth(t, persons, self.kc)
        zones = self.zones
        obs = {k: {} for k in KINDS}
        if self.measured:
            self._measured_obs(t, persons, self._ppe_dets if ppe else None, ppe_ran, required, feat["fall"], obs)
        if len(self._drv) > 2000:               # phiếu người lái của track cũ
            self._drv.clear()
        for p in persons:
            tid = p["id"]
            self.seen_ids.add(tid)
            p["foot"] = foot_point(p, self.kc)
            big = (p["box"][3] - p["box"][1]) >= self.pc["max_box_h"] * self.h
            real = {k: v for k, v in p["slots"].items() if k not in p.get("held", ())}
            for it in (required if ppe and not self.measured and has_head(p, self.kc) else []):
                key = (tid, "no_" + it)
                st = item_state(it, real, p, self.kc, ppe.classes)
                if st is not None:
                    obs["ppe"][key] = st == "missing"
                elif self.deb["ppe"].is_on(key) and item_state(it, p["slots"], p, self.kc, ppe.classes) == "missing":
                    obs["ppe"][key] = True      # box giữ (bị che) chỉ duy trì cảnh báo đang bật, không mở cảnh báo mới
            z = None if big else zone_of(zones, p["foot"], self.zone_tol * self.h)
            for zi in range(len(zones)):
                obs["zone"][(tid, f"Z{zi + 1}")] = z == zi
            if veh:
                sit = is_seated(p["kpts"], self.kc)
                drives = set()
                for tr in vtracks:               # bỏ phiếu theo track: đa số 10 frame gần nhất là người lái xe này
                    v = self._drv.setdefault((tid, tr["id"]), deque(maxlen=10))
                    v.append(is_driver(p["box"], p["foot"], tr["box"], seated=sit))
                    if 2 * sum(v) > len(v):
                        drives.add(tr["id"])
                p["driver"] = bool(drives)
                near = near_vehicle(p["foot"], vtracks, self.veh_margin, skip=drives,
                                    min_h=self.veh_min_h * self.h)
                hit = None if near is None else near["cls"] + ("" if near["moving"] else IDLE_SUFFIX)
                for cls in {tr["cls"] for tr in vtracks}:      # xe đang chạy -> đỏ; đứng yên -> mức nhẹ (~idle)
                    for d in (cls, cls + IDLE_SUFFIX):
                        obs["vehicle"][(tid, d)] = hit == d
            ly = None if big or self.measured or not feat["fall"] else is_lying(p, self.kc, **self.fall_cfg)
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
        # lọc theo pose (Xiong & Tang 2021): chỉ vẽ box PPE gán được vào bộ phận của một người -> bỏ box rác trên
        # nền (chăn, khăn, quần áo...). ppe.show_unassigned: true để xem mọi box của model (debug).
        # Box không gán được nhưng conf >= ppe.unassigned_conf vẫn vẽ (vd chỉ thấy cánh tay sát camera, pose không ra
        # người); chỉ để hiển thị, không tạo cảnh báo.
        if self.qc.get("show_unassigned", False):
            shown = dets
        else:
            shown = [d for p in persons for d in p["slots"].values()]
            uc = self.qc.get("unassigned_conf", 0.7)
            ids = {id(d[2]) for d in shown}       # assign() tạo tuple mới, box giữ nguyên object
            shown += [d for d in dets if id(d[2]) not in ids and d[1] >= uc]
        held = {id(p["slots"][k][2]) for p in persons for k in p.get("held", ())}
        res = {"held": held, "persons": persons, "ppe_dets": shown if ppe else [], "vehicles": vdets, "vtracks": vtracks, "hot_zones": hot, "fps": self.fps}
        clean = frame.copy() if started else None      # ảnh sự kiện vẽ trên frame sạch (chỉ người vi phạm)
        draw(frame, res, zones, self.kc)
        res["started"], res["ended"] = self._record(clean, t, started, ended, persons)
        return res

    def _measured_obs(self, t, persons, dets, ppe_ran, required, fall, obs):
        """Quan sát PPE / té ngã theo luật của bản đo. Dùng box thô của model (đã chống trùng), không dùng nhãn làm mượt:
        làm mượt, gán theo keypoint chỉ còn để vẽ."""
        if dets is not None:
            for tid, items in violations(persons, dets, required).items():
                for it, d in items.items():
                    obs["ppe"][(tid, "no_" + it)] = d is not None if ppe_ran else None
                    if d is not None:
                        next(p for p in persons if p["id"] == tid).setdefault("viol", {})["no_" + it] = d
        if fall:
            q = [{"id": p["id"], "kp": p["kpts"][:, :2], "kc": p["kpts"][:, 2], "box": np.asarray(p["box"])} for p in persons]
            down = self.down.update(t, q) if self.down else {}
            for p in q:
                obs["fall"][(p["id"], "fall")] = down[p["id"]][0] if p["id"] in down else \
                    bool(is_fallen(p["box"], p["kp"], p["kc"], self.w, self.h))

    # ------------------------------------------------------------------ sự kiện
    def _snapshot(self, frame, person, text, viol=None):
        """Ảnh sự kiện: frame sạch + vùng cấm + CHỈ người vi phạm (box đỏ, nhãn '#ID ...', box PPE của người đó),
        cắt quanh người (16:9, đủ rộng để thấy vùng/bối cảnh) -> biết AI vào vùng / thiếu PPE."""
        img = frame.copy()
        H, W = img.shape[:2]
        draw_zones(img, self.zones, ())
        if person is None:
            return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        slots = list(person.get("slots", {}).values())
        if viol is not None:      # bằng chứng: đúng box làm bật cảnh báo, thay box đã làm mượt của bộ phận đó
            slots = [s for s in slots if CLASS_PART.get(s[0]) != CLASS_PART.get(viol[0])] + [viol]
        for cls, conf, (a, b, c, d) in slots:
            col = PPE_COLORS.get(cls, (170, 170, 170))
            cv2.rectangle(img, (int(a), int(b)), (int(c), int(d)), col, 2)
            _label(img, f"{cls} {conf:.2f}", int(a), int(b), col, 0.45)
        x1, y1, x2, y2 = map(int, person["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        _label(img, text, x1, min(y2 + 26, H - 1), (0, 0, 255), 0.7)   # dưới box: trên đầu là nhãn mũ
        bw, bh = x2 - x1, y2 - y1
        ch = max(1.6 * bh, 3.2 * bw * 9 / 16, 300)
        cw = min(ch * 16 / 9, W)
        ch = min(cw * 9 / 16, H)
        cx = min(max((x1 + x2) / 2 - cw / 2, 0), W - cw)
        cy = min(max((y1 + y2) / 2 - ch / 2 - 0.1 * ch, 0), H - ch)
        crop = img[int(cy):int(cy + ch), int(cx):int(cx + cw)]
        if crop.shape[1] < 640:
            crop = cv2.resize(crop, (640, int(640 * crop.shape[0] / crop.shape[1])), interpolation=cv2.INTER_LINEAR)
        return cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()

    def _record(self, frame, t, started, ended, persons=()):
        new, closed = [], []
        by_id = {p["id"]: p for p in persons}
        for kind, (tid, detail) in started:
            p = by_id.get(tid)
            jpg = self._snapshot(frame, p, f"#{tid} {LABEL[kind](detail)}", (p or {}).get("viol", {}).get(detail)) \
                if frame is not None else None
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

    def reset_source(self, frame_size, source):
        """Đổi video: khung mới, tracker mới (ID đếm lại), bỏ box cũ. Vùng cấm của cảnh cũ không còn đúng -> xoá
        (chỉ trong bộ nhớ; vẽ lại trên dashboard sẽ lưu đè data/zones.json)."""
        self.w, self.h = frame_size
        self.source = source
        self.zones = []
        self.seen_ids = set()
        self.smooth.reset()
        self.relink = Relinker()
        if self.down:
            self.down.reset()
        self._ppe_dets, self._veh_dets, self._vtracks = [], [], []
        self.vtrack.reset()
        self._drv = {}
        pred = getattr(self.pose, "predictor", None)
        for tr in getattr(pred, "trackers", None) or []:
            tr.reset()

    def close_all(self, t):
        ended = [(kind, k, t1, t2) for kind in KINDS for k, t1, t2 in self.deb[kind].close_all()]
        return self._record(None, t, [], ended)[1]

    def active(self, persons):
        return [{"id": p["id"], "type": kind, "detail": d} for p in persons for kind, d in p["alerts"]]


def person_summary(p):
    """Gọn cho API: không gửi keypoint."""
    return {"id": p["id"], "box": [round(v) for v in p["box"]], "alerts": p["alerts"],
            "ppe": sorted({s[0] for s in p["slots"].values()})}
