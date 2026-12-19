"""Model 2: phát hiện phương tiện / máy móc công trường + luật "người ở gần phương tiện".

Model: models/vehicle.pt (V1_vehicle, 8 lớp: excavator, dump_truck, wheel_loader, bulldozer, drill_rig, forklift, car,
crane; classes: null = lấy mọi lớp). Chưa có file đó thì tạm dùng model COCO (vehicle.fallback_weights).

Luật (core.py):
  - Xe được theo dõi qua frame (VehicleTracker: ghép IoU) -> biết xe đang chạy / máy xúc đang quay hay đứng yên.
  - Người lái / ngồi trên xe (is_driver + posture.seated, bỏ phiếu 10 frame) không bị tính là "gần xe" của xe đó.
  - Người gần xe đang chạy = cảnh báo đỏ (detail = tên lớp); gần xe đứng yên = mức nhẹ, chỉ ghi nhận
    (detail = tên lớp + IDLE_SUFFIX).
Hạn chế: "gần" là gần trong ảnh (box xe nới margin), chưa phải mét – cần hiệu chỉnh mặt đất (homography) mới đổi ra m.
"""
from collections import deque

from ultralytics import YOLO

IDLE_SUFFIX = "~idle"   # detail sự kiện mức nhẹ: "excavator~idle"


class VehicleDetector:
    def __init__(self, weights, classes=None, imgsz=640, conf=0.35):
        self.weights = weights
        self.model = YOLO(weights)
        names = self.model.names
        keep = set(classes) if classes else set(names.values())
        self.ids = [i for i, n in names.items() if n in keep]
        self.names = names
        self.imgsz, self.conf = imgsz, conf

    def __call__(self, frame):
        """-> list (tên_lớp, conf, [x1, y1, x2, y2])."""
        b = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=self.ids, verbose=False)[0].boxes
        if b is None or len(b) == 0:
            return []
        return [(self.names[int(c)], float(cf), x) for c, cf, x in
                zip(b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy().tolist())]


def _iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0.0


class VehicleTracker:
    """Ghép box xe giữa các lần chạy model bằng IoU (xe to, đi chậm -> IoU đủ dùng, không cần ByteTrack).

    Chuyển động = độ dời tâm hoặc đổi rộng / cao của box so với ~1 s trước, chia chiều cao xe (không phụ thuộc
    khoảng cách tới camera), theo đơn vị "chiều cao xe / giây". Máy xúc quay cần -> box đổi rộng -> cũng tính là chạy.
    Trễ (hysteresis): bật "chạy" khi > move_on, tắt khi < move_off – box rung nhẹ không làm nhảy trạng thái.
    """

    def __init__(self, iou=0.3, max_age=1.5, window=1.0, move_on=0.12, move_off=0.06):
        self.iou, self.max_age, self.window, self.move_on, self.move_off = iou, max_age, window, move_on, move_off
        self.tracks, self._next = [], 1

    def reset(self):
        self.tracks, self._next = [], 1

    def update(self, t, dets):
        """dets: list (cls, conf, box) -> list track dict {id, cls, conf, box, moving, speed}."""
        pairs = sorted(((_iou(tr["box"], d[2]), i, j) for i, tr in enumerate(self.tracks) for j, d in enumerate(dets)),
                       reverse=True)
        used_t, used_d = set(), set()
        for v, i, j in pairs:
            if v < self.iou:
                break
            if i in used_t or j in used_d:
                continue
            used_t.add(i), used_d.add(j)
            self._move(self.tracks[i], t, dets[j])
        for j, d in enumerate(dets):
            if j not in used_d:
                tr = {"id": self._next, "hist": deque(), "moving": False, "speed": 0.0}
                self._next += 1
                self.tracks.append(tr)
                self._move(tr, t, d)
        self.tracks = [tr for tr in self.tracks if t - tr["t"] <= self.max_age]
        return [tr for tr in self.tracks if tr["t"] == t]

    def _move(self, tr, t, d):
        tr["cls"], tr["conf"], tr["box"], tr["t"] = d[0], d[1], list(d[2]), t
        h = tr["hist"]
        h.append((t, tr["box"]))
        while len(h) > 2 and t - h[1][0] >= self.window:   # giữ mẫu cũ nhất còn cách >= window giây
            h.popleft()
        t0, b0 = h[0]
        dt = t - t0
        if dt < 0.3:
            return
        b = tr["box"]
        hv = max(b[3] - b[1], b0[3] - b0[1], 1.0)
        dc = max(abs((b[0] + b[2]) - (b0[0] + b0[2])) / 2, abs((b[1] + b[3]) - (b0[1] + b0[3])) / 2)
        ds = max(abs((b[2] - b[0]) - (b0[2] - b0[0])), abs((b[3] - b[1]) - (b0[3] - b0[1])))
        tr["speed"] = max(dc, ds) / hv / dt
        tr["moving"] = tr["speed"] > (self.move_off if tr["moving"] else self.move_on)


def inside_frac(a, b):
    """Phần diện tích box a nằm trong box b."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w * h / area if area > 0 else 0.0


def is_driver(pbox, foot, vbox, inside=0.7, raised=0.25, seated=None):
    """Người lái / ngồi trên xe: box người nằm >= inside trong box xe VÀ điểm chân cao hơn đáy box xe > raised ×
    chiều cao xe (không đứng dưới đất) VÀ tư thế (posture.seated) không phải False. None (cabin che hông / gối) vẫn
    tính là lái; người đứng trên xe lộ chân -> False -> vẫn bị tính "gần xe"."""
    if seated is False or inside_frac(pbox, vbox) < inside:
        return False
    return foot[1] < vbox[3] - raised * (vbox[3] - vbox[1])


def near_vehicle(pt, tracks, margin=0.3, skip=(), min_h=0.0):
    """Track xe (conf cao nhất) mà điểm chân pt nằm trong box nới thêm margin × cạnh box; bỏ qua id trong skip
    (xe mà người này đang lái) và xe có box cao < min_h pixel (xe xa: model n640 recall 0,47, box nhầm gấp đôi).
    None nếu không gần xe nào."""
    best = None
    for tr in tracks:
        if tr["id"] in skip or tr["box"][3] - tr["box"][1] < min_h:
            continue
        x1, y1, x2, y2 = tr["box"]
        dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
        if x1 - dx <= pt[0] <= x2 + dx and y1 - dy <= pt[1] <= y2 + dy and (best is None or tr["conf"] > best["conf"]):
            best = tr
    return best
