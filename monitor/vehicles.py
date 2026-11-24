"""Model 2: phát hiện phương tiện / máy móc công trường + luật "người ở gần phương tiện".

Tạm thời dùng model COCO (car, truck, bus, motorcycle) cho tới khi có model train riêng (máy xúc, xe ben, xe lu, ...);
khi đó chỉ cần đổi `vehicle.weights` và để `vehicle.classes: null` (lấy mọi lớp của model).
"""
from ultralytics import YOLO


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


def near_vehicle(pt, vdets, margin=0.3):
    """Tên lớp phương tiện mà điểm chân pt nằm trong box (nới thêm margin × cạnh box), None nếu không gần xe nào.
    Hạn chế: người lái trong cabin cũng bị tính là "gần" (điểm chân nằm trong box xe)."""
    best = None
    for cls, conf, (x1, y1, x2, y2) in vdets:
        dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
        if x1 - dx <= pt[0] <= x2 + dx and y1 - dy <= pt[1] <= y2 + dy and (best is None or conf > best[1]):
            best = (cls, conf)
    return best[0] if best else None
