"""Model PPE (8 lớp từ repo ppe_detect) + gán box PPE cho từng người theo keypoint pose.

Bộ phận -> keypoint COCO-17:  mũ ~ mũi/mắt/tai (0-4), áo ~ vai/hông (5, 6, 11, 12),
găng ~ cổ tay (9, 10), giày ~ cổ chân (15, 16).
Box PPE được gán cho người có keypoint của bộ phận nằm trong box (box nới thêm MARGIN). Mũ/áo: mỗi người 1 box;
găng/giày: mỗi keypoint (trái/phải) 1 box. Box conf cao gán trước; chỗ đã có box thì box sau bị bỏ (không đẩy sang người khác).
"""
import numpy as np
from ultralytics import YOLO

from .postproc import opposites, postprocess

# mục -> (lớp có, lớp không, bộ phận)
ITEMS = {
    "helmet": ("helmet", "no_helmet", "head"),
    "hi_vis": ("hi_vis", "no_hi_vis", "body"),
    "glove": ("glove", "no_glove", "hands"),
    "shoe": ("shoe", "no_shoe", "feet"),
}
PART_KPTS = {"head": [0, 1, 2, 3, 4], "body": [5, 6, 11, 12], "hands": [9, 10], "feet": [15, 16]}
PAIRED = {"hands", "feet"}
MARGIN = {"head": 0.15, "body": 0.15, "hands": 0.5, "feet": 0.5}   # cổ tay/cổ chân nằm ở mép box găng/giày
CLASS_PART = {c: part for pos, neg, part in ITEMS.values() for c in (pos, neg)}
LEGACY = {"vest": "hi_vis", "no_vest": "no_hi_vis"}                # checkpoint cũ trước khi đổi tên


class PPEDetector:
    def __init__(self, weights, imgsz=640, conf=0.35, postproc=True):
        self.weights = weights
        self.model = YOLO(weights)
        self.names = {i: LEGACY.get(n, n) for i, n in self.model.names.items()}
        self.classes = set(self.names.values())
        self.imgsz, self.conf = imgsz, conf
        self.postproc = postproc            # chống box trùng (monitor/postproc.py)
        self.opp = opposites(self.names, ITEMS)

    def __call__(self, frame):
        """-> list (tên_lớp, conf, [x1, y1, x2, y2])."""
        b = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0].boxes
        if b is None or len(b) == 0:
            return []
        cls, cf, xy = b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy()
        if self.postproc:
            k = postprocess(cls, cf, xy, self.opp)
            cls, cf, xy = cls[k], cf[k], xy[k]
        return [(self.names[int(c)], float(f), x) for c, f, x in zip(cls, cf, xy.tolist())]


def anchors(person, part, kpt_conf):
    """-> list (chỉ_số_kpt, xy) của bộ phận. Mũ/áo không thấy keypoint nào thì ước lượng từ box người (chỉ số -1)."""
    k = person["kpts"]
    out = [(i, k[i, :2]) for i in PART_KPTS[part] if k[i, 2] >= kpt_conf]
    if not out and part in ("head", "body"):
        x1, y1, x2, y2 = person["box"]
        out = [(-1, np.array([(x1 + x2) / 2, y1 + (0.1 if part == "head" else 0.4) * (y2 - y1)]))]
    return out


def _inside(xy, box, m):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * m, (y2 - y1) * m
    return (xy[:, 0] >= x1 - dx) & (xy[:, 0] <= x2 + dx) & (xy[:, 1] >= y1 - dy) & (xy[:, 1] <= y2 + dy)


LIMB_KPTS = {9: "hands", 10: "hands", 15: "feet", 16: "feet"}   # cổ tay / cổ chân


def limb_filter(persons, dets, kpt_conf, reach=1.5):
    """Bỏ box tay (glove/no_glove) mà keypoint chi gần nhất là CỔ CHÂN, và box giày mà keypoint gần nhất là CỔ TAY
    (model hay nhầm bàn chân trần thành no_glove). Theo hướng pose-guided của Xiong & Tang (2021): PPE chỉ hợp lệ
    ở đúng bộ phận cơ thể. Không có cổ tay/cổ chân nào trong `reach` x đường chéo box thì giữ nguyên (không đủ căn cứ)."""
    kp = [(p["kpts"][i, :2], part) for p in persons for i, part in LIMB_KPTS.items() if p["kpts"][i, 2] >= kpt_conf]
    if not kp:
        return dets
    xy = np.array([q for q, _ in kp])
    out = []
    for cls, conf, box in dets:
        part = CLASS_PART.get(cls)
        if part in PAIRED:
            c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            d = np.linalg.norm(xy - c, axis=1)
            j = int(d.argmin())
            if d[j] <= reach * (np.hypot(box[2] - box[0], box[3] - box[1]) + 1e-6) and kp[j][1] != part:
                continue
        out.append((cls, conf, box))
    return out


def assign(persons, dets, kpt_conf):
    """dets: list (lớp, conf, xyxy). -> {person_id: {chỗ: (lớp, conf, xyxy)}}, chỗ = 'head' | 'body' | chỉ số kpt."""
    out = {p["id"]: {} for p in persons}
    anc = {(p["id"], part): anchors(p, part, kpt_conf) for p in persons for part in PART_KPTS}
    for cls, conf, box in sorted(dets, key=lambda d: -d[1]):
        part = CLASS_PART.get(cls)
        if part is None:
            continue
        c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        diag = np.hypot(box[2] - box[0], box[3] - box[1]) + 1e-6
        best = None  # (điểm càng nhỏ càng tốt, person_id, chỗ)
        for p in persons:
            pts = anc[(p["id"], part)]
            if not pts:
                continue
            xy = np.array([q for _, q in pts])
            ins = _inside(xy, box, MARGIN[part])
            if not ins.any():
                continue
            if part in PAIRED:
                for (ki, q), ok in zip(pts, ins):
                    d = np.linalg.norm(q - c) / diag
                    if ok and (best is None or d < best[0]):
                        best = (d, p["id"], ki)
            else:
                score = np.linalg.norm(xy.mean(0) - c) / diag - ins.mean()  # gần tâm + nhiều kpt trong box
                if best is None or score < best[0]:
                    best = (score, p["id"], part)
        if best and best[2] not in out[best[1]]:
            out[best[1]][best[2]] = (cls, conf, box)
    return out


def item_state(item, slots, person, kpt_conf, model_classes):
    """'ok' | 'missing' | None (không biết: không thấy bộ phận / model không chắc).
    Model không có lớp âm (sơ đồ nhãn chỉ dương) -> thấy bộ phận mà không có box dương = missing."""
    pos, neg, part = ITEMS[item]
    got = {s[0] for s in slots.values() if CLASS_PART.get(s[0]) == part}
    if neg in got:
        return "missing"
    if pos in got:
        return "ok"
    if neg not in model_classes and any(i >= 0 for i, _ in anchors(person, part, kpt_conf)):
        return "missing"
    return None


class LabelSmoother:
    """Làm mượt nhãn PPE theo thời gian cho từng (ID người, chỗ) – chỗ = 'head' | 'body' | kpt cổ tay/cổ chân.
    Mỗi frame chấm độc lập nên ca khó (vd tay nắm sát camera, conf ~0,5) nhãn lật glove <-> no_glove liên tục. Giữ
    (t, lớp, conf) trong `window` giây gần nhất, hiển thị lớp có tổng conf lớn nhất (bỏ phiếu có trọng số trên
    track, kiểu temporal voting của detect-trên-video). Box giữ của frame hiện tại; frame không có box thì không vẽ."""

    def __init__(self, window=1.0):
        self.window = window
        self.hist = {}            # (tid, chỗ) -> list (t, lớp, conf)

    def __call__(self, t, persons):
        if self.window <= 0:
            return
        for p in persons:
            out = {}
            for slot, (cls, conf, box) in p["slots"].items():
                h = self.hist.setdefault((p["id"], slot), [])
                h.append((t, cls, conf))
                h[:] = [e for e in h if t - e[0] <= self.window]
                score = {}
                for _, c, f in h:
                    score[c] = score.get(c, 0.0) + f
                best = max(score, key=score.get)
                n = sum(1 for e in h if e[1] == best)
                out[slot] = (best, score[best] / n, box)       # conf = TB conf của lớp thắng trong cửa sổ
            p["slots"] = out
        for k in [k for k, h in self.hist.items() if not h or t - h[-1][0] > self.window]:
            del self.hist[k]

    def reset(self):
        self.hist = {}
