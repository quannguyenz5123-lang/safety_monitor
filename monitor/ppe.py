"""Model PPE (9 lớp ppe9 từ repo ppe_detect; checkpoint 8 lớp cũ vẫn chạy) + gán box PPE cho từng người theo keypoint pose.

Bộ phận -> keypoint COCO-17:  mũ ~ mũi/mắt/tai (0-4), áo ~ vai/hông (5, 6, 11, 12),
găng ~ cổ tay (9, 10), giày ~ cổ chân (15, 16).
Box PPE được gán cho người có keypoint của bộ phận nằm trong box (box nới thêm MARGIN). Mũ/áo: mỗi người 1 box;
găng/giày: mỗi keypoint (trái/phải) 1 box. Box conf cao gán trước; chỗ đã có box thì box sau bị bỏ (không đẩy sang người khác).
"""
import numpy as np
from ultralytics import YOLO

from .postproc import opposites, postprocess

# mục -> (lớp có, các lớp không, bộ phận). Đầu có 3 lớp: hard_hat đạt; other_hat (mũ thường / nón) và bare_head đều
# là vi phạm "no_helmet" nhưng box giữ đúng tên lớp. no_helmet là lớp của model 8 lớp cũ (không phân biệt được).
ITEMS = {
    "helmet": ("hard_hat", ("other_hat", "bare_head", "no_helmet"), "head"),
    "hi_vis": ("hi_vis", ("no_hi_vis",), "body"),
    "glove": ("glove", ("no_glove",), "hands"),
    "shoe": ("shoe", ("no_shoe",), "feet"),
}
PART_KPTS = {"head": [0, 1, 2, 3, 4], "body": [5, 6, 11, 12], "hands": [9, 10], "feet": [15, 16]}
PAIRED = {"hands", "feet"}
MARGIN = {"head": 0.15, "body": 0.15, "hands": 0.5, "feet": 0.5}   # cổ tay/cổ chân nằm ở mép box găng/giày
CLASS_PART = {c: part for pos, neg, part in ITEMS.values() for c in (pos, *neg)}
POSITIVE = {pos for pos, _, _ in ITEMS.values()}
VIOLATION = {c: "no_" + it for it, (_, neg, _) in ITEMS.items() for c in neg}   # lớp vi phạm -> mã cảnh báo
PPE9 = ["hard_hat", "other_hat", "bare_head", "hi_vis", "no_hi_vis", "glove", "no_glove", "shoe", "no_shoe"]
LEGACY = {"vest": "hi_vis", "no_vest": "no_hi_vis",                # checkpoint cũ trước khi đổi tên
          "helmet": "hard_hat"}                                         # ppe8 -> tên ppe9 (runs/v3)


class PPEDetector:
    def __init__(self, weights, imgsz=640, conf=0.35, postproc=True, runtime="gpu"):
        """runtime (file .pt): cpu (FP32) / gpu (FP32) / gpu_fp16. File .engine: TensorRT, độ chính xác cố định lúc export."""
        self.weights, self.runtime = weights, runtime
        self.model = YOLO(weights)
        trt = str(weights).endswith(".engine")
        self.kw = {} if trt else {"device": "cpu"} if runtime == "cpu" else {"half": True} if runtime == "gpu_fp16" else {}
        self.names = {i: LEGACY.get(n, n) for i, n in self.model.names.items()}
        self.classes = set(self.names.values())
        self.imgsz, self.conf = imgsz, conf
        self.postproc = postproc            # chống box trùng (monitor/postproc.py)
        self.opp = opposites(self.names, ITEMS)

    def __call__(self, frame):
        """-> list (tên_lớp, conf, [x1, y1, x2, y2])."""
        b = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False, **self.kw)[0].boxes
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
    if got & set(neg):
        return "missing"
    if pos in got:
        return "ok"
    if not set(neg) & model_classes and any(i >= 0 for i, _ in anchors(person, part, kpt_conf)):
        return "missing"
    return None


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = w * h
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def overlap_min(a, b):
    """Phần giao / diện tích box nhỏ hơn: box ngón tay nằm lọt trong box cả bàn tay -> gần 1 (IoU thì thấp)."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    m = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / m if m > 0 else 0.0


HEAD_KPTS = PART_KPTS["head"]


def has_head(person, kpt_conf):
    """Thấy ít nhất 1 keypoint mũi / mắt / tai. Pose hay nhận áo treo tường, ghế có áo là người (thấy vai / thân,
    không có mặt) -> không xét PPE cho 'người' đó."""
    return bool((person["kpts"][HEAD_KPTS, 2] >= kpt_conf).any())


class LabelSmoother:
    """Ổn định nhãn PPE theo thời gian cho từng (ID người, chỗ) – chỗ = 'head' | 'body' | kpt cổ tay/cổ chân.

    1) Bỏ phiếu: giữ (t, lớp, conf) trong cửa sổ (áo `window_body` giây, chỗ khác `window`), lớp có tổng conf lớn nhất.
    2) Hysteresis: nhãn đang hiện chỉ đổi khi lớp mới có tổng conf >= `margin` x lớp đang hiện (hai lớp ngang nhau
       thì giữ nhãn cũ, hết lật qua lại từng frame). Bỏ phiếu 2 tầng: đạt / vi phạm trước (other_hat + bare_head cộng
       phiếu chung, không bị hard_hat thắng vì chia phiếu), rồi mới chọn lớp trong nhóm thắng.
    3) Giữ khi bị che: frame không có box ở chỗ đó (vd tay đặt lên đầu, tay che mặt) mà keypoint của chỗ vẫn thấy ->
       vẽ lại box cuối, dời theo chuyển động của keypoint, tối đa `hold` giây (bám theo pose thay cho Kalman: pose vẫn
       thấy cổ tay / mặt khi detector PPE hụt). Chỗ được giữ ghi vào person['held'].
    Box giữ của frame hiện tại; nhãn đã ổn định cũng là đầu vào luật cảnh báo PPE."""

    def __init__(self, window=1.0, window_body=2.0, margin=1.5, hold=3.0, box_alpha=0.5):
        self.window, self.window_body, self.margin, self.hold = window, window_body, margin, hold
        self.box_alpha = box_alpha  # làm mượt toạ độ box: mới = a*box_frame + (1-a)*box_trước (bớt co giãn / giật)
        self.hist = {}            # (tid, chỗ) -> list (t, lớp, conf)
        self.shown = {}           # (tid, chỗ) -> lớp đang hiện
        self.last = {}            # (tid, chỗ) -> (t, lớp, conf, box, xy_neo)

    @staticmethod
    def _anchor(person, slot, kpt_conf):
        if slot in ("head", "body"):
            pts = [q for i, q in anchors(person, slot, kpt_conf) if i >= 0]
            return np.mean(pts, axis=0) if pts else None
        k = person["kpts"][slot]
        return k[:2].copy() if k[2] >= kpt_conf else None

    def _vote(self, score, cur):
        """score: {lớp: tổng conf}, cur: lớp đang hiện -> lớp thắng (chưa vượt đủ margin thì giữ bên / nhãn cũ)."""
        def win(s, c):
            b = max(s, key=s.get)
            return c if c in s and s[b] < self.margin * s[c] else b
        side = {}
        for c, f in score.items():
            side[c in POSITIVE] = side.get(c in POSITIVE, 0.0) + f
        ok = win(side, None if cur is None else cur in POSITIVE)
        return win({c: f for c, f in score.items() if (c in POSITIVE) == ok}, cur)

    def __call__(self, t, persons, kpt_conf=0.5):
        if self.window <= 0:
            return
        for p in persons:
            out, held = {}, set()
            for slot, (cls, conf, box) in p["slots"].items():
                key = (p["id"], slot)
                win = self.window_body if slot == "body" else self.window
                h = self.hist.setdefault(key, [])
                h.append((t, cls, conf))
                h[:] = [e for e in h if t - e[0] <= win]
                score = {}
                for _, c, f in h:
                    score[c] = score.get(c, 0.0) + f
                best = self._vote(score, self.shown.get(key))
                self.shown[key] = best
                n = sum(1 for e in h if e[1] == best)
                prev = self.last.get(key)
                if self.box_alpha < 1 and prev is not None and t - prev[0] <= 0.5 and iou(prev[3], box) > 0.3:
                    a = self.box_alpha
                    box = [a * q + (1 - a) * r for q, r in zip(box, prev[3])]
                out[slot] = (best, score[best] / n, box)       # conf = TB conf của lớp thắng trong cửa sổ
                self.last[key] = (t, best, out[slot][1], box, self._anchor(p, slot, kpt_conf))
            if self.hold > 0:                                   # chỗ bị che: giữ box cuối, bám theo keypoint
                for (tid, slot), (t0, cls, conf, box, a0) in self.last.items():
                    if tid != p["id"] or slot in out or t - t0 > self.hold or a0 is None:
                        continue
                    a1 = self._anchor(p, slot, kpt_conf)
                    if a1 is None:
                        continue
                    dx, dy = a1 - a0
                    nb = [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]
                    part = CLASS_PART.get(cls)
                    # 1 bàn tay / bàn chân mà pose lật trái-phải giữa các frame -> cả 2 slot giữ cùng 1 box: bỏ bản trùng
                    if any(CLASS_PART.get(o[0]) == part and overlap_min(nb, o[2]) > 0.3 for o in out.values()):
                        continue
                    out[slot] = (cls, conf, nb)
                    held.add(slot)
            p["slots"], p["held"] = out, held
        for d in (self.hist, self.shown, self.last):
            for k in [k for k in d if k not in self.last or t - self.last[k][0] > max(self.hold, self.window_body)]:
                del d[k]

    def reset(self):
        self.hist, self.shown, self.last = {}, {}, {}
