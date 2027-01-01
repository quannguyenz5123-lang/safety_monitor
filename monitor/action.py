"""Té ngã / nằm từ chuỗi keypoint bằng model – chép từ ppe_detect src/action.py (commit 8f7669a, bỏ phần chỉ dùng để train).

Model: models/fall_down.joblib = runs/_action/2026-12-23_151724_down_fallomni (ngưỡng 0,9, xác nhận 0,5 s).
Đừng sửa logic ở đây: số trong báo cáo đo bằng đúng code này. Cần scikit-learn.
"""
from collections import deque

import numpy as np

CLASSES = ("upright", "sit", "lie", "fall")
FPS = 10.0
WINDOW = 15
KP_CONF = 0.3
N_RAW = 34 + 17 + 1 + 3 + 1
N_GEO = 16
L_SH, R_SH, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 5, 6, 11, 12, 13, 14, 15, 16


def n_feat(feats="geo"):
    return N_GEO if feats == "geo" else N_RAW


def frame_entry(kp, kc, box):
    """(kp [17,2], kc [17], box [4]) cua 1 nguoi o 1 frame -> tuple numpy gon de luu lich su."""
    return (np.asarray(kp, np.float32), np.asarray(kc, np.float32), np.asarray(box, np.float32))


def _mid(kp, ok, ids):
    m = ok[ids]
    return kp[ids][m].mean(0) if m.any() else None


def _tilt(a, b):
    """Goc doan a->b so voi phuong dung, chia 90 (0 dung, 1 ngang); None neu thieu."""
    if a is None or b is None:
        return None
    dx, dy = b - a
    return float(np.arctan2(abs(dx), abs(dy)) / (np.pi / 2)) if abs(dx) + abs(dy) > 1 else None


def _angle(a, b, c):
    """Goc tai b (a-b-c), chia 180; None neu thieu."""
    if a is None or b is None or c is None:
        return None
    u, v = a - b, c - b
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.arccos(np.clip(u @ v / n, -1, 1)) / np.pi) if n > 1 else None


GEO_HSCALE = np.array([i in (6, 7, 8, 10, 11) for i in range(N_GEO)])  # cot chia cao lon nhat cua so (hmax)


def _geo(e, prev, hmax):
    out, miss = geo_unit(e, prev)
    s = GEO_HSCALE & ~miss
    out[s] /= hmax
    return out


def geo_unit(e, prev):
    """Dac trung hinh hoc 1 frame voi hmax = 1 + mat na o thieu (-1, khong chia). _geo = chia cac cot GEO_HSCALE cho
    hmax; scripts/train_action.py dung ham nay de tinh 1 lan / frame thay vi 1 lan / frame / cua so."""
    kp, kc, b = e
    ok = kc >= KP_CONF
    pt = [kp[i] if ok[i] else None for i in range(17)]
    sh, hp = _mid(kp, ok, [L_SH, R_SH]), _mid(kp, ok, [L_HIP, R_HIP])
    leg = _mid(kp, ok, [L_ANK, R_ANK])
    leg = _mid(kp, ok, [L_KNE, R_KNE]) if leg is None else leg
    h = max(b[3] - b[1], 1.0)
    vals = [_tilt(sh, hp), _tilt(hp, leg), _tilt(pt[L_HIP], pt[L_KNE]), _tilt(pt[R_HIP], pt[R_KNE]),
            _angle(pt[L_HIP], pt[L_KNE], pt[L_ANK]), _angle(pt[R_HIP], pt[R_KNE], pt[R_ANK]),
            (hp[1] - sh[1]) if sh is not None and hp is not None else None,
            (leg[1] - hp[1]) if hp is not None and leg is not None else None]
    out = np.zeros(N_GEO, np.float32)
    miss = np.zeros(N_GEO, bool)
    for i, v in enumerate(vals):
        out[i] = -1.0 if v is None else v
        miss[i] = v is None
    out[8] = h
    out[9] = (b[2] - b[0]) / h
    if prev is not None:
        pkp, pkc, pb = prev
        php = _mid(pkp, pkc >= KP_CONF, [L_HIP, R_HIP])
        out[10] = (hp[1] - php[1]) if hp is not None and php is not None else 0.0
        out[11] = ((b[1] + b[3]) - (pb[1] + pb[3])) / 2
    out[12] = sh is not None and hp is not None
    out[13] = leg is not None
    out[14] = ok[[L_HIP, L_KNE, R_HIP, R_KNE]].sum() / 4
    out[15] = 1.0
    return out, miss


def _raw(e, lc, hmax):
    kp, kc, b = e
    w, h = max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    ok = kc >= KP_CONF
    out = np.zeros(N_RAW, np.float32)
    out[:34] = (((kp - [cx, cy]) / h) * ok[:, None]).reshape(-1)
    out[34:51] = ok
    out[51] = w / h
    out[52:55] = ((cx - lc[0]) / hmax, (cy - lc[1]) / hmax, h / hmax)
    out[55] = 1.0
    return out


def window_features(seq, feats="geo"):
    """seq: list do dai <= WINDOW (cu -> moi), moi phan tu frame_entry(...) hoac None (frame khong thay nguoi).
    -> vecto WINDOW x n_feat. Frame cuoi phai co nguoi."""
    seq = list(seq)[-WINDOW:]
    seq = [None] * (WINDOW - len(seq)) + seq
    hs = [e[2][3] - e[2][1] for e in seq if e is not None]
    hmax = max(max(hs), 1.0) if hs else 1.0
    last = seq[-1]
    lc = ((last[2][0] + last[2][2]) / 2, (last[2][1] + last[2][3]) / 2) if last is not None else (0.0, 0.0)
    out = np.zeros((WINDOW, n_feat(feats)), np.float32)
    prev = None
    for t, e in enumerate(seq):
        if e is not None:
            out[t] = _geo(e, prev, hmax) if feats == "geo" else _raw(e, lc, hmax)
        prev = e if e is not None else prev
    return out.reshape(-1)


def resample(times, entries, fps=FPS):
    """Chuoi (t giay, entry|None) khong deu -> chuoi deu fps (lay frame gan nhat truoc moi moc, None neu > 1/fps cu)."""
    if not times:
        return [], []
    grid = np.arange(times[0], times[-1] + 1e-6, 1.0 / fps)
    out, j = [], 0
    for g in grid:
        while j + 1 < len(times) and times[j + 1] <= g + 1e-6:
            j += 1
        out.append(entries[j] if g - times[j] <= 1.0 / fps + 1e-6 else None)
    return list(grid), out


class ActionClassifier:
    """Model sklearn + lich su keypoint theo track cho realtime. meta: feats, fall_thr, classes, ..."""

    def __init__(self, model, meta=None):
        self.model, self.meta = model, meta or {}
        self.feats = self.meta.get("feats", "geo")
        self.fall_thr = float(self.meta.get("fall_thr", 0.5))
        self.last_only = str(self.meta.get("kind", "")).startswith(("frame", "tinyframe"))  # model chi xem frame cuoi
        self.hist = {}  # track id -> deque((t, entry))

    @classmethod
    def load(cls, path):
        import joblib
        d = joblib.load(path)
        return cls(d["model"], d.get("meta"))

    def save(self, path):
        import joblib
        joblib.dump({"model": self.model, "meta": self.meta}, path)

    def proba(self, windows):
        """windows: list cua so (list entry) -> mang [N, len(CLASSES)] theo thu tu CLASSES."""
        P = np.zeros((len(windows), len(CLASSES)))
        if windows:
            X = np.stack([window_features(w, self.feats) for w in windows])
            p = self.model.predict_proba(X[:, -n_feat(self.feats):] if self.last_only else X)
            P[:, np.asarray(self.model.classes_)] = p
        return P

    def reset(self):
        self.hist = {}

    def update(self, t, people):
        """people: list dict (id, kp, kc, box) cua frame luc t (giay). -> {id: {lop: xac suat}}. Track chua du
        WINDOW/2 frame lich su -> khong tra (chua du can cu)."""
        ids, wins = [], []
        for q in people:
            if q["id"] < 0:
                continue
            h = self.hist.setdefault(q["id"], deque())
            h.append((t, frame_entry(q["kp"], q["kc"], q["box"])))
            while h and t - h[0][0] > (WINDOW + 2) / FPS:
                h.popleft()
            if len(h) < WINDOW // 2:
                continue
            ts, es = zip(*h)
            _, seq = resample(list(ts), list(es))
            ids.append(q["id"])
            wins.append(seq)
        seen = {q["id"] for q in people}
        for k in [k for k, h in self.hist.items() if k not in seen and t - h[-1][0] > 5]:
            del self.hist[k]
        P = self.proba(wins)
        return {i: dict(zip(CLASSES, map(float, p))) for i, p in zip(ids, P)}


LEGS = [13, 14, 15, 16]  # COCO: goi, co chan


class DownDetector:
    """Nga / nam theo nguoi bang model (fall_down.py): p_down = p(fall) + p(lie) >= down_thr; bao khi >= 80 % mau trong
    confirm_s giay gan nhat vuot nguong (xac nhan sau nga, Rougier 2011). Goi model toi da `hz` lan / s cho MOI nguoi
    cung luc (1 lan goi sklearn ~5 ms, theo lo ~40 us / nguoi). Frame khong thay goi / co chan nao (conf > 0.5) khong tinh
    la nga (nguoi dung gan camera bi cat ngang hong -> box ngan, model tuong nam; CAUCAFall bat 46/50 giu nguyen, nham 6 -> 3)."""

    def __init__(self, path, hz=FPS):
        self.clf = ActionClassifier.load(path)
        m = self.clf.meta
        self.path, self.thr = str(path), float(m.get("down_thr", 0.9))
        self.confirm = float(m.get("confirm_s", 1.0))
        self.dt = 1.0 / hz
        try:  # quet thu vien 1 lan (threadpool_limits() moi lan goi ton ~70 ms)
            from threadpoolctl import ThreadpoolController
            self._ctl = ThreadpoolController()
        except ImportError:
            self._ctl = None
        self.reset()

    def reset(self):
        self.clf.reset()
        self.flags, self.p, self.t_last = {}, {}, None

    def update(self, t, people):
        """people: list dict (id, kp, kc, box) -> {id: (down: bool, p_down)}. Track chua du lich su -> khong co."""
        if self.t_last is None or t - self.t_last >= self.dt - 1e-6 or t < self.t_last:
            self.t_last = t
            if self._ctl is not None:  # 1 luong, khong tranh CPU voi pipeline
                with self._ctl.limit(limits=1):
                    P = self.clf.update(t, people)
            else:
                P = self.clf.update(t, people)
            self.p = {i: d["fall"] + d["lie"] for i, d in P.items()}
            legs = {q["id"]: bool((np.asarray(q["kc"])[LEGS] > 0.5).any()) for q in people}
            for i, p in self.p.items():
                h = self.flags.setdefault(i, deque())
                h.append((t, p >= self.thr and legs.get(i, False)))  # khong thay goi/co chan -> khong ket luan
                while h and t - h[0][0] > self.confirm + 1e-6:
                    h.popleft()
            for i in [i for i in self.flags if i not in self.clf.hist]:
                del self.flags[i]
        out = {}
        for i, p in self.p.items():
            h = self.flags.get(i)
            if not h:
                continue
            span = h[-1][0] - h[0][0]
            ok = span >= self.confirm * 0.8 - 1e-6 and sum(f for _, f in h) >= 0.8 * len(h)
            out[i] = (bool(ok), float(p))
        return out
