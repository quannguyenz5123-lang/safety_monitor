"""Luật cảnh báo "giống bản đo" (rules.mode: measured): cùng luật với ppe_detect `infer.py --pose`, là luật đã dùng để ra
số báo nhầm trong báo cáo (analysis/ladder mức D). Chép từ ppe_detect commit 8f7669a:
- assign, violations     src/person.py      box PPE thuộc người có box chứa >= 50% diện tích nó; có lớp âm = vi phạm
- Relinker               PersonMonitor._relink   nối lại ID khi ByteTrack mất dấu <= 1,5 s
- is_fallen              src/person.py      luật góc, chỉ dùng khi model té ngã chưa đủ lịch sử / không có file model
- VoteRules              src/pipeline/rules.py   >= 5 trong 10 frame ĐÃ XỬ LÝ gần nhất, 1 sự kiện / người / bộ phận
Sửa logic ở đây thì số trong báo cáo không còn đúng cho dashboard."""
from collections import deque

import numpy as np

from .ppe import ITEMS

TRACK_CONF, TRACKER = 0.1, "bytetrack.yaml"    # conf thấp cho ByteTrack ghép vòng 2, lọc pose.conf sau
PERSON_CONF = 0.4                              # pose.conf: null -> giá trị này (chế độ measured)
L_SH, R_SH, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 5, 6, 11, 12, 13, 14, 15, 16


def assign(boxes, persons, thr=0.5):
    """boxes [N,4] -> chỉ số người chứa box nhiều nhất (>= thr diện tích box), -1 nếu không ai."""
    out = np.full(len(boxes), -1, int)
    if len(boxes) == 0 or len(persons) == 0:
        return out
    lt = np.maximum(boxes[:, None, :2], persons[None, :, :2])
    rb = np.minimum(boxes[:, None, 2:], persons[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    a = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-9)
    ioa = wh[..., 0] * wh[..., 1] / a[:, None]
    j = ioa.argmax(1)
    ok = ioa[np.arange(len(boxes)), j] >= thr
    out[ok] = j[ok]
    return out


def violations(persons, dets, required):
    """-> {id: {mục: det vi phạm conf cao nhất | None}}. Có box lớp âm là vi phạm, kể cả khi có cả box lớp dương."""
    out = {p["id"]: dict.fromkeys(required) for p in persons}
    a = assign(np.array([d[2] for d in dets], np.float32).reshape(-1, 4),
               np.array([p["box"] for p in persons], np.float32).reshape(-1, 4))
    for j, d in zip(a, dets):
        for it in required if j >= 0 else ():
            cur = out[persons[j]["id"]]
            if d[0] in ITEMS[it][1] and (cur[it] is None or d[1] > cur[it][1]):
                cur[it] = d
    return out


class Relinker:
    """ByteTrack hay mất dấu đúng lúc người ngã rồi trả ID mới / không trả ID. Người như vậy mà xuất hiện gần chỗ một người
    vừa mất (<= max_gap s, tâm cách <= 0,75 x cạnh lớn nhất của 2 box) -> dùng lại ID cũ; không nối được -> ID tạm >= 100000."""

    def __init__(self):
        self.alias, self.last, self.next = {}, {}, 100000

    def __call__(self, persons, ids, t, max_gap=1.5):
        """persons [N,5] xyxy + conf, ids [N] (-1 = tracker không trả ID) -> mảng ID ổn định."""
        out = np.full(len(ids), -1)
        used = set()
        known = [p for p in range(len(ids)) if ids[p] >= 0 and int(ids[p]) in self.alias]
        rest = [p for p in np.argsort(-persons[:, 4]) if p not in known] if len(persons) else []
        for p in known + rest:
            tid = int(ids[p])
            if tid >= 0 and tid in self.alias and self.alias[tid] not in used:
                out[p] = self.alias[tid]
            else:
                b = persons[p, :4]
                c, s = (b[:2] + b[2:]) / 2, max(b[2] - b[0], b[3] - b[1])
                best, bd = None, None
                for sid, (lt, lb) in self.last.items():
                    if sid in used or t - lt > max_gap or t - lt <= 0:
                        continue
                    d = np.hypot(*((lb[:2] + lb[2:]) / 2 - c))
                    if d <= 0.75 * max(s, lb[2] - lb[0], lb[3] - lb[1]) and (bd is None or d < bd):
                        best, bd = sid, d
                if best is None:
                    best = tid if tid >= 0 else self.next
                    self.next += tid < 0
                out[p] = best
                if tid >= 0:
                    self.alias[tid] = best
            used.add(int(out[p]))
            self.last[int(out[p])] = (t, persons[p, :4].copy())
        for sid in [k for k, (lt, _) in self.last.items() if t - lt > 10]:
            del self.last[sid]
        return out


def is_fallen(box, kp, kc, W, H, fall_angle=45.0, fall_ratio=1.3):
    """Thân (vai -> hông) VÀ chân (hông -> cổ chân, thiếu thì gối) đều nghiêng > fall_angle độ. Gần như không có keypoint:
    box rộng > cao x fall_ratio và không chạm mép ảnh."""
    def mid(ids):
        ok = kc[ids] > 0.5
        return kp[ids][ok].mean(0) if ok.any() else None

    def tilt(a, b):
        dx, dy = b - a
        return float(np.degrees(np.arctan2(abs(dx), abs(dy)))) if abs(dx) + abs(dy) > 1 else None

    sh, hp = mid([L_SH, R_SH]), mid([L_HIP, R_HIP])
    if sh is not None and hp is not None:
        leg_end = mid([L_ANK, R_ANK])
        leg_end = mid([L_KNE, R_KNE]) if leg_end is None else leg_end
        t_body = tilt(sh, hp)
        t_leg = tilt(hp, leg_end) if leg_end is not None else None
        return t_body is not None and t_leg is not None and min(t_body, t_leg) > fall_angle
    if (kc > 0.5).sum() >= 3:
        return False
    w, h = box[2] - box[0], box[3] - box[1]
    inside = box[0] > 2 and box[1] > 2 and box[2] < W - 2 and box[3] < H - 2
    return bool(inside and w > h * fall_ratio)


class VoteRules:
    """ViolationRules của ppe_detect với giao diện của rules.Debouncer. Bật khi >= min_frames trong window lần xem gần nhất
    là vi phạm; mỗi key chỉ bật 1 lần cho tới khi không thấy key quá max_gap frame.
    reopen_s > 0 (bản đo không có): đã báo mà sau đó người đó vẫn được thấy nhưng không vi phạm liên tục reopen_s giây thì
    kết thúc sự kiện, vi phạm lại -> báo lại. Camera chạy liên tục cần, không thì một người chỉ được báo đúng 1 lần.
    vote_fps > 0: chỉ bỏ phiếu tối đa chừng đó lần / giây. Bản đo đọc video ở 15 FPS nên 10 frame = 0,67 s; camera 30 FPS mà
    đếm mọi frame thì cửa sổ chỉ còn 0,33 s."""

    def __init__(self, min_frames=5, window=10, max_gap=30, reopen_s=0.0, vote_fps=0.0):
        self.min_frames, self.window, self.max_gap, self.reopen_s = min_frames, window, max_gap, reopen_s
        self.dt, self.next_t = 1 / vote_fps if vote_fps else 0.0, 0.0
        self.st, self.n = {}, 0      # key -> {"hist", "seen", "on", "last_hit"}

    def update(self, t, obs):
        """obs: {key: True / False / None}; None = thấy người nhưng frame này không chạy PPE (không thêm phiếu, giữ sự kiện)."""
        if self.dt:
            if t < self.next_t - 2 * self.dt or t > self.next_t + self.dt:    # đổi nguồn (t về 0) / chạy chậm hơn vote_fps
                self.next_t = t
            if t + 1e-6 < self.next_t:
                return [], []
            self.next_t += self.dt
        self.n += 1
        started, ended = [], []
        for key, hit in obs.items():
            s = self.st.get(key)
            if hit is None:
                if s:
                    s["seen"] = self.n
                continue
            if s is None:
                s = self.st[key] = {"hist": deque(maxlen=self.window), "seen": 0, "on": None, "last_hit": t}
            s["hist"].append(bool(hit))
            s["seen"] = self.n
            if hit:
                s["last_hit"] = t
            if s["on"] is None:
                if sum(s["hist"]) >= self.min_frames:
                    s["on"] = t
                    started.append(key)
            elif self.reopen_s and t - s["last_hit"] >= self.reopen_s:
                ended.append((key, s["on"], s["last_hit"]))
                s["on"] = None
        for key in [k for k, s in self.st.items() if self.n - s["seen"] > self.max_gap]:
            s = self.st.pop(key)
            if s["on"] is not None:
                ended.append((key, s["on"], s["last_hit"]))
        return started, ended

    def is_on(self, key):
        """Đang vi phạm: đã báo và còn frame vi phạm trong cửa sổ."""
        s = self.st.get(key)
        return s is not None and s["on"] is not None and any(s["hist"])

    def is_pending(self, key, t):
        s = self.st.get(key)
        return s is not None and s["on"] is None and bool(s["hist"]) and s["hist"][-1] and s["last_hit"] == t

    def close_all(self):
        out = [(k, s["on"], s["last_hit"]) for k, s in self.st.items() if s["on"] is not None]
        self.st.clear()
        return out
