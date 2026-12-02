"""Luật theo track ID: bật/tắt sự kiện có độ trễ (chống nhấp nháy) + hình học keypoint (điểm chân, nằm/té ngã)."""
import math
from collections import deque

import numpy as np


class Debouncer:
    """Mỗi key (vd (track_id, 'helmet')) là chuỗi quan sát đúng/sai theo thời gian.

    Bật sự kiện: điều kiện đúng lần đầu cách đây >= enter_s giây và tỉ lệ frame đúng trong enter_s giây gần nhất
    >= ratio (enter_s = 0: bật ngay frame đầu). Tắt: không có frame đúng nào trong exit_s giây (người đã sửa,
    ra khỏi vùng, hoặc mất track). Key không được quan sát ở frame (vd không thấy đầu) thì không tính đúng lẫn sai.
    clear_s (tuỳ chọn): tắt sớm khi trong clear_s giây gần nhất tỉ lệ frame đúng < 1 - ratio (vd model thấy người
    đã mặc hi_vis ở đa số frame) – không thì model nhấp nháy đúng/sai làm sự kiện giữ mãi vì exit_s bị đặt lại.
    """

    def __init__(self, enter_s=1.0, exit_s=2.0, ratio=0.6, clear_s=None, **_):
        self.enter_s, self.exit_s, self.ratio, self.clear_s = enter_s, exit_s, ratio, clear_s
        self.st = {}  # key -> {"hist", "rhist", "since", "last_hit", "on"}

    def update(self, t, obs):
        """obs: {key: True/False} ở frame này. -> (key mới bật, [(key, t_bật, t_đúng_cuối)] vừa tắt)."""
        started, ended = [], []
        for key, hit in obs.items():
            s = self.st.get(key)
            if s is None:
                if not hit:
                    continue
                s = self.st[key] = {"hist": deque(), "rhist": deque(), "since": t, "last_hit": t, "on": None}
            s["hist"].append((t, hit))
            if self.clear_s:
                s["rhist"].append((t, hit))
                while t - s["rhist"][0][0] > self.clear_s:
                    s["rhist"].popleft()
            if hit:
                s["last_hit"] = t
            while s["hist"] and t - s["hist"][0][0] > self.enter_s:
                s["hist"].popleft()
            if s["on"] is None and hit and t - s["since"] >= self.enter_s:
                if sum(h for _, h in s["hist"]) >= self.ratio * len(s["hist"]):
                    s["on"] = t
                    started.append(key)
        for key, s in list(self.st.items()):
            if t - s["last_hit"] >= self.exit_s:
                if s["on"] is not None:
                    ended.append((key, s["on"], s["last_hit"]))
                del self.st[key]
            elif self.clear_s and s["on"] is not None and key in obs:
                r = s["rhist"]
                if (len(r) >= 3 and r[-1][0] - r[0][0] >= 0.5 * self.clear_s
                        and sum(h for _, h in r) < (1 - self.ratio) * len(r)):
                    ended.append((key, s["on"], s["last_hit"]))
                    del self.st[key]
        return started, ended

    def is_on(self, key):
        s = self.st.get(key)
        return s is not None and s["on"] is not None

    def is_pending(self, key, t):
        """Đúng ở frame này nhưng chưa đủ lâu để bật."""
        s = self.st.get(key)
        return s is not None and s["on"] is None and s["last_hit"] == t

    def close_all(self):
        out = [(k, s["on"], s["last_hit"]) for k, s in self.st.items() if s["on"] is not None]
        self.st.clear()
        return out


def foot_point(person, kpt_conf):
    """Điểm chân để xét vùng cấm: trung bình cổ chân thấy được, không có thì giữa cạnh dưới box."""
    k = person["kpts"]
    vis = [i for i in (15, 16) if k[i, 2] >= kpt_conf]
    if vis:
        x, y = k[vis, :2].mean(0)
        return int(x), int(y)
    x1, _, x2, y2 = person["box"]
    return int((x1 + x2) / 2), int(y2)


def is_lying(person, kpt_conf, torso_deg=60, aspect=1.0):
    """True nếu thân nghiêng > torso_deg độ so với phương đứng VÀ khung keypoint rộng > aspect lần cao
    (điều kiện 2 để không báo nhầm người cúi nhặt đồ: chân vẫn đứng nên khung keypoint cao).
    None nếu không thấy vai hoặc hông. Hạn chế: người nằm dọc theo hướng nhìn của camera khó phát hiện."""
    k = person["kpts"]
    vis = k[:, 2] >= kpt_conf
    sh = [i for i in (5, 6) if vis[i]]
    hip = [i for i in (11, 12) if vis[i]]
    if not sh or not hip:
        return None
    dx, dy = k[sh, :2].mean(0) - k[hip, :2].mean(0)
    angle = math.degrees(math.atan2(abs(dx), abs(dy)))
    w, h = np.ptp(k[vis, :2], axis=0)
    return bool(angle > torso_deg and w > aspect * h)
