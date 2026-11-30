"""Vùng cấm: đọc/ghi zones.json (toạ độ chuẩn hoá 0..1), kiểm tra điểm trong đa giác, vẽ.
Vẽ / sửa vùng: trên dashboard (dashboard/web/index.html)."""
import json
from pathlib import Path

import cv2
import numpy as np

ORANGE, RED = (0, 165, 255), (0, 0, 255)


def load_zones(path: Path, frame_size):
    """-> list đa giác (pixel). Đọc được cả bản cũ của zone-monitor (1 list đỉnh pixel)."""
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    w, h = frame_size
    if isinstance(data, list):
        return [[[int(x), int(y)] for x, y in data]] if len(data) >= 3 else []
    return [[[round(x * w), round(y * h)] for x, y in z] for z in data.get("zones", []) if len(z) >= 3]


def save_zones(path: Path, zones, frame_size):
    w, h = frame_size
    data = {"frame_size": [w, h], "zones": [[[round(x / w, 4), round(y / h, 4)] for x, y in z] for z in zones]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def zone_of(zones, pt, tol=0.0):
    """Chỉ số vùng (0..) chứa điểm pt, None nếu không thuộc vùng nào. tol (pixel): điểm nằm ngoài cạnh vùng không
    quá tol vẫn tính là trong - người bị cắt ở mép ảnh có điểm chân đúng mép ảnh, còn vùng vẽ tay thường hụt mép vài px."""
    for i, z in enumerate(zones):
        if cv2.pointPolygonTest(np.array(z, np.int32), (float(pt[0]), float(pt[1])), tol > 0) >= -tol:
            return i
    return None


def draw_zones(frame, zones, hot=()):
    """Tô mờ các vùng; hot = chỉ số vùng đang có người -> đỏ."""
    if not zones:
        return
    over = frame.copy()
    for i, z in enumerate(zones):
        cv2.fillPoly(over, [np.array(z, np.int32)], RED if i in hot else ORANGE)
    frame[:] = cv2.addWeighted(over, 0.25, frame, 0.75, 0)
    for i, z in enumerate(zones):
        col = RED if i in hot else ORANGE
        cv2.polylines(frame, [np.array(z, np.int32)], True, col, 2)
        cv2.putText(frame, f"Z{i + 1}", (z[0][0] + 6, z[0][1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
