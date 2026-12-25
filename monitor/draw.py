"""Vẽ người (box + khung xương + trạng thái), box PPE, điểm chân, thanh trạng thái. Chữ ASCII (cv2 không có dấu)."""
import cv2

from .ppe import VIOLATION
from .zones import draw_zones

RED, ORANGE, GREEN, GRAY = (0, 0, 255), (0, 165, 255), (60, 200, 60), (170, 170, 170)
PPE_COLORS = {"hard_hat": (60, 180, 60), "other_hat": (0, 190, 230), "bare_head": (40, 40, 230), "hi_vis": (170, 170, 30), "glove": (200, 120, 40), "shoe": (150, 110, 80),
              "no_helmet": (40, 40, 230), "no_hi_vis": (0, 140, 255), "no_glove": (120, 40, 220),
              "no_shoe": (60, 60, 160)}
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
LABEL = {"ppe": lambda d: "NO_HARD_HAT" if d == "no_helmet" else d.upper(), "zone": lambda d: f"IN {d}", "fall": lambda d: "FALL",
         "vehicle": lambda d: f"NEAR {d.split('~')[0].upper()}" + (" (IDLE)" if d.endswith("~idle") else "")}
VEHICLE_COLOR = (200, 80, 160)   # tím (BGR)
SHOW_PERSON = False   # box người + khung xương (pose chỉ chạy ngầm để gán PPE cho từng người); True để debug


def _label(img, text, x, y, color, scale=0.55):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(y, h + b + 2)
    x = max(0, min(x, img.shape[1] - w - 2))
    cv2.rectangle(img, (x, y - h - b - 2), (x + w + 2, y), color, -1)
    cv2.putText(img, text, (x + 1, y - b), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw(frame, res, zones, kpt_conf):
    draw_zones(frame, zones, res["hot_zones"])
    for tr in res.get("vtracks", []):         # xe đang chạy: viền dày + "chay"; đứng yên: viền mảnh
        x1, y1, x2, y2 = map(int, tr["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), VEHICLE_COLOR, 3 if tr["moving"] else 1)
        _label(frame, f"V{tr['id']} {tr['cls']} {tr['conf']:.2f}" + (" chay" if tr["moving"] else " dung"),
               x1, y1, VEHICLE_COLOR, 0.5)
    for cls, conf, (x1, y1, x2, y2) in res["ppe_dets"]:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), PPE_COLORS.get(cls, GRAY), 1)
    labels = []
    for p in res["persons"]:
        k = p["kpts"]
        x1, y1, x2, y2 = map(int, p["box"])
        serious = [1 for kind, d in p["alerts"] if not (kind == "vehicle" and d.endswith("~idle"))]  # gần xe đứng yên: nhẹ
        color = RED if serious else ORANGE if p["alerts"] or p["pending"] else GREEN
        if SHOW_PERSON:
            for a, b in SKELETON:
                if k[a, 2] >= kpt_conf and k[b, 2] >= kpt_conf:
                    cv2.line(frame, tuple(map(int, k[a, :2])), tuple(map(int, k[b, :2])), (200, 200, 200), 1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if p["alerts"] else 2)
        for slot in p["slots"].values():  # box PPE đã gán cho người này: viền dày hơn
            cls, _, (a, b, c, d) = slot
            cv2.rectangle(frame, (int(a), int(b)), (int(c), int(d)), PPE_COLORS.get(cls, GRAY), 2)
        if p["alerts"]:
            text = f"#{p['id']}" + "".join(" " + LABEL[kind](d) for kind, d in p["alerts"])
            # nhãn vi phạm dưới box PPE âm của người (vd no_hi_vis), không có thì dưới box mũ/áo, cuối cùng box người
            slots = list(p["slots"].values())
            want = {d for _, d in p["alerts"]}
            anchor = next((s[2] for s in slots if VIOLATION.get(s[0]) in want), None) or \
                next((s[2] for s in slots if s[0] in VIOLATION), None) or \
                next((s[2] for s in slots), None) or p["box"]
            labels.append((text, int(anchor[0]), min(int(anchor[3]) + 16, frame.shape[0] - 1)))
            if any(kind == "zone" for kind, _ in p["alerts"]) or SHOW_PERSON:
                cv2.circle(frame, p["foot"], 5, color, -1)
    held = res.get("held", ())
    for cls, conf, box in res["ppe_dets"]:  # tên lớp trên mọi box PPE (vẽ sau cùng để không bị che)
        txt = f"{cls} (giu)" if id(box) in held else f"{cls} {conf:.2f}"   # box giữ khi bị che (LabelSmoother)
        _label(frame, txt, int(box[0]), int(box[1]), PPE_COLORS.get(cls, GRAY), 0.4)
    for text, x, y in labels:
        _label(frame, text, x, y, RED, 0.5)
    n_alert = sum(len(p["alerts"]) for p in res["persons"])
    nv = f" | vehicles {len(res['vehicles'])}" if res.get("vehicles") else ""
    _label(frame, f"{res['fps']:.1f} FPS | people {len(res['persons'])}{nv} | alerts {n_alert}", 0, 28,
           RED if n_alert else (40, 40, 40), 0.7)
