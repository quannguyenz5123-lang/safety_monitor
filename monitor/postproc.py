"""Hậu xử lý chống box trùng cho model PPE (chép từ ppe-detect `src/postproc.py`, commit 6f6e7a8; cặp lớp trái nghĩa
lấy theo TÊN lớp thay vì id cố định, nên dùng được cho mọi checkpoint PPE).

YOLO26 / RT-DETR mặc định KHÔNG chạy NMS (head end-to-end) -> lọt box trùng cùng lớp (box ngón tay trong box bàn tay,
2 box no_hi_vis lồng nhau) và 2 lớp trái nghĩa trên cùng vật (glove + no_glove trên 1 bàn tay). Ba bước:
1. NMS theo lớp, IoU >= iou (0.5).
2. Box cùng lớp nằm >= nest (0.8) diện tích trong box conf cao hơn -> bỏ.
3. Lớp trái nghĩa: IoU >= pair_iou (0.5) hoặc box nhỏ nằm >= nest trong box kia -> giữ box conf cao hơn.
Đo ở ppe-detect (test v2, conf 0.25): box trùng 60 -> 2, P 0.846 -> 0.875, F1 0.795 -> 0.804.
"""
import numpy as np
import torch
import torchvision


def _inter(box, i, js):
    a, b = box[i], box[js]
    w = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    return w * h


def _area(b):
    return np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)


def class_nms(cls, conf, box, iou=0.5):
    if len(cls) < 2 or iou <= 0:
        return np.arange(len(cls))
    keep = torchvision.ops.batched_nms(torch.from_numpy(np.ascontiguousarray(box)).float(),
                                       torch.from_numpy(np.ascontiguousarray(conf)).float(),
                                       torch.from_numpy(np.ascontiguousarray(cls)).long(), iou).numpy()
    return np.sort(keep)


def _greedy(cls, conf, box, same, thr, pair_iou=0.0, opp=None):
    """Duyệt theo conf giảm dần; box i bị bỏ nếu chồng box j đã giữ (cùng lớp: same=True; lớp trái nghĩa: same=False)."""
    if len(cls) < 2:
        return np.arange(len(cls))
    opp = opp or {}
    area = _area(box)
    kept = []
    for i in np.argsort(-conf, kind="stable"):
        if kept:
            ks = np.array(kept)
            m = cls[ks] == cls[i] if same else np.isin(cls[ks], opp.get(int(cls[i]), []))
            if m.any():
                js = ks[m]
                it = _inter(box, i, js)
                hit = it >= thr * np.maximum(np.minimum(area[i], area[js]), 1e-9)
                if pair_iou > 0:
                    hit |= it / np.maximum(area[i] + area[js] - it, 1e-9) >= pair_iou
                if hit.any():
                    continue
        kept.append(i)
    return np.sort(np.array(kept, int))


def opposites(names, items):
    """names: {id: tên}, items: {mục: (lớp có, các lớp không, ...)} -> {id: [id các lớp loại trừ nhau với nó]}.
    Đầu: hard_hat / other_hat / bare_head loại trừ lẫn nhau từng đôi."""
    ids = {n: i for i, n in names.items()}
    opp = {}
    for pos, neg, *_ in items.values():
        g = [ids[c] for c in (pos, *neg) if c in ids]
        for i in g:
            opp[i] = [j for j in g if j != i]
    return opp


def postprocess(cls, conf, box, opp=None, iou=0.5, nest=0.8, pair_iou=0.5):
    """-> chỉ số giữ lại (tăng dần). iou / nest / pair_iou = 0 để tắt từng bước."""
    cls = np.asarray(cls).astype(int)
    conf = np.asarray(conf, np.float32)
    box = np.asarray(box, np.float32).reshape(-1, 4)
    idx = np.arange(len(cls))
    steps = ((class_nms, {"iou": iou}),
             (lambda c, f, b, thr: _greedy(c, f, b, True, thr) if thr > 0 else np.arange(len(c)), {"thr": nest}),
             (lambda c, f, b, thr, pi: _greedy(c, f, b, False, thr, pi, opp) if opp else np.arange(len(c)),
              {"thr": nest, "pi": pair_iou}))
    for fn, kw in steps:
        if len(idx) < 2:
            break
        idx = idx[fn(cls[idx], conf[idx], box[idx], **kw)]
    return idx
