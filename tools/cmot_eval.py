"""CMOT (Construction Multi-Object Tracking, Yan et al. 2024, CC BY-NC 4.0) -> video demo + chấm cảnh báo thiếu mũ.

CMOT: 100 video công trường, nhãn MOTChallenge `annotations/CMOT-<train|val|test>/<video>/gt.txt`
(frame, ID, x, y, w, h, conf, class, visibility); lớp người: 1 = people-helmet, 2 = people-no-helmet (box cả người).
Tải: https://github.com/XZ-YAN/CMOT-Dataset (link Alibaba Cloud Drive). Giải nén vào một thư mục rồi trỏ --cmot vào đó;
script tự tìm ảnh/video của từng sequence (thư mục ảnh trùng tên, có thể có img1/, hoặc file <tên>.mp4/.avi/...).

  python tools/cmot_eval.py list   --cmot D:/datasets/CMOT                       # xem sequence tìm được
  python tools/cmot_eval.py videos --cmot D:/datasets/CMOT --subset test --draw_gt   # -> data/clips/cmot/*.mp4
  python tools/cmot_eval.py eval   --cmot D:/datasets/CMOT --subset test         # -> data/cmot_eval/<thời_gian>/
  python tools/cmot_eval.py eval   --cmot ... --names <video1> <video2> --max_frames 300 --save_video   # thử nhanh

Chấm theo NGƯỜI (đúng cách hệ thống báo động), không theo box:
  - Ghép người dự đoán <-> người GT mỗi frame theo IoU (tham lam, >= --iou); track dự đoán thuộc về track GT
    được ghép nhiều frame nhất.
  - Người vi phạm (GT) = track có >= --min_s giây mang nhãn people-no-helmet (và cao >= --min_h px nếu đặt).
    Track có ít frame không mũ hơn / quá nhỏ = "bỏ qua": cảnh báo vào họ không tính đúng cũng không tính sai.
  - Mỗi cảnh báo no_helmet (sau bộ lọc nhấp nháy của hệ thống) là: TP (người vi phạm, lần đầu), duplicate
    (người vi phạm đã được báo – do đổi ID), FP (người đội mũ / không ghép được ai), ignored.
  - P = TP / (TP + FP), R = TP / số người vi phạm, F1; P_strict tính cả duplicate là FP.
    Độ trễ = lúc báo - frame đầu tiên người đó không mũ.
  - Thêm chỉ số theo frame: với cặp đã ghép, "đang báo no_helmet" so với nhãn GT của frame đó.
"""
import argparse
import configparser
import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
HELMET, NO_HELMET = 1, 2


# ---------------------------------------------------------------- dữ liệu CMOT
def load_gt(path):
    """-> {frame: [(gid, [x1, y1, x2, y2], cls, vis)]}, chỉ lớp người (1, 2)."""
    out = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = [v.strip() for v in line.split(",")]
        if len(f) < 8 or not f[0]:
            continue
        cls = int(float(f[7]))
        if cls not in (HELMET, NO_HELMET):
            continue
        fr, gid = int(float(f[0])), int(float(f[1]))
        x, y, w, h = map(float, f[2:6])
        vis = float(f[8]) if len(f) > 8 and f[8] else 1.0
        out[fr].append((gid, [x, y, x + w, y + h], cls, vis))
    return dict(out)


def _num(p):
    m = re.findall(r"\d+", p.stem)
    return int(m[-1]) if m else None


def _image_dir(d):
    for c in (d / "img1", d / "images", d):
        if c.is_dir() and any(p.suffix.lower() in IMG_EXT for p in c.iterdir()):
            return c
    return None


class Sequence:
    def __init__(self, name, subset, gt_path, media, fps):
        self.name, self.subset, self.gt_path, self.media, self.fps = name, subset, gt_path, media, fps

    def frames(self):
        """-> (số frame, ảnh BGR), số frame tính từ 1 như gt.txt. Ảnh: số trong tên file (đánh từ 0 thì +1);
        video: thứ tự + 1."""
        if self.media.is_dir():
            files = sorted((p for p in self.media.iterdir() if p.suffix.lower() in IMG_EXT),
                           key=lambda p: (_num(p) is None, _num(p) or 0, p.name))
            nums = [_num(p) for p in files]
            if None in nums or len(set(nums)) != len(nums):
                nums = list(range(1, len(files) + 1))
            off = 1 if min(nums) == 0 else 0
            for n, p in zip(nums, files):
                img = cv2.imread(str(p))
                if img is not None:
                    yield n + off, img
        else:
            cap = cv2.VideoCapture(str(self.media))
            i = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                i += 1
                yield i, img
            cap.release()


def _seq_fps(gt_dir, media, default):
    for ini in (gt_dir / "seqinfo.ini", (media if media.is_dir() else media.parent) / "seqinfo.ini",
                (media.parent / "seqinfo.ini") if media.is_dir() else None):
        if ini and ini.exists():
            cp = configparser.ConfigParser()
            cp.read(ini)
            for sec in cp.sections():
                if cp.has_option(sec, "frameRate"):
                    return float(cp.get(sec, "frameRate")), "seqinfo.ini"
    if media.is_file():
        f = cv2.VideoCapture(str(media)).get(cv2.CAP_PROP_FPS)
        if f and 1 <= f <= 120:
            return f, "video"
    return default, "default"


def find_sequences(root, subset="test", names=None, default_fps=25.0):
    root = Path(root)
    pat = "CMOT-*/*/gt.txt" if subset == "all" else f"CMOT-{subset}/*/gt.txt"
    gts = sorted(root.rglob(pat))
    if not gts:
        raise SystemExit(f"Không thấy {pat} dưới {root} (đúng thư mục giải nén CMOT chưa?)")
    dirs, vids = defaultdict(list), defaultdict(list)
    for p in root.rglob("*"):
        if p.is_dir():
            dirs[p.name].append(p)
        elif p.suffix.lower() in VID_EXT:
            vids[p.stem].append(p)
    seqs, missing = [], []
    for gt in gts:
        name = gt.parent.name
        if names and name not in names:
            continue
        media = _image_dir(gt.parent)
        for d in dirs.get(name, []):
            if media is None and d != gt.parent:
                media = _image_dir(d)
        if media is None and vids.get(name):
            media = vids[name][0]
        if media is None:
            missing.append(name)
            continue
        fps, src = _seq_fps(gt.parent, media, default_fps)
        s = Sequence(name, gt.parent.parent.name.replace("CMOT-", ""), gt, media, fps)
        s.fps_src = src
        seqs.append(s)
    if missing:
        print(f"[warn] {len(missing)} sequence có gt.txt nhưng không thấy ảnh/video: {', '.join(missing[:8])}"
              f"{' ...' if len(missing) > 8 else ''}")
    if any(s.fps_src == "default" for s in seqs):
        print(f"[warn] Không rõ fps của vài sequence -> dùng --fps {default_fps} (bảng fps có trong README của CMOT)")
    return seqs


# ---------------------------------------------------------------- ghép + chấm
def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def greedy_match(gt_boxes, pred_boxes, thr):
    if not gt_boxes or not pred_boxes:
        return []
    m = iou_matrix(gt_boxes, pred_boxes)
    pairs, used_g, used_p = [], set(), set()
    for gi, pi in zip(*np.unravel_index(np.argsort(-m, axis=None), m.shape)):
        if m[gi, pi] < thr:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        pairs.append((int(gi), int(pi)))
    return pairs


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def safe_div(a, b):
    return a / b if b else 0.0


def score_sequence(gt, pairs_count, alerts, fps, min_s, min_h):
    """gt: {frame: [...]}; pairs_count: {pid: Counter(gid)}; alerts: [(pid, frame, t)]."""
    neg_frames, heights = defaultdict(list), defaultdict(list)
    for fr, rows in gt.items():
        for gid, b, cls, _ in rows:
            heights[gid].append(b[3] - b[1])
            if cls == NO_HELMET:
                neg_frames[gid].append(fr)
    need = max(1, math.ceil(min_s * fps))
    small = {g for g, hs in heights.items() if min_h and float(np.median(hs)) < min_h}
    violators = {g for g, fs in neg_frames.items() if len(fs) >= need and g not in small}
    ignored = (set(neg_frames) - violators) | small
    compliant = set(heights) - violators - ignored
    owner = {pid: c.most_common(1)[0][0] for pid, c in pairs_count.items() if c}
    hit, rows = {}, []
    for pid, fr, t in sorted(alerts, key=lambda a: a[1]):
        g = owner.get(pid)
        if g is None:
            out, lat = "fp_unmatched", None
        elif g in violators:
            if g in hit:
                out, lat = "duplicate", None
            else:
                lat = round((fr - min(neg_frames[g])) / fps, 2)
                out = "tp"
                hit[g] = lat
        elif g in ignored:
            out, lat = "ignored", None
        else:
            out, lat = "fp_compliant", None
        rows.append({"pred_id": pid, "gt_id": g, "frame": fr, "t_s": round(t, 2), "outcome": out, "latency_s": lat})
    c = Counter(r["outcome"] for r in rows)
    res = {"gt_people": len(heights), "violators": len(violators), "compliant": len(compliant),
           "ignored_people": len(ignored), "alerts": len(rows), "tp": c["tp"],
           "fp": c["fp_compliant"] + c["fp_unmatched"], "fp_compliant": c["fp_compliant"],
           "fp_unmatched": c["fp_unmatched"], "duplicate": c["duplicate"], "ignored": c["ignored"],
           "fn": len(violators) - len(hit), "latencies": list(hit.values()),
           "missed_ids": sorted(violators - set(hit))}
    return res, rows


def summarize(tot, frame_c, lat):
    p = safe_div(tot["tp"], tot["tp"] + tot["fp"])
    r = safe_div(tot["tp"], tot["violators"])
    ps = safe_div(tot["tp"], tot["tp"] + tot["fp"] + tot["duplicate"])
    fp_, fr_ = safe_div(frame_c["tp"], frame_c["tp"] + frame_c["fp"]), safe_div(frame_c["tp"], frame_c["tp"] + frame_c["fn"])
    return {"person_precision": round(p, 4), "person_recall": round(r, 4), "person_f1": round(f1(p, r), 4),
            "person_precision_strict": round(ps, 4), "person_f1_strict": round(f1(ps, r), 4),
            "latency_s_median": round(float(np.median(lat)), 2) if lat else None,
            "latency_s_mean": round(float(np.mean(lat)), 2) if lat else None,
            "frame_precision": round(fp_, 4), "frame_recall": round(fr_, 4), "frame_f1": round(f1(fp_, fr_), 4)}


def draw_gt(img, rows):
    for gid, b, cls, _ in rows:
        col = (0, 200, 0) if cls == HELMET else (0, 0, 255)
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)
        cv2.putText(img, f"GT{gid}", (x1, y2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


# ---------------------------------------------------------------- lệnh
def cmd_list(args):
    seqs = find_sequences(args.cmot, args.subset, args.names, args.fps)
    print(f"{len(seqs)} sequence:")
    for s in seqs:
        gt = load_gt(s.gt_path)
        ids = Counter(cls for rows in gt.values() for _, _, cls, _ in rows)
        print(f"  {s.subset:5s} {s.name:24s} fps {s.fps:5.1f} ({s.fps_src:11s}) {len(gt):5d} frame có người  "
              f"box helmet {ids[HELMET]:6d} / no_helmet {ids[NO_HELMET]:6d}  <- {s.media}")


def cmd_videos(args):
    out = Path(args.out) if args.out else ROOT / "data" / "clips" / "cmot"
    out.mkdir(parents=True, exist_ok=True)
    for s in find_sequences(args.cmot, args.subset, args.names, args.fps):
        gt = load_gt(s.gt_path) if args.draw_gt else {}
        dst = out / f"{s.name}{'_gt' if args.draw_gt else ''}.mp4"
        writer, n = None, 0
        for fr, img in s.frames():
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), s.fps, (w, h))
            if args.draw_gt:
                draw_gt(img, gt.get(fr, []))
            writer.write(img)
            n += 1
            if args.max_frames and n >= args.max_frames:
                break
        if writer:
            writer.release()
            print(f"{dst}  ({n} frame, {s.fps:g} fps)")


def cmd_eval(args):
    from monitor.config import load_config
    from monitor.core import Engine

    cfg = load_config(args.config)
    if args.ppe:
        cfg["ppe"]["weights"] = args.ppe
    if args.imgsz:
        cfg["pose"]["imgsz"] = cfg["ppe"]["imgsz"] = args.imgsz
    cfg["ppe"]["required"] = ["helmet"]          # CMOT chỉ có nhãn mũ
    cfg["features"]["ppe"] = True                 # chấm cảnh báo thiếu mũ -> luôn bật PPE (kéo theo pose)
    cfg["features"]["vehicle"] = False            # không cần model xe khi chấm mũ
    seqs = find_sequences(args.cmot, args.subset, args.names, args.fps)
    out = ROOT / "data" / "cmot_eval" / (datetime.now().strftime("%Y-%m-%d_%H%M%S") + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)

    keys = ["gt_people", "violators", "compliant", "ignored_people", "alerts", "tp", "fp", "fp_compliant",
            "fp_unmatched", "duplicate", "ignored", "fn"]
    tot, frame_tot, lat_all, per_video, all_alerts = Counter(), Counter(), [], [], []
    t_all = time.time()
    for k, s in enumerate(seqs, 1):
        gt = load_gt(s.gt_path)
        eng, writer, last = None, None, 0
        pairs_count, alerts, frame_c = defaultdict(Counter), [], Counter()
        n, t0 = 0, time.time()
        for fr, img in s.frames():
            last = fr
            if eng is None:
                h, w = img.shape[:2]
                eng = Engine(cfg, (w, h), zones=[], store=None, source=s.name)
                if args.save_video:
                    writer = cv2.VideoWriter(str(out / f"{s.name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), s.fps, (w, h))
            t = (fr - 1) / s.fps
            res = eng.step(img, t)
            persons = res["persons"]
            for ev in res["started"]:
                if ev["type"] == "ppe" and ev["detail"] == "no_helmet":
                    alerts.append((ev["track_id"], fr, t))
            rows = gt.get(fr, [])
            for gi, pi in greedy_match([r[1] for r in rows], [p["box"] for p in persons], args.iou):
                gid, cls = rows[gi][0], rows[gi][2]
                pairs_count[persons[pi]["id"]][gid] += 1
                on = ("ppe", "no_helmet") in persons[pi]["alerts"]
                neg = cls == NO_HELMET
                frame_c["tp" if on and neg else "fp" if on else "fn" if neg else "tn"] += 1
            if writer:
                draw_gt(img, rows)
                writer.write(img)
            n += 1
            if args.max_frames and n >= args.max_frames:
                break
        if eng is None:
            print(f"[warn] {s.name}: không đọc được frame nào")
            continue
        if args.max_frames:  # chỉ chấm phần đã chạy
            gt = {f: r for f, r in gt.items() if f <= last}
        if writer:
            writer.release()
        res, rows = score_sequence(gt, pairs_count, alerts, s.fps, args.min_s, args.min_h)
        el = time.time() - t0
        for r in rows:
            all_alerts.append({"video": s.name, **r})
        tot.update({k2: res[k2] for k2 in keys})
        frame_tot.update(frame_c)
        lat_all += res["latencies"]
        summ = summarize(res, frame_c, res["latencies"])
        per_video.append({"video": s.name, "subset": s.subset, "frames": n, "fps_src": s.fps,
                          "proc_fps": round(n / max(el, 1e-6), 1), **{k2: res[k2] for k2 in keys},
                          **summ, "missed_gt_ids": " ".join(map(str, res["missed_ids"]))})
        print(f"[{k}/{len(seqs)}] {s.name}: {n} frame, {n / max(el, 1e-6):.1f} FPS | vi phạm {res['violators']}, "
              f"TP {res['tp']} FP {res['fp']} dup {res['duplicate']} FN {res['fn']} | F1 {summ['person_f1']:.3f}")

    overall = summarize(tot, frame_tot, lat_all)
    summary = {"time": datetime.now().isoformat(timespec="seconds"), "cmot": str(args.cmot), "subset": args.subset,
               "sequences": len(per_video), "frames": sum(v["frames"] for v in per_video),
               "elapsed_s": round(time.time() - t_all, 1),
               "settings": {"iou": args.iou, "min_s": args.min_s, "min_h": args.min_h, "max_frames": args.max_frames,
                            "pose": cfg["pose"], "ppe": cfg["ppe"], "rules_ppe": cfg["rules"]["ppe"]},
               "counts": dict(tot), "frame_counts": dict(frame_tot), **overall}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, rows in (("per_video.csv", per_video), ("alerts.csv", all_alerts)):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            if rows:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(f"\nTổng {len(per_video)} video: người vi phạm {tot['violators']}, cảnh báo {tot['alerts']} "
          f"(TP {tot['tp']}, FP {tot['fp']}, trùng {tot['duplicate']}, bỏ qua {tot['ignored']}), bỏ sót {tot['fn']}")
    print(f"Theo người: P {overall['person_precision']:.3f}  R {overall['person_recall']:.3f}  "
          f"F1 {overall['person_f1']:.3f}  (F1 tính cả trùng là sai: {overall['person_f1_strict']:.3f})")
    print(f"Độ trễ báo (trung vị): {overall['latency_s_median']} s | Theo frame: P {overall['frame_precision']:.3f} "
          f"R {overall['frame_recall']:.3f} F1 {overall['frame_f1']:.3f}")
    print(f"Kết quả: {out}")


def main():
    for st in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt khi output bị chuyển hướng
        st.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--cmot", required=True, help="thư mục đã giải nén CMOT")
        p.add_argument("--subset", default="test", choices=["train", "val", "test", "all"])
        p.add_argument("--names", nargs="+", help="chỉ các video này")
        p.add_argument("--fps", type=float, default=25.0, help="fps khi không đọc được từ seqinfo.ini / video")
        p.add_argument("--max_frames", type=int, help="chỉ N frame đầu mỗi video (thử nhanh)")

    common(sub.add_parser("list", help="liệt kê sequence tìm được"))
    p = sub.add_parser("videos", help="ghép frame thành .mp4 (demo dashboard)")
    common(p)
    p.add_argument("--out", help="mặc định data/clips/cmot")
    p.add_argument("--draw_gt", action="store_true", help="vẽ box GT (xanh = có mũ, đỏ = không mũ)")
    p = sub.add_parser("eval", help="chạy hệ thống + chấm cảnh báo thiếu mũ theo người")
    common(p)
    p.add_argument("--config", help="yaml ghi đè configs/default.yaml")
    p.add_argument("--ppe", help="model PPE khác (.pt/.onnx)")
    p.add_argument("--imgsz", type=int, help="imgsz cho cả pose lẫn PPE (video CMOT tới 2460 px, người nhỏ: thử 960/1280)")
    p.add_argument("--iou", type=float, default=0.4, help="IoU tối thiểu ghép người dự đoán với GT")
    p.add_argument("--min_s", type=float, default=1.0, help="người vi phạm GT phải không mũ ít nhất bấy nhiêu giây")
    p.add_argument("--min_h", type=float, default=0, help="bỏ qua người GT có chiều cao trung vị < N px (0 = giữ hết)")
    p.add_argument("--save_video", action="store_true", help="ghi video đã vẽ (dự đoán + GT) vào thư mục kết quả")
    p.add_argument("--tag", help="hậu tố tên thư mục kết quả")
    args = ap.parse_args()
    {"list": cmd_list, "videos": cmd_videos, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
