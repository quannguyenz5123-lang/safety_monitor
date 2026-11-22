"""Chạy hệ thống không cần web: cửa sổ OpenCV và/hoặc ghi video đã vẽ. Sự kiện vẫn ghi vào data/events.db.

  python run.py --source 0 --show                       # webcam, cửa sổ (q / Esc để thoát)
  python run.py --source video.mp4 --out out.mp4        # xử lý video, ghi video đã vẽ
  python run.py --source video.mp4 --max_frames 300     # thử nhanh
Vùng cấm đọc từ data/zones.json (vẽ trên dashboard: python -m dashboard.server).
"""
import argparse
import time

import cv2

from monitor.config import load_config, resolve, resolve_source
from monitor.core import Engine
from monitor.events import EventStore
from monitor.zones import load_zones


def open_source(src, cam):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if src.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"Không mở được nguồn video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    return cap, frame, fps if fps and 1 <= fps <= 120 else 30.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source")
    ap.add_argument("--config", help="file yaml ghi đè configs/default.yaml")
    ap.add_argument("--ppe", help="file model PPE (.pt / .onnx), ghi đè ppe.weights")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out", help="ghi video đã vẽ (.mp4)")
    ap.add_argument("--max_frames", type=int)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.ppe:
        cfg["ppe"]["weights"] = args.ppe
    src = resolve_source(args.source or cfg["source"])
    live = src.isdigit() or "://" in src
    cap, frame, fps = open_source(src, cfg["camera"])
    h, w = frame.shape[:2]
    store = EventStore(resolve(cfg["data"]["db"]), resolve(cfg["data"]["snapshots"]))
    eng = Engine(cfg, (w, h), load_zones(resolve(cfg["data"]["zones"]), (w, h)), store, source=src)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if args.out else None

    idx, t, t0 = 0, 0.0, time.time()
    try:
        while frame is not None:
            idx += 1
            t = time.time() - t0 if live else idx / fps
            eng.step(frame, t)
            if writer:
                writer.write(frame)
            if args.show:
                cv2.imshow("Safety monitor", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if args.max_frames and idx >= args.max_frames:
                break
            ok, frame = cap.read()
            frame = frame if ok else None
    finally:
        eng.close_all(t)
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    el = time.time() - t0
    print(f"Xong {idx} frame trong {el:.1f}s ({idx / max(el, 1e-6):.1f} FPS). "
          f"Sự kiện: {store.count_since(store.session_start)} (data/events.db)")


if __name__ == "__main__":
    main()
