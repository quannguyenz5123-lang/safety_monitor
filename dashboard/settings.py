"""Danh sách model PPE chọn được trên dashboard + lưu cài đặt người dùng đổi trên giao diện (data/settings.json)."""
import json
from pathlib import Path

from monitor.config import ROOT, resolve

EVAL_FILE = "eval_ppe8_test.json"   # mAP50-95 hiển thị cạnh tên run (do eval.py của ppe_detect ghi)
SKIP = ("pose", "yolo11n", "yolo26n.pt", "yolov8n")  # model người / pretrained trong models/, không phải model PPE


def _read(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def list_models(cfg):
    """-> list {id, label, map, kind}. id = đường dẫn truyền vào ppe.weights. Run tốt nhất (mAP ppe8 test) trước."""
    out = []
    for p in sorted(resolve("models").glob("*.pt")):
        if not any(s in p.name for s in SKIP):
            out.append({"id": p.relative_to(ROOT).as_posix(), "label": f"models/{p.name}", "map": None, "kind": "file",
                        "imgsz": None})
    runs = cfg["ppe"].get("runs_dir")
    if runs and resolve(runs).is_dir():
        for d in resolve(runs).iterdir():
            pt = d / "weights" / "best.pt"
            if d.name.startswith(("debug", "_")) or not (d / "summary.json").exists() or not pt.exists():
                continue
            m = _read(d / EVAL_FILE).get("mAP50-95")
            ta = _read(d / "config.json").get("train_args", {})
            arch, imgsz = ta.get("model", ""), ta.get("imgsz")
            tag = d.name.split("_", 2)[-1] if d.name.count("_") >= 2 else d.name
            out.append({"id": pt.as_posix(), "label": tag + (f"  ({Path(str(arch)).stem})" if arch else ""),
                        "map": round(m, 3) if m is not None else None, "kind": "run",
                        "imgsz": imgsz if isinstance(imgsz, int) else None})
    out.sort(key=lambda r: (r["kind"] != "file", -(r["map"] or 0), r["label"]))
    return out


def load_settings(path: Path):
    return _read(path) if path.exists() else {}


def save_settings(path: Path, s: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
