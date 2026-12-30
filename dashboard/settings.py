"""Danh sách model PPE chọn được trên dashboard + lưu cài đặt người dùng đổi trên giao diện (data/settings.json)."""
import json
import re
from pathlib import Path

from monitor.config import ROOT, load_config, resolve

EVALS = (("ppe9", "eval_ppe9_test.json"), ("ppe8", "eval_ppe8_test.json"))   # mAP50-95 (eval.py của ppe_detect ghi)
SKIP = ("pose", "vehicle", "yolo11n", "yolo26n.pt", "yolov8n")  # model người / xe / pretrained trong models/, không phải model PPE


def _read(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


RUN_GROUPS = ("v1", "v2", "v3", "vehicle")


def _runs(cfg):
    """{tag: (thư mục run mới nhất có tag đó)} – chỉ run đã train xong (có summary.json + best.pt)."""
    runs = cfg["ppe"].get("runs_dir")
    out = {}
    if runs and resolve(runs).is_dir():
        top = [d for d in resolve(runs).iterdir() if d.is_dir()]
        # ppe_detect chia runs/ theo phiên bản (v1, v2, v3, vehicle) từ 2026-12-04 -> quét cả thư mục con
        dirs = [c for d in top if d.name in RUN_GROUPS for c in d.iterdir() if c.is_dir()] +             [d for d in top if d.name not in RUN_GROUPS]
        for d in sorted(dirs, key=lambda d: d.name):
            if d.name.startswith(("debug", "_")) or not (d / "summary.json").exists() \
                    or not (d / "weights" / "best.pt").exists():
                continue
            out[d.name.split("_", 2)[-1] if d.name.count("_") >= 2 else d.name] = d
    return out


TRT = {"trt_fp16": ("best_fp16.engine", "best.engine"), "trt_int8": ("best_int8.engine",)}


def _files(pt):
    """Các file chạy được của 1 model: {pt, trt_fp16, trt_int8} (None = chưa export trên máy này).
    Run: weights/best.pt + best_fp16.engine / best_int8.engine; file lẻ models/x.pt: models/x.engine (FP16)."""
    pt = Path(pt)
    if pt.name == "best.pt":
        cand = {k: [pt.with_name(n) for n in v] for k, v in TRT.items()}
    else:
        cand = {"trt_fp16": [pt.with_suffix(".engine")], "trt_int8": [pt.with_name(pt.stem + "_int8.engine")]}
    out = {"pt": pt.as_posix() if pt.exists() else None}
    for k, v in cand.items():
        out[k] = next((f.as_posix() for f in v if f.exists()), None)
    return out


def _run_entry(d, label=None, file="best.pt"):
    test, m = next(((n, v) for n, f in EVALS if (v := _read(d / f).get("mAP50-95")) is not None), (None, None))
    ta = _read(d / "config.json").get("train_args", {})
    arch, imgsz = ta.get("model", ""), ta.get("imgsz")
    tag = d.name.split("_", 2)[-1]
    return {"id": (d / "weights" / file).as_posix(), "files": _files(d / "weights" / "best.pt"),
            "label": label or (tag + (f"  ({Path(str(arch)).stem})" if arch else "")),
            "map": round(m, 3) if m is not None else None, "map_test": test, "kind": "run",
            "imgsz": imgsz if isinstance(imgsz, int) else None}


def _pick_entry(runs, m):
    """Một dòng ppe.models. file: file khác best.pt trong weights/ của run, vd best_fp16.engine (TensorRT, chỉ chạy
    trên GPU đã export); máy không có file đó -> dùng best.pt, nhãn bỏ dấu ⚡."""
    d = runs.get(m.get("run"))
    if d is None:
        return None
    f, label = m.get("file", "best.pt"), m.get("label")
    if not (d / "weights" / f).exists():
        f, label = "best.pt", label and label.replace("⚡", "").strip()
    return _run_entry(d, label, f) if (d / "weights" / f).exists() else None


def list_models(cfg):
    """-> list {id, label, map, kind}. id = đường dẫn truyền vào ppe.weights.
    Có ppe.models (danh sách {run, label}) -> chỉ hiện các model đó, đúng thứ tự, tên gọn; ppe.show_all_runs: true
    (hoặc không khai báo ppe.models) -> mọi file models/*.pt + mọi run đã xong, run tốt nhất (mAP) trước."""
    runs = _runs(cfg)
    pick = cfg["ppe"].get("models") or []
    out = [e for e in (_pick_entry(runs, m) for m in pick) if e]
    if out and not cfg["ppe"].get("show_all_runs"):
        return out
    shown = {o["id"] for o in out}
    rest = []
    d = load_config(None)["ppe"]                      # models/ppe.pt không có cỡ trong tên -> lấy theo default.yaml
    for p in sorted(resolve("models").glob("*.pt")):
        if not any(s in p.name for s in SKIP):
            m = re.search(r"_(\d{3,4})$", p.stem)      # vd models/ppe_yolo26s_960.pt -> imgsz 960
            rest.append({"id": p.relative_to(ROOT).as_posix(), "label": f"models/{p.name}", "map": None,
                         "files": {**_files(p), "pt": p.relative_to(ROOT).as_posix()},
                         "kind": "file", "imgsz": int(m.group(1)) if m else d["imgsz"] if resolve(d["weights"]) == p else None})
    rest += [e for e in (_run_entry(d) for d in runs.values()) if e["id"] not in shown]
    rest.sort(key=lambda r: (r["kind"] != "file", -(r["map"] or 0), r["label"]))
    return out + rest


def load_settings(path: Path):
    return _read(path) if path.exists() else {}


def save_settings(path: Path, s: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
