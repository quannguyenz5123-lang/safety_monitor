"""Đọc configs/default.yaml (+ file ghi đè), giải đường dẫn tương đối theo thư mục repo."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(a, b):
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def load_config(path=None):
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    if path:
        _merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    return cfg


def resolve(p):
    """Đường dẫn trong config -> Path tuyệt đối (tương đối thì tính từ repo)."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def model_path(p, required=False):
    """File model: có thì trả đường dẫn đầy đủ; không có thì trả tên file để ultralytics tự tải (model chính thức)."""
    f = resolve(p)
    if f.exists():
        return str(f)
    if required:
        raise SystemExit(f"Không có file model {f}. Tải best.pt từ GitHub Release của ppe_detect "
                         f"rồi đặt vào models/ppe.pt, hoặc chạy với --ppe <đường_dẫn>.")
    return Path(p).name


def prefer_engine(path):
    """x.pt có x.engine bên cạnh (TensorRT, export trên chính máy này: yolo export format=engine half=True) -> dùng .engine.
    .engine không vào git (mỗi GPU phải export riêng) -> máy khác không có thì vẫn chạy .pt."""
    p = Path(path)
    e = p.with_suffix(".engine")
    return str(e) if p.suffix == ".pt" and e.exists() else path


def resolve_source(src):
    """Webcam / rtsp giữ nguyên; đường dẫn tương đối không có ở thư mục hiện tại thì thử tính từ repo."""
    src = str(src)
    if src.isdigit() or "://" in src or Path(src).exists():
        return src
    return str(ROOT / src) if (ROOT / src).exists() else src
