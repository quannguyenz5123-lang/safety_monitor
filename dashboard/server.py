"""Dashboard web: video trực tiếp đã vẽ + cảnh báo tức thì + lịch sử sự kiện + vẽ vùng cấm trên trình duyệt + API.

  python -m dashboard.server                              # webcam 0 -> mở http://127.0.0.1:8080
  python -m dashboard.server --source data/clips/x.mp4    # video (tự lặp, chạy đúng tốc độ thật)
  python -m dashboard.server --host 0.0.0.0               # máy khác trong LAN xem được (hỏi mật khẩu, xem data/password.txt)
  python -m dashboard.server --webhook http://<server>/hook   # POST JSON mỗi khi bắt đầu / kết thúc sự kiện

API (JSON, tài liệu tự sinh: /docs):
  GET  /api/status                    người trong khung, cảnh báo đang diễn ra, FPS, latency, ...
  GET  /api/events?limit=50&type=ppe  sự kiện gần nhất (type: ppe | zone | fall | vehicle), mới nhất trước
  GET  /api/events.csv                xuất toàn bộ sự kiện
  GET  /api/events/stream             Server-Sent Events: 'alarm_start', 'alarm_end', 'session_reset', 'status'
  GET  /api/events/{id}/snapshot.jpg  ảnh lúc bắt đầu sự kiện
  GET  /api/zones | PUT /api/zones    vùng cấm, toạ độ chuẩn hoá 0..1: {"zones": [[[x, y], ...], ...]}
  GET  /api/models                    model PPE chọn được (models/*.pt + run trong ppe.runs_dir, kèm mAP)
  GET  /api/settings | PUT ...        bật/tắt PPE / té ngã, model PPE, ngưỡng, mục PPE bắt buộc (đổi ngay khi đang chạy;
                                      lưu data/settings.json, dùng lại lần sau nếu chạy không có --config / --ppe)
  GET  /api/sources | PUT /api/source video chọn được (sources.dirs trong config) / đổi nguồn khi đang chạy:
                                      {"source": "<đường dẫn | 0 | rtsp://...>"}; sự kiện cũ kết thúc, ID và vùng cấm làm lại
  GET  /api/switch-role               viewer nhận 401 -> trình duyệt hỏi lại mật khẩu để lên admin; admin nhận 200
  GET  /video (MJPEG bất đồng bộ)     GET /frame.jpg (frame gốc, nền để vẽ vùng)
"""
import argparse
import asyncio
import base64
import json
import queue
import secrets
import socket
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel

from monitor.config import ROOT, load_config, open_capture, resolve, resolve_source
from monitor.core import Engine, person_summary
from monitor.draw import PPE_COLORS
from monitor.events import EventStore
from monitor.zones import load_zones, save_zones
from .settings import list_models, load_settings, save_settings

WEB = Path(__file__).resolve().parent / "web" / "index.html"

STREAM_W = 1280   # ảnh gửi lên trình duyệt thu về <= 1280 px ngang (cam 2K/4K: nén JPEG to tốn 10-20 ms / frame)
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
LIVE_PROTOCOLS = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://")


def small(frame):
    h, w = frame.shape[:2]
    return frame if w <= STREAM_W else cv2.resize(frame, (STREAM_W, round(h * STREAM_W / w)), interpolation=cv2.INTER_AREA)


class Worker(threading.Thread):
    """Đọc nguồn -> Engine -> giữ JPEG mới nhất, trạng thái; đẩy sự kiện cho các client SSE (+ webhook)."""

    def __init__(self, cfg, source, webhook=None):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.webhook = webhook
        opened = self.open_source(source)
        if opened is None:
            raise SystemExit(f"Không mở được nguồn video: {source}")
        self.pending, self.switched = None, threading.Event()
        self._use(*opened)
        self.zone_file = resolve(cfg["data"]["zones"])
        self.store = EventStore(resolve(cfg["data"]["db"]), resolve(cfg["data"]["snapshots"]))
        self.eng = Engine(cfg, (self.w, self.h), load_zones(self.zone_file, (self.w, self.h)), self.store, source)
        self.lock = threading.Lock()
        self.jpg = self.raw = None
        self.frame_id = 0
        self.status = {}
        self.read_ms = 0.0
        self.camera_ok = True
        self.subs = set()                                   # queue.Queue của từng client SSE
        self.frame_waiters = set()                          # (asyncio.AbstractEventLoop, asyncio.Event) cho /video async

    # ------------------------------------------------------------ nguồn video (đổi được khi đang chạy)
    def open_source(self, source):
        """-> (cap, frame đầu, source) hoặc None nếu không mở / không đọc được."""
        source = str(source)
        cap = open_capture(source, self.cfg["camera"])
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return None
        return cap, frame, source

    def _use(self, cap, frame, source):
        self.cap, self.first, self.source = cap, frame, source
        self.is_webcam = source.isdigit()
        self.live = self.is_webcam or "://" in source      # webcam / rtsp: không lặp, không ghim tốc độ
        self.h, self.w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.src_fps = fps if fps and 1 <= fps <= 120 else 30.0
        self.camera_ok = True

    def request_switch(self, source, timeout=10):
        """Gọi từ thread API: mở nguồn mới (lỗi -> False), thread xử lý đổi ở đầu vòng lặp kế tiếp."""
        opened = self.open_source(source)
        if opened is None:
            return False
        self.switched.clear()
        self.pending = opened
        self.switched.wait(timeout)
        return True

    def _apply_switch(self, t_last):
        old = self.cap
        self._use(*self.pending)
        self.pending = None
        old.release()
        for ev in self.eng.close_all(t_last):              # sự kiện của video cũ -> kết thúc
            self.publish("alarm_end", api_event(ev))
        self.eng.reset_source((self.w, self.h), self.source)
        self.switched.set()

    def _notify_video_waiters(self):
        for loop, ev in list(self.frame_waiters):
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                self.frame_waiters.discard((loop, ev))

    def publish(self, kind, data):
        for q in list(self.subs):
            try:
                q.put_nowait((kind, data))
            except queue.Full:
                pass
        if self.webhook and kind in ("alarm_start", "alarm_end"):
            body = json.dumps({"kind": kind, **data}).encode()
            threading.Thread(target=self._post, args=(body,), daemon=True).start()

    def _post(self, body):
        try:
            req = urllib.request.Request(self.webhook, body, {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=3).close()
        except Exception as e:  # webhook lỗi không được làm dừng giám sát
            print("[webhook] lỗi:", e)

    def run(self):
        frame, idx, t_start, t = self.first, 0, time.time(), 0.0
        fail_count = 0
        last_reconnect = 0.0
        while True:
            if self.pending is not None:                    # đổi video từ dashboard
                self._apply_switch(t)
                frame, idx, t_start, fail_count = self.first, 0, time.time(), 0
            if frame is None:
                tr = time.time()
                ok, frame = self.cap.read()
                self.read_ms = 0.9 * self.read_ms + 100 * (time.time() - tr)
                if not ok:
                    if not self.live:                       # video: lặp lại từ đầu
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    else:
                        fail_count += 1
                        if fail_count >= 15:                # mất tín hiệu webcam / camera -> báo UI và tự kết nối lại
                            self.camera_ok = False
                            with self.lock:
                                if self.status:
                                    self.status = {**self.status, "camera_ok": False, "fps": 0.0}
                            now = time.time()
                            if now - last_reconnect >= 2.0:
                                last_reconnect = now
                                try:
                                    self.cap.release()
                                except Exception:
                                    pass
                                reopened = self.open_source(self.source)
                                if reopened is not None:
                                    if reopened[1].shape[:2] != (self.h, self.w):   # khung khác cỡ -> như đổi nguồn
                                        self.pending, frame = reopened, None
                                        continue
                                    self.cap, frame, _ = reopened
                                    self.camera_ok = True
                                    fail_count = 0
                                    continue
                        time.sleep(0.2)
                    frame = None
                    continue
                fail_count = 0
                self.camera_ok = True
            idx += 1
            t = (time.time() - t_start) if self.live else idx / self.src_fps
            raw = small(frame)                              # frame gốc (chưa vẽ) cho /frame.jpg: nén khi được gọi
            raw = raw.copy() if raw is frame else raw       # step() vẽ đè lên frame
            res = self.eng.step(frame, t)
            jpg = cv2.imencode(".jpg", small(frame), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            for ev in res["started"]:
                self.publish("alarm_start", api_event(ev))
            for ev in res["ended"]:
                self.publish("alarm_end", api_event(ev))

            status = {"source": self.source, "camera_ok": self.camera_ok,
                      "time": datetime.now().isoformat(timespec="seconds"),
                      "t_s": round(t, 2), "fps": round(self.eng.fps, 1), "latency_ms": round(self.eng.latency_ms, 1),
                      "read_ms": round(self.read_ms, 1), "cam_fps": round(self.src_fps, 1),
                      "n_people": len(res["persons"]), "n_vehicles": len(res["vehicles"]),
                      "vehicles": [{"id": v["id"], "cls": v["cls"], "conf": round(v["conf"], 2), "moving": v["moving"],
                                    "box": [round(x) for x in v["box"]]} for v in res.get("vtracks", [])],
                      "active": self.eng.active(res["persons"]),
                      "people": [person_summary(p) for p in res["persons"]],
                      "total_ids": len(self.eng.seen_ids), "events_total": self.store.count_since(self.store.session_start),
                      "n_zones": len(self.eng.zones), "frame_size": [self.w, self.h],
                      "ppe_required": self.eng.required, "features": self.eng.feat,
                      "ppe_model": model_label(self.eng.qc.get("weights")) if self.eng.feat["ppe"] else None}
            with self.lock:
                self.jpg, self.raw, self.status = jpg, raw, status
                self.frame_id += 1
            self._notify_video_waiters()
            frame = None
            if not self.live:                               # video: giữ đúng tốc độ thật
                lag = t_start + idx / self.src_fps - time.time()
                if lag > 0:
                    time.sleep(lag)


def api_event(ev):
    if ev is None:
        return {}
    e = {**ev, "ongoing": bool(ev.get("ongoing"))}
    e["snapshot"] = f"/api/events/{ev['id']}/snapshot.jpg" if ev.get("snapshot") else None
    return e


def model_label(w):
    p = Path(str(w or ""))
    return p.parent.parent.name.split("_", 2)[-1] if p.name == "best.pt" and p.parent.name == "weights" else p.name


def hex_color(bgr):
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def validate_source_input(raw_src: str) -> str:
    """Chặn đường dẫn không phải webcam / stream hợp lệ / file video."""
    s = raw_src.strip().strip('"')
    if not s:
        raise HTTPException(422, "Nguồn video không được để trống")
    if s.isdigit():
        if int(s) > 16:
            raise HTTPException(422, "Chỉ số webcam không hợp lệ (0..16)")
        return s
    low = s.lower()
    if "://" in s:
        if not low.startswith(LIVE_PROTOCOLS):
            raise HTTPException(422, "Chỉ hỗ trợ giao thức rtsp://, rtsps://, rtmp://, http:// hoặc https://")
        return s
    resolved = resolve_source(s)
    p = Path(resolved)
    if p.suffix.lower() not in VIDEO_EXT:
        raise HTTPException(422, f"Định dạng video không hỗ trợ ({p.suffix or 'không có phần mở rộng'})")
    if not p.is_file():
        raise HTTPException(422, f"Không tìm thấy tệp video: {s}")
    return resolved


class SourceIn(BaseModel):
    source: str                                # đường dẫn video, "0" (webcam) hoặc rtsp://...


class ZonesIn(BaseModel):
    zones: list[list[list[float]]]


class SettingsIn(BaseModel):
    features: dict[str, bool] | None = None    # {"ppe": true, "fall": false}; pose tự bật khi cần
    ppe_weights: str | None = None
    ppe_conf: float | None = None
    ppe_imgsz: int | None = None               # cỡ ảnh suy luận PPE (run train 960/1280 nên dùng đúng cỡ đó)
    ppe_runtime: str | None = None             # file .pt: cpu / gpu / gpu_fp16 (file .engine luôn là TensorRT)
    person_conf: float | None = None
    vehicle_conf: float | None = None
    required: list[str] | None = None


LOCAL = ("127.0.0.1", "::1", "localhost")
PROXY_HEADERS = ("x-forwarded-for", "forwarded", "x-real-ip", "tailscale-funnel-request", "tailscale-user-login",
                 "cf-connecting-ip")


def get_password(cfg, arg, key, default_file, gen):
    """Mật khẩu: tham số dòng lệnh > server.<key> trong config > file (tự tạo lần đầu, lần sau dùng lại)."""
    pw = arg or cfg["server"].get(key)
    if pw:
        return str(pw)
    f = resolve(cfg["server"].get(key + "_file", default_file))
    if f.exists() and f.read_text(encoding="utf-8").strip():
        return f.read_text(encoding="utf-8").strip()
    f.parent.mkdir(parents=True, exist_ok=True)
    pw = gen()
    f.write_text(pw + "\n", encoding="utf-8")
    return pw


def make_app(w: Worker, passwords=None):
    """passwords: {"viewer": "...", "admin": "..."} khi mở cho máy khác; None = chỉ máy này (luôn quyền quản trị)."""
    app = FastAPI(title="Safety monitor")

    @app.middleware("http")
    async def auth(request: Request, call_next):
        """Máy khác phải nhập mật khẩu (HTTP Basic: trình duyệt tự hỏi, tên đăng nhập gõ gì cũng được).
        Mật khẩu người xem: chỉ xem (GET); mật khẩu quản trị: đổi được cài đặt, vùng cấm, nguồn.
        Chính máy chạy server (127.0.0.1) luôn là quản trị, không hỏi."""
        request.state.role = "admin"
        # qua proxy chạy trên máy này (tailscale serve / funnel, ngrok, cloudflared...): kết nối đến từ 127.0.0.1
        # nhưng người xem ở máy khác -> không coi là "máy này"
        proxied = any(k in request.headers for k in PROXY_HEADERS)
        if proxied and not passwords:
            return Response("Đang chạy 'Chỉ máy này' (không mật khẩu): chạy lại với --host 0.0.0.0 "
                            "('Cả máy khác') để bật mật khẩu trước khi mở qua proxy / Tailscale Funnel.", status_code=403)
        if not passwords or (request.client and request.client.host in LOCAL and not proxied):
            return await call_next(request)
        h = request.headers.get("authorization", "")
        if h.lower().startswith("basic "):
            try:
                given = base64.b64decode(h[6:]).decode("utf-8").partition(":")[2].encode()
            except ValueError:
                given = b""
            role = next((r for r, pw in passwords.items() if secrets.compare_digest(given, pw.encode())), None)
            if role:
                request.state.role = role
                if request.url.path == "/api/switch-role" and role != "admin":
                    return Response("Cần mật khẩu quản trị", status_code=401,
                                    headers={"WWW-Authenticate": 'Basic realm="Safety monitor", charset="UTF-8"'})
                if role == "viewer" and request.method not in ("GET", "HEAD", "OPTIONS"):
                    return Response("Chỉ quyền xem: cần mật khẩu quản trị", status_code=403)
                return await call_next(request)
            await asyncio.sleep(1)      # sai mật khẩu: chậm lại, khó dò
        return Response("Cần mật khẩu", status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="Safety monitor", charset="UTF-8"'})

    @app.get("/api/me")
    def me(request: Request):
        """Quyền của người đang xem: admin | viewer (giao diện ẩn nút sửa khi là viewer)."""
        return {"role": request.state.role}

    @app.get("/api/switch-role")
    def switch_role(request: Request):
        """Chỉ trả 200 khi đã xác thực quyền admin; viewer gọi vào sẽ nhận 401 để trình duyệt hiện hộp đăng nhập."""
        return {"role": request.state.role}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB)

    @app.get("/video", include_in_schema=False)
    async def video(request: Request):
        """MJPEG bất đồng bộ: không chiếm thread trong threadpool, tự dọn ngay khi client đóng tab."""
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        waiter = (loop, ev)

        async def gen():
            last = -1
            w.frame_waiters.add(waiter)
            try:
                while not await request.is_disconnected():
                    with w.lock:
                        fid, jpg = w.frame_id, w.jpg
                    if fid != last and jpg:
                        last = fid
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    ev.clear()
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        pass
            finally:
                w.frame_waiters.discard(waiter)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/frame.jpg", include_in_schema=False)
    def frame():
        with w.lock:
            raw = w.raw
        jpg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes() if raw is not None else b""
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def status():
        with w.lock:
            return w.status

    @app.get("/api/events")
    def events(limit: int = 50, type: str = None, session: bool = False):
        """session=true: chỉ sự kiện của phiên hiện tại (từ lúc chạy server / bấm Dọn danh sách)."""
        since = w.store.session_start if session else None
        return [api_event(e) for e in w.store.recent(min(max(limit, 1), 500), type, since)]

    @app.post("/api/events/new-session")
    def new_session():
        """Dọn danh sách trên dashboard: bắt đầu phiên mới, đồng bộ tất cả tab qua SSE, không xoá DB / CSV."""
        started = w.store.new_session()
        w.publish("session_reset", {"session_start": started})
        return {"session_start": started}

    @app.get("/api/events.csv")
    def events_csv():
        return PlainTextResponse(w.store.to_csv(), media_type="text/csv",
                                 headers={"Content-Disposition": "attachment; filename=events.csv"})

    @app.get("/api/events/stream")
    async def stream(request: Request):
        q = queue.Queue(maxsize=500)
        w.subs.add(q)

        async def gen():
            last_status = 0.0
            try:
                yield "retry: 2000\n\n"
                while not await request.is_disconnected():
                    sent = False
                    while True:
                        try:
                            kind, data = q.get_nowait()
                        except queue.Empty:
                            break
                        yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"
                        sent = True
                    with w.lock:
                        cur_status = w.status
                    if cur_status and time.time() - last_status >= 0.5:
                        last_status = time.time()
                        yield f"event: status\ndata: {json.dumps(cur_status)}\n\n"
                    elif not sent:
                        await asyncio.sleep(0.05)
            finally:
                w.subs.discard(q)
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/api/events/{event_id}/snapshot.jpg")
    def snapshot(event_id: int):
        ev = w.store.get(event_id)
        p = resolve(ev["snapshot"]) if ev and ev["snapshot"] else None
        if not p or not p.exists():
            raise HTTPException(404, "không có ảnh")
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/api/sources")
    def sources():
        """Video chọn được: file trong sources.dirs của config (mặc định data/clips) + nguồn đang chạy."""
        files = []
        for d in w.cfg.get("sources", {}).get("dirs", ["data/clips"]):
            p = resolve(d)
            if p.is_dir():
                files += [{"path": str(f), "name": f.name, "dir": p.name}
                          for f in sorted(p.iterdir()) if f.suffix.lower() in VIDEO_EXT]
        return {"current": w.source, "files": files}

    @app.put("/api/source")
    def put_source(body: SourceIn):
        src = validate_source_input(body.source)
        if not w.request_switch(src):
            raise HTTPException(422, f"Không mở được nguồn: {src}")
        return {"current": w.source, "frame_size": [w.w, w.h]}

    @app.get("/api/models")
    def models():
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        return {"models": list_models(w.cfg), "current": w.eng.qc.get("weights"), "gpu": gpu}

    @app.get("/api/settings")
    def get_settings():
        s = w.eng.settings()
        return {**s, "legend": {k: hex_color(v) for k, v in PPE_COLORS.items() if k in s["ppe_classes"]}}

    @app.put("/api/settings")
    def put_settings(body: SettingsIn):
        s = body.model_dump(exclude_none=True)
        if s.get("ppe_runtime") not in (None, "cpu", "gpu", "gpu_fp16", "trt"):
            raise HTTPException(422, "ppe_runtime: cpu / gpu / gpu_fp16 / trt")
        if "ppe_imgsz" in s and not 320 <= s["ppe_imgsz"] <= 1920:
            raise HTTPException(422, "ppe_imgsz phải trong 320..1920")
        for k in ("ppe_conf", "person_conf", "vehicle_conf"):
            if k in s and not 0.01 <= s[k] <= 0.99:
                raise HTTPException(422, f"{k} phải trong 0.01..0.99")
        s.get("features", {}).pop("vehicle", None)   # model xe không bật/tắt từ giao diện, chỉ theo config
        try:
            w.eng.configure(**s)                 # nạp model mới hoàn tất rồi mới commit (lỗi -> giữ nguyên cũ)
        except (SystemExit, Exception) as e:     # model_path báo thiếu file bằng SystemExit
            raise HTTPException(422, f"Không áp dụng được: {e}")
        cur = w.eng.settings()
        save_settings(w.settings_file, {k: cur[k] for k in ("features", "ppe_weights", "ppe_conf", "ppe_imgsz", "ppe_runtime",
                                                             "person_conf", "vehicle_conf", "required")})
        return get_settings()

    @app.get("/api/zones")
    def get_zones():
        return {"frame_size": [w.w, w.h], "zones": [[[x / w.w, y / w.h] for x, y in z] for z in w.eng.zones]}

    @app.put("/api/zones")
    def put_zones(body: ZonesIn):
        zones = []
        for z in body.zones:
            if len(z) < 3 or any(len(p) != 2 or not (0 <= p[0] <= 1 and 0 <= p[1] <= 1) for p in z):
                raise HTTPException(422, "mỗi vùng >= 3 đỉnh, toạ độ chuẩn hoá 0..1")
            zones.append([[round(x * (w.w - 1)), round(y * (w.h - 1))] for x, y in z])
        w.eng.zones = zones          # thread xử lý đọc eng.zones mỗi frame -> áp dụng ngay
        save_zones(w.zone_file, zones, (w.w, w.h))
        return get_zones()

    return app


def check_port(host, port):
    """Cổng đang bận (thường do dashboard lần trước chưa tắt) -> thoát với hướng dẫn, khỏi chờ nạp model."""
    with socket.socket() as c:      # Windows cho bind 127.0.0.1 dù server cũ giữ 0.0.0.0 -> thử kết nối trước
        c.settimeout(0.5)
        busy = c.connect_ex(("127.0.0.1" if host == "0.0.0.0" else host, port)) == 0
    with socket.socket() as s:
        try:
            s.bind((host, port))
        except OSError:
            busy = True
    if busy:
        raise SystemExit(f"Cổng {port} đang bận - có thể dashboard lần trước vẫn chạy. Dừng nó (Shift+F5 trong "
                         f"VS Code / đóng terminal cũ), hoặc chạy với --port {port + 10}.")


def is_tailscale(ip):
    a, b = (int(x) for x in ip.split(".")[:2])
    return a == 100 and 64 <= b < 128


def lan_ips():
    """Mọi IPv4 của máy trong mạng LAN (Wi-Fi, dây, hotspot 192.168.137.x), card mạng chính đứng đầu."""
    ips = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))   # UDP connect không gửi gói nào, chỉ để hệ điều hành chọn card mạng
            ips.append(s.getsockname()[0])
        except OSError:
            pass
    try:
        ips += [a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    ips = [ip for ip in dict.fromkeys(ips) if not ip.startswith(("127.", "169.254."))]
    return ips or ["<IP máy này: ipconfig>"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="0 = webcam, đường dẫn video, hoặc rtsp://...")
    ap.add_argument("--config", help="file yaml ghi đè configs/default.yaml")
    ap.add_argument("--ppe", help="file model PPE (.pt / .onnx), ghi đè ppe.weights")
    ap.add_argument("--webhook", help="URL nhận POST JSON mỗi khi bắt đầu / kết thúc sự kiện")
    ap.add_argument("--host", help="127.0.0.1 = chỉ máy này; 0.0.0.0 = cả máy khác cùng mạng (cần mật khẩu)")
    ap.add_argument("--password", help="mật khẩu người xem từ máy khác (mặc định data/password.txt, tự tạo 6 số)")
    ap.add_argument("--admin-password", help="mật khẩu quản trị từ máy khác (mặc định data/admin_password.txt, tự tạo 10 ký tự)")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()

    cfg = load_config(args.config)
    settings_file = resolve(cfg["data"].get("settings", "data/settings.json"))
    saved = load_settings(settings_file)
    if saved and not (args.config or args.ppe):  # chạy mặc định -> dùng lại cài đặt đã đổi trên giao diện
        if saved.get("ppe_weights") == cfg["ppe"]["weights"]:
            saved.pop("ppe_imgsz", None)        # model mặc định: cỡ theo config (ppe.pt có thể đã được thay bằng bản cỡ khác)
        cfg["features"].update({k: v for k, v in saved.get("features", {}).items() if k != "vehicle"})   # xe: theo config
        cfg["ppe"].update({k: saved[s] for k, s in (("weights", "ppe_weights"), ("conf", "ppe_conf"),
                                                     ("imgsz", "ppe_imgsz"), ("required", "required"),
                                                     ("runtime", "ppe_runtime"))
                           if saved.get(s) is not None})
        if saved.get("person_conf") is not None:
            cfg["pose"]["conf"] = saved["person_conf"]
        if saved.get("vehicle_conf") is not None:
            cfg["vehicle"]["conf"] = saved["vehicle_conf"]
        print(f"Dùng cài đặt đã lưu: {settings_file}")
    if args.ppe:
        cfg["ppe"]["weights"] = args.ppe
    host, port = args.host or cfg["server"]["host"], args.port or cfg["server"]["port"]
    check_port(host, port)          # trước khi nạp model: báo ngay nếu dashboard cũ còn chạy
    passwords = None if host in LOCAL else {
        "viewer": get_password(cfg, args.password, "password", "data/password.txt",
                               lambda: f"{secrets.randbelow(10**6):06d}"),
        "admin": get_password(cfg, args.admin_password, "admin_password", "data/admin_password.txt",
                              lambda: "".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(10)))}
    if passwords and passwords["viewer"] == passwords["admin"]:
        raise SystemExit("Mật khẩu người xem và quản trị phải khác nhau (data/password.txt, data/admin_password.txt).")
    w = Worker(cfg, resolve_source(args.source or cfg["source"]), args.webhook)
    w.settings_file = settings_file
    w.start()
    print(f"Dashboard: http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}  (API: /docs, repo: {ROOT})")
    if host == "0.0.0.0":
        for ip in lan_ips():
            note = ("  (hotspot của máy này)" if ip.startswith("192.168.137.") else
                    "  (Tailscale: mở được từ mọi nơi trên máy đã đăng nhập Tailscale)" if is_tailscale(ip) else "")
            print(f"Máy khác cùng Wi-Fi/LAN mở: http://{ip}:{port}{note}")
        print("  Không vào được: xem README mục Chạy -> tường lửa. Bật hotspot sau khi chạy: dùng http://192.168.137.1:" + str(port))
        print(f"  Mật khẩu người xem: {passwords['viewer']}   (chỉ xem video + cảnh báo; data/password.txt)")
        print(f"  Mật khẩu quản trị:  {passwords['admin']}   (đổi cài đặt, vùng cấm, nguồn; data/admin_password.txt)")
        print("  Tên đăng nhập gõ gì cũng được. Máy này (127.0.0.1) không bị hỏi.")
    print("Dừng: Shift+F5 trong VS Code, hoặc Ctrl+C ở terminal.")
    uvicorn.run(make_app(w, passwords), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
