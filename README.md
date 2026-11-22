# Safety Monitor – giám sát an toàn lao động realtime

Camera/video → **YOLO-pose** (người + 17 keypoint) + **ByteTrack** (ID người) → **model PPE 8 lớp** → gán PPE cho
từng người theo keypoint → luật: **thiếu PPE**, **vào vùng cấm**, **té ngã** → sự kiện (SQLite + ảnh chụp) →
**dashboard web** (video có vẽ box, vẽ/sửa vùng cấm, danh sách vi phạm, API).

Model PPE được train ở repo nghiên cứu riêng `ppe_detect` (lớp `helmet, no_helmet, hi_vis, no_hi_vis, glove,
no_glove, shoe, no_shoe`); repo này chỉ dùng file `best.pt` / `.onnx` của nó.

## Cài đặt

```bash
pip install -r requirements.txt     # Python 3.10+; có GPU NVIDIA thì cài PyTorch bản CUDA trước
```

Model đặt trong `models/` (không commit):

| File | Lấy ở đâu |
|---|---|
| `models/ppe.pt` | GitHub Release của `ppe_detect` (hoặc copy `runs/<run>/weights/best.pt`, vd `Q1_arch_yolo26n`) |
| `models/yolo26n-pose.pt` | Thiếu thì Ultralytics tự tải |

Dùng model PPE khác: `--ppe <đường_dẫn.pt|.onnx>` hoặc sửa `ppe.weights` trong config.

## Chạy

```bash
python -m dashboard.server                                  # webcam 0 -> http://127.0.0.1:8080
python -m dashboard.server --source data/clips/sample.mp4   # video (tự lặp)
python -m dashboard.server --source rtsp://user:pass@ip:554/...
python -m dashboard.server --host 0.0.0.0                   # máy khác trong LAN xem được
python run.py --source video.mp4 --show                     # không cần web: cửa sổ OpenCV (q để thoát)
python run.py --source video.mp4 --out out.mp4              # ghi video đã vẽ
```

VS Code: mở thư mục repo, `Ctrl+Shift+D`, chọn cấu hình (Dashboard - webcam / video / LAN, Cửa sổ OpenCV) rồi **F5**.

Thử nhanh trên GTX 1660 Super (yolo26n-pose + PPE yolo26n, 640): ~16 FPS, latency ~55 ms cho cả hai model + vẽ.
Muốn nhanh hơn: `ppe.every: 2` (PPE chạy cách frame), hoặc export TensorRT.

## Cách hoạt động

**Gán PPE theo keypoint** (`monitor/ppe.py`): box mũ ↔ mũi/mắt/tai, áo ↔ vai/hông, găng ↔ cổ tay, giày ↔ cổ chân.
Box PPE thuộc về người có keypoint của bộ phận nằm trong box (nới thêm một chút). Mỗi người: trạng thái từng mục
`ok` / `missing` / không biết (không thấy bộ phận → không báo, tránh báo nhầm khi bị che). Model không có lớp âm
(vd sơ đồ chỉ dương) thì "thấy bộ phận mà không có box dương" = thiếu.

**Luật** (`monitor/rules.py`, tham số trong `configs/default.yaml` → `rules`): mỗi (người, loại) bật sự kiện khi điều
kiện đúng đủ `enter_s` giây với tỉ lệ frame đúng ≥ `ratio`, tắt khi không đúng liên tục `exit_s` giây (hoặc mất track).
- **Thiếu PPE**: mục trong `ppe.required` (mặc định `helmet, hi_vis`; thêm `glove, shoe` nếu cần) ở trạng thái `missing`.
- **Vùng cấm**: điểm chân (trung bình cổ chân; không thấy thì giữa cạnh dưới box) nằm trong đa giác. Mặc định báo ngay.
- **Té ngã**: thân nghiêng > `torso_deg` (60°) so với phương đứng **và** khung keypoint rộng hơn cao (cúi nhặt đồ
  không bị tính vì chân vẫn đứng). Hạn chế: người nằm dọc hướng nhìn camera khó phát hiện.

**Sự kiện** (`monitor/events.py`): bảng `events` trong `data/events.db` (id, type `ppe|zone|fall`, detail
`no_helmet`/`Z1`/`fall`, track_id, thời điểm, thời lượng, ảnh `data/snapshots/`). Xuất CSV: `GET /api/events.csv`.

## Vẽ vùng cấm

Trên dashboard bấm **Edit zones**: click thêm điểm, click lại điểm đầu để đóng vùng, kéo điểm để di chuyển, click
lên cạnh để chèn điểm, chuột phải xoá điểm/vùng, `Z` hoàn tác, `Enter` lưu, `Esc` huỷ. Lưu ở `data/zones.json`
(toạ độ chuẩn hoá 0..1, đổi độ phân giải vẫn đúng). Đọc được `zone.json` của bản zone-monitor cũ.

## API

Tài liệu tự sinh tại `/docs`.

| Endpoint | Mô tả |
|---|---|
| `GET /api/status` | Người trong khung (box, PPE, cảnh báo), cảnh báo đang diễn ra, FPS, latency |
| `GET /api/events?limit=50&type=ppe` | Sự kiện gần nhất (`type`: `ppe`, `zone`, `fall`) |
| `GET /api/events.csv` | Xuất toàn bộ sự kiện |
| `GET /api/events/stream` | Server-Sent Events: `alarm_start`, `alarm_end`, `status` (mỗi 0,5 s) |
| `GET /api/events/{id}/snapshot.jpg` | Ảnh lúc bắt đầu sự kiện |
| `GET` / `PUT /api/zones` | Đọc / ghi vùng: `{"zones": [[[x, y], ...], ...]}` |
| `GET /video` | Video MJPEG đã vẽ |

`--webhook URL`: tự POST JSON mỗi khi bắt đầu / kết thúc sự kiện.

## Cấu trúc

```
configs/default.yaml        mọi tham số (model, ngưỡng, luật, đường dẫn); ghi đè bằng --config <file.yaml>
configs/bytetrack_tuned.yaml  ByteTrack chỉnh để ít đổi ID (new_track_thresh 0.6, track_buffer 90)
monitor/core.py             Engine: pose + track -> PPE -> gán -> luật -> vẽ -> sự kiện
monitor/ppe.py              model PPE + gán box PPE cho người theo keypoint
monitor/rules.py            Debouncer (bật/tắt có độ trễ), điểm chân, phát hiện nằm/té
monitor/zones.py            đọc/ghi/vẽ vùng cấm
monitor/events.py           SQLite + ảnh chụp
monitor/draw.py             vẽ box, khung xương, nhãn
dashboard/server.py         FastAPI: MJPEG, SSE, REST API
dashboard/web/index.html    giao diện
run.py                      chạy không cần web (cửa sổ / ghi video)
data/                       (không commit) zones.json, events.db, snapshots/, clips/
models/                     (không commit) ppe.pt, yolo26n-pose.pt
```

Nguồn: phần vùng cấm + dashboard lấy từ dự án zone-monitor (`Desktop\theis`, commit 39ba044); ý tưởng luật theo
track từ `ppe_detect/src/pipeline`.
