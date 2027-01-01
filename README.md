# Safety Monitor – giám sát an toàn lao động realtime

Camera/video → **YOLO-pose** (người + 17 keypoint) + **ByteTrack** (ID người) → **model PPE 9 lớp** → gán PPE cho
từng người theo keypoint → luật: **thiếu PPE**, **vào vùng cấm**, **té ngã** → sự kiện (SQLite + ảnh chụp) →
**dashboard web** (video có vẽ box, vẽ/sửa vùng cấm, danh sách vi phạm, API).

Model PPE được train ở repo nghiên cứu riêng `ppe_detect` (lớp `hard_hat, other_hat, bare_head, hi_vis,
no_hi_vis, glove, no_glove, shoe, no_shoe`; `other_hat` và `bare_head` hiện riêng nhưng cùng tạo cảnh báo `no_helmet`); repo này chỉ dùng file `best.pt` / `.onnx` của nó.

## Trạng thái (2026-11-23)

| Phần | Trạng thái | Bật trong `configs/default.yaml` |
|---|---|---|
| Dashboard live, vẽ/sửa vùng cấm, cảnh báo vào vùng, lưu sự kiện | **Dùng được** (mặc định) | luôn bật |
| Phát hiện người + ByteTrack | Dùng được, **chưa cải tiến** (chỉ chỉnh tham số `configs/bytetrack_tuned.yaml`) | luôn bật |
| Pose estimation (keypoint) | **Đang làm**: chưa chốt model / chưa đánh giá | `features.pose: true` |
| Thiếu PPE theo người | **Đang làm**: model PPE đang so sánh ở `ppe_detect`; gán theo keypoint mới là bản khung | `features.ppe: true` |
| Té ngã | Model từ chuỗi keypoint (chép từ ppe_detect), chưa thử trên webcam thật | `features.fall: true` |
| Model 2: phương tiện + cảnh báo người gần xe | `models/vehicle.pt` = V1_vehicle n640 (8 lớp: máy xúc, xe ben, xe xúc lật, xe ủi, máy khoan, xe nâng, ô tô, xe cẩu; 6,4 ms trên 1660S; bản s960 mAP50-95 0,542 để dự phòng ở `models/vehicle_s960.pt`). Chưa có file thì tạm dùng model COCO | `features.vehicle: true` (không có nút trên dashboard) |

Mặc định chỉ chạy vùng cấm: detector thường (`pose.detector`, yolo11n như bản zone-monitor), điểm chân = giữa cạnh
dưới box. Bật `ppe` hoặc `fall` thì pose tự bật theo (cần keypoint). Bật thử không cần sửa file mặc định:
`--config configs/full.yaml` (bật cả ba), hoặc bật ngay trên dashboard (cột **Cài đặt** → **Áp dụng**).

## Cài đặt

**Máy mới (vd laptop demo)** – repo có sẵn model và clip mẫu, chỉ cần 3 bước:

1. Cài [Python 3.10+](https://www.python.org/downloads/) (tick *Add python.exe to PATH*), [Git](https://git-scm.com/download/win),
   [VS Code](https://code.visualstudio.com/) (+ extension *Python*).
2. PowerShell:
   ```powershell
   git clone https://github.com/quannguyenz5123-lang/safety_monitor.git
   cd safety_monitor
   powershell -ExecutionPolicy Bypass -File setup.ps1
   ```
   Repo private: lần đầu `git clone` mở trình duyệt đăng nhập GitHub. `setup.ps1` cài PyTorch (bản CUDA nếu có GPU
   NVIDIA, không thì bản CPU – chạy được nhưng chậm), thư viện, rồi kiểm tra model + clip.
3. VS Code → **File → Open Folder** → thư mục `safety_monitor` → **F5** (mục *Chạy* bên dưới). Cột **Cài đặt** →
   **Mô hình PPE** chọn `models/ppe.pt` (9 lớp, khuyên dùng, tự đặt imgsz 960) → tick Thiếu PPE → **Áp dụng**.

Cập nhật code mới: `git pull`. Vùng cấm, sự kiện, cài đặt (`data/`) là của từng máy, không đồng bộ qua git.

Model trong repo: `models/ppe.pt` (YOLO26n 960, 9 lớp, run `V3_tech_26n_960_all` của `ppe_detect`),
`models/ppe_yolo26s_960.pt` (bản v2 cũ 8 lớp, run `R_26s_960`, để so sánh),
`models/yolo11n.pt`, `models/yolo26n-pose.pt`; clip `data/clips/sample.mp4`.

**Máy đã có Python** (cài tay):

```bash
pip install -r requirements.txt     # Python 3.10+; có GPU NVIDIA thì cài PyTorch bản CUDA trước
```

Model trong `models/` (các file dưới đã có trong repo; model khác để ngoài git):

| File | Lấy ở đâu |
|---|---|
| `models/yolo11n.pt` | Detector người khi tắt pose (mặc định). Thiếu thì Ultralytics tự tải |
| `models/yolo26n-pose.pt` | Khi bật pose. Thiếu thì Ultralytics tự tải |
| `models/ppe.pt` | Model PPE mặc định, 9 lớp: `best.pt` của run `V3_tech_26n_960_all` (`ppe_detect`, imgsz 960). Thay bằng model khác cỡ thì sửa `ppe.imgsz` trong config |
| `models/ppe_yolo26s_960.pt` | Bản v2 cũ, 8 lớp (chỉ có `no_helmet`), run `R_26s_960`, để so sánh – chọn trên dashboard |

Dùng model PPE khác: `--ppe <đường_dẫn.pt|.onnx>` hoặc sửa `ppe.weights` trong config.

**Chạy nhanh hơn bằng TensorRT FP16** (GPU NVIDIA; GTX 1660S: ~20 → ~30 FPS, độ trễ 43 → 26 ms / frame):
- Model PPE: ô **Mô hình PPE** chọn dòng có ⚡ (`best_fp16.engine` của run v3, ppe_detect export sẵn).
- Model pose: export một lần trên chính máy chạy, dashboard tự dùng `models/yolo26n-pose.engine` khi có
  (`.engine` không vào git: mỗi GPU / máy phải export riêng, kể cả Jetson):
  `python -c "from ultralytics import YOLO; YOLO('models/yolo26n-pose.pt').export(format='engine', half=True, imgsz=640)"`
  (~7 phút trên 1660S). Không có file `.engine` thì chạy `.pt` như cũ.

## Chạy

### Trong VS Code (dễ nhất)

1. **File → Open Folder…** → `D:\projects\safety-monitor` (lần đầu cài extension *Python* nếu VS Code gợi ý).
2. **F5** (hoặc Ctrl+Shift+D → ▷ *Chạy dashboard*). VS Code hỏi 2 câu:
   - **Nguồn**: *Video mẫu* (`data/clips/sample.mp4`, tự lặp) hoặc *Webcam*. Video khác / RTSP đổi ngay trên
     dashboard (ô **Video** dưới khung camera).
   - **Ai xem**: *Chỉ máy này*, hoặc *Cả máy khác: Wi-Fi / hotspot / Tailscale* – điện thoại, laptop hội đồng phải
     nhập **mật khẩu** in ở terminal (tên đăng nhập gõ gì cũng được; chính laptop chạy server không bị hỏi).
3. Đợi model nạp (~10 s), trình duyệt tự mở dashboard. Terminal in địa chỉ (và địa chỉ LAN + mật khẩu nếu chọn
   "cả máy khác").
4. Bật **Thiếu PPE / Té ngã** ở cột **Cài đặt** → **Áp dụng**. Lần sau mở lại vẫn nhớ.

**Dừng**: **Shift+F5** (hoặc nút ■ đỏ trên thanh điều khiển). Chạy lại: **Ctrl+Shift+F5**. Quên dừng mà chạy
lần nữa thì server báo *"Cổng 8080 đang bận"* ngay – dừng bản cũ trước.

**Mật khẩu cho máy khác** – hai quyền, tự tạo lần đầu, lưu trong `data/` (không commit), lần sau dùng lại:

| Quyền | Mật khẩu | Được làm |
|---|---|---|
| Người xem | 6 số, `data/password.txt` | Xem video, cảnh báo, ảnh, tải CSV. Không thấy cột Cài đặt, nút Vẽ vùng cấm, đổi nguồn, dọn danh sách (server cũng chặn: 403) |
| Quản trị | 10 ký tự, `data/admin_password.txt` | Như trên + đổi cài đặt, vẽ vùng cấm, đổi nguồn, dọn danh sách |

Đưa hội đồng mật khẩu **người xem**. Laptop chạy server luôn là quản trị, không bị hỏi. Đổi mật khẩu: sửa file, hoặc
`--password` / `--admin-password`, hoặc `password:` / `admin_password:` trong `server:` của config.

**Xem từ xa bằng Tailscale** (không mở cổng router, điện thoại dùng 4G ở đâu cũng xem được, kết nối mã hoá):
1. Cài Tailscale trên laptop (tailscale.com/download) và trên điện thoại (App Store / CH Play), đăng nhập **cùng
   một tài khoản** (Google / Microsoft…).
2. F5 → chọn *Cả máy khác*. Terminal in thêm dòng `http://100.x.y.z:8080  (Tailscale…)`.
3. Điện thoại bật Tailscale (Connected) → mở địa chỉ đó (hoặc `http://<tên-laptop>:8080`), nhập mật khẩu.
4. Không vào được thì cho phép cổng 8080 trên card Tailscale (PowerShell *Run as Administrator*, một lần):
   `New-NetFirewallRule -DisplayName "Safety monitor Tailscale" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow -InterfaceAlias Tailscale`.

Cho **người khác** xem (máy hội đồng, bạn bè) – chọn một:
- **Share** (an toàn hơn): trang admin Tailscale (login.tailscale.com → Machines) → máy laptop → **Share…** → gửi link
  mời. Người nhận cài app Tailscale, đăng nhập tài khoản của họ, nhận lời mời → mở `http://100.x.y.z:8080`. Họ chỉ
  thấy đúng máy laptop.
- **Funnel** (không cần cài gì, có link `https://`): chạy dashboard với *Cả máy khác* (để bật mật khẩu), rồi trong
  PowerShell: `tailscale funnel 8080` → in ra `https://<tên-laptop>.<tailnet>.ts.net`, ai có link + mật khẩu đều mở
  được. Lần đầu Tailscale có thể yêu cầu bật Funnel/HTTPS trong trang admin (làm theo link nó in ra). Link công khai
  trên Internet: chỉ đưa **mật khẩu người xem**, tắt Funnel (`Ctrl+C`, hoặc `tailscale funnel reset`) ngay sau buổi demo.
  Qua Funnel thì kể cả truy cập "từ máy này" cũng phải nhập mật khẩu; chạy *Chỉ máy này* thì server từ chối (403).

**Không mở cổng (port forward) trên router**: dashboard chạy HTTP thường, mật khẩu không được mã hoá khi đi qua
Internet (Funnel/Tailscale thì đã mã hoá).

**Máy khác không vào được** (chọn "cả máy khác" mà điện thoại mở không lên): lần đầu Windows hỏi tường lửa thì
chọn **Allow**. Không thấy hỏi thì mở PowerShell *Run as Administrator* chạy một lần:
`New-NetFirewallRule -DisplayName "Safety monitor 8080" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow -Profile Private`.
Wi-Fi phải để **Private** (Settings → Network & internet → Wi-Fi → mạng đang dùng → Private network).
Lỡ bấm Cancel ở hộp thoại tường lửa thì Windows tạo rule **Block python.exe** (rule chặn thắng rule cho phép) – xoá:
`Get-NetFirewallRule -DisplayName "python.exe" | Where-Object Action -eq Block | Remove-NetFirewallRule`.

**Dùng hotspot của laptop** (Wi-Fi phòng demo chặn thiết bị nói chuyện với nhau, hoặc không có Wi-Fi): Settings →
Network & internet → Mobile hotspot → On, điện thoại kết nối vào hotspot đó, mở `http://192.168.137.1:8080`
(IP hotspot Windows luôn là 192.168.137.1; server in sẵn dòng này). Vẫn không vào được thì cho phép thêm riêng dải hotspot:
`New-NetFirewallRule -DisplayName "Safety monitor hotspot" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow -RemoteAddress 192.168.137.0/24`.

### Dòng lệnh

```bash
python -m dashboard.server                                  # webcam 0 -> http://127.0.0.1:8080
python -m dashboard.server --source data/clips/sample.mp4   # video (tự lặp)
python -m dashboard.server --source rtsp://user:pass@ip:554/...
python -m dashboard.server --host 0.0.0.0                   # máy khác trong LAN xem được (cần mật khẩu)
python run.py --source video.mp4 --show                     # không cần web: cửa sổ OpenCV (q để thoát)
python run.py --source video.mp4 --out out.mp4              # ghi video đã vẽ
```

Dừng: `Ctrl+C`. Đổi cổng: `--port 8090`. Bật đủ các phần ngay từ đầu (bỏ qua cài đặt đã lưu): `--config configs/full.yaml`.

Thử nhanh trên GTX 1660 Super khi bật đủ (yolo26n-pose + PPE yolo26n, 640): ~16 FPS, latency ~55 ms cho cả hai model + vẽ.
Muốn nhanh hơn: `ppe.every: 2` (PPE chạy cách frame), hoặc export TensorRT.

## Cách hoạt động

**Chống box trùng** (`monitor/postproc.py`, chép từ ppe-detect `src/postproc.py`; tắt bằng `ppe.postproc: false`):
YOLO26 / RT-DETR không chạy NMS nên có box ngón tay trong box bàn tay, 2 box áo lồng nhau, glove + no_glove trên cùng tay
→ NMS theo lớp (IoU 0,5) → bỏ box cùng lớp lồng ≥ 80% → cặp lớp trái nghĩa trên cùng vật chỉ giữ box conf cao hơn.

**Lọc PPE theo pose** (theo hướng *pose-guided* của Xiong & Tang 2021, *Automation in Construction* 130:103828 –
PPE chỉ hợp lệ ở đúng bộ phận cơ thể): (1) `ppe.limb_filter` – box `glove/no_glove` mà keypoint chi gần nhất là cổ chân
(và box giày gần cổ tay) bị bỏ, vì model hay nhận bàn chân trần là `no_glove`; (2) `ppe.show_unassigned: false` – chỉ
vẽ box gán được vào một người, box trên nền (chăn, khăn, đống quần áo) không hiện. Box đó vốn không tạo cảnh báo.
Ngoại lệ `ppe.unassigned_conf: 0.7`: box không gán được mà conf ≥ 0,7 vẫn vẽ (vd chỉ thấy cánh tay sát webcam, pose
không ra người; box rác trên nền ở 2 video phòng đều < 0,7).
**Làm mượt nhãn** (`ppe.smooth_s: 1.0`, `LabelSmoother`): mỗi (ID người, chỗ – đầu/thân/từng bàn tay/bàn chân) giữ
kết quả 1 s gần nhất, hiện lớp có tổng conf lớn nhất → hết lật glove ↔ no_glove từng frame. Clip Pexels 19832481
(153 frame): số lần lật nhãn áo 48 → 8, tay 11 → 5. Nhãn đã làm mượt là đầu vào luật cảnh báo PPE ở chế độ `classic`.
Thêm (2026-12-04): **hysteresis** (`smooth_margin: 1.5` – chỉ đổi nhãn khi lớp mới vượt 1,5× lớp đang hiện), cửa sổ áo
2 s (`smooth_body_s`), và **giữ box khi bị che** (`hold_s: 3`): chỗ mất box (tay đặt lên đầu, tay che mặt) mà keypoint còn
thấy → vẽ lại box cuối dời theo keypoint, nhãn ghi `(giu)` – bám theo pose thay cho Kalman. Pexels: lật áo 8 → 3, tay 5 → 3.
Đo 2026-12-02: video phòng 309 frame – 19 box trên frame không người → 0; clip Pexels 19832481 – bớt 18% box, 15 box
tay ở chân bị bỏ. Trị tận gốc cần train lại (thêm ~5% ảnh nền không người, khuyến nghị 0–10% của Ultralytics).

**Gán PPE theo keypoint** (`monitor/ppe.py`): box mũ ↔ mũi/mắt/tai, áo ↔ vai/hông, găng ↔ cổ tay, giày ↔ cổ chân.
Box PPE thuộc về người có keypoint của bộ phận nằm trong box (nới thêm một chút). Mỗi người: trạng thái từng mục
`ok` / `missing` / không biết (không thấy bộ phận → không báo, tránh báo nhầm khi bị che). Model không có lớp âm
(vd sơ đồ chỉ dương) thì "thấy bộ phận mà không có box dương" = thiếu.

**Chế độ luật** (`rules.mode` trong `configs/default.yaml`, đổi xong chạy lại dashboard):
- `measured` (mặc định, `monitor/measured.py` + `monitor/action.py`): PPE và té ngã theo đúng luật đã đo trong báo cáo
  (`infer.py --pose` của ppe_detect). Box PPE thuộc người có box chứa ≥ 50% diện tích nó; có box lớp âm là vi phạm; báo khi
  ≥ 5 trong 10 **lần bỏ phiếu** gần nhất là vi phạm; 1 sự kiện / người / bộ phận; nối lại ID khi mất dấu ≤ 1,5 s; té ngã bằng
  model `models/fall_down.joblib` (cần scikit-learn; thiếu thì tự lùi về luật góc và in `[warn]`). Làm mượt nhãn và gán
  theo keypoint ở trên chỉ còn để **vẽ**, không quyết định cảnh báo.
  Hai chỗ thêm so với `infer.py`: `vote_fps: 15` (chỉ PPE: bỏ phiếu tối đa 15 lần / giây, bằng nhịp đọc video lúc đo) và `reopen_s: 10`
  (hết vi phạm 10 s rồi vi phạm lại thì báo lại). Đặt cả hai = 0 thì sự kiện trùng `infer.py --pose --policy none`:
  45/45 trên 7 video, 52/52 trên 20 clip CAUCAFall (cùng file model PPE và pose .pt).
  Chấm bằng nhãn `analysis/ladder` (18 video, 16 vi phạm thật, 26s 960 FP16, đọc ở FPS gốc):

  | Luật | Báo nhầm | Bắt được |
  |---|---|---|
  | `measured` (mặc định, conf 0,25) | 26 | 13/16 |
  | `measured`, `vote_fps: 0` | 34 | 14/16 |
  | `classic` (conf 0,35) | 25 | 11/16 |
  | Báo cáo, mức D (video đọc ở 15 FPS) | 25 | 13/16 |
- `classic`: luật cũ theo giây, mô tả bên dưới. Vùng cấm và phương tiện luôn dùng luật này.

**Luật theo giây** (`monitor/rules.py`, tham số trong `configs/default.yaml` → `rules`): mỗi (người, loại) bật sự kiện khi điều
kiện đúng đủ `enter_s` giây với tỉ lệ frame đúng ≥ `ratio`, tắt khi không đúng liên tục `exit_s` giây (hoặc mất track).
- **Thiếu PPE** (classic): mục trong `ppe.required` (mặc định `helmet, hi_vis`; thêm `glove, shoe` nếu cần) ở trạng thái `missing`.
- **Vùng cấm**: điểm chân (trung bình cổ chân; không thấy thì giữa cạnh dưới box) nằm trong đa giác. Mặc định báo ngay.
  Điểm ngoài cạnh vùng ≤ `rules.zone.tol` (2% chiều cao khung) vẫn tính là trong: người đứng sát camera bị cắt ở mép
  dưới có điểm chân đúng mép ảnh, còn vùng vẽ tay thường hụt mép vài px → trước đây báo chập chờn.
  Hướng dẫn chạy có hình (cho người dùng / buổi demo): `docs/HUONG_DAN_CHAY.docx`.
- **Gần phương tiện** (model 2, `monitor/vehicles.py`): điểm chân nằm trong box xe nới thêm `rules.vehicle.margin`
  (30% mỗi cạnh); xe có box cao < `rules.vehicle.min_h` (10% khung) bị bỏ qua vì xe xa model bắt kém, hay nhầm. Model ở `vehicle.weights` (`models/vehicle.pt`, có `models/vehicle.engine` thì dùng TensorRT).
  - **Theo dõi xe qua frame** (ghép IoU, nhãn `V1`, `V2`… trên video): box dời / đổi cỡ > `move_on` (0,12 chiều cao xe
    mỗi giây) là **đang chạy** (cả máy xúc quay cần), < `move_off` là đứng yên. Gần xe đang chạy = **cảnh báo đỏ**;
    gần xe đứng yên = **mức nhẹ** (thẻ vàng, "(đứng yên)"), chỉ ghi nhận.
  - **Người lái / ngồi trên xe** không bị báo: box người nằm ≥ 70% trong box xe, điểm chân cao hơn đáy box xe > 25%
    chiều cao xe (không đứng dưới đất) và tư thế từ keypoint (`monitor/posture.py`, chép từ ppe_detect) **không phải
    "đứng"** (cabin che hông / gối -> không rõ -> vẫn tính là lái). Bỏ phiếu đa số 10 frame gần nhất theo từng người × xe.
    Người đứng trên xe lộ chân vẫn bị tính "gần xe".
  - Hạn chế: "gần" là **gần trong ảnh**, chưa phải mét (cần hiệu chỉnh mặt đất / homography mới đổi ra khoảng cách
    thật). Máy xúc đang đào tại chỗ (cần chuyển động) cũng tính là "đang chạy".
- **Té ngã** (classic): thân nghiêng > `torso_deg` (60°) so với phương đứng **và** khung keypoint rộng hơn cao (cúi nhặt đồ
  không bị tính vì chân vẫn đứng). Hạn chế: người nằm dọc hướng nhìn camera khó phát hiện.

**Sự kiện** (`monitor/events.py`): bảng `events` trong `data/events.db` (id, type `ppe|zone|fall`, detail
`no_helmet`/`Z1`/`fall`, track_id, thời điểm, thời lượng, ảnh `data/snapshots/`). Xuất CSV: `GET /api/events.csv`.

## Cài đặt trên dashboard

Cột **Cài đặt** bên trái (giao diện tiếng Việt, cùng tông màu với app Gradio của `ppe_detect`):
- Nút **VI / EN** góc phải trên để đổi ngôn ngữ giao diện (nhớ lựa chọn trong trình duyệt).
- Ô **Video** dưới khung camera: đổi nguồn ngay khi đang chạy (file trong `sources.dirs` của config, mặc định
  `data/clips`; *Webcam (0)*; *Nhập đường dẫn / rtsp…*). Đổi nguồn: sự kiện đang mở kết thúc, ID người đếm lại,
  vùng cấm của cảnh cũ bị bỏ (vẽ lại cho cảnh mới). API: `GET /api/sources`, `PUT /api/source {"source": ...}`.
- **Phóng to** trong khung video: lăn chuột (phóng quanh con trỏ, tối đa 8×), kéo để di chuyển, nhấp đúp hoặc nút
  **1×** để về khung đầy đủ; nút − / + ở góc dưới. Chỉ phóng phần hiển thị, model vẫn chạy trên frame đầy đủ.
- Khung video chỉ vẽ box PPE (tên lớp + conf) và nhãn đỏ `#ID <vi phạm>` cạnh box vi phạm; box người + khung
  xương ẩn (pose vẫn chạy ngầm để gán PPE cho từng người; `SHOW_PERSON = True` trong `monitor/draw.py` để hiện).
- **Ảnh sự kiện** (cột Cảnh báo, bấm để phóng): cắt quanh người vi phạm trên frame sạch, chỉ vẽ người đó (box đỏ,
  `#ID IN Z1` / `#ID NO_HI_VIS`), box PPE của người đó và vùng cấm → biết ai vào vùng / thiếu PPE.
- **Kiểm tra**: bật/tắt *Thiếu PPE*, *Té ngã* (vùng cấm luôn bật; model xe chỉ bật trong config bằng `features.vehicle: true`). Bật PPE hoặc té ngã thì pose tự bật.
- **Mô hình PPE**: chọn file trong `models/` hoặc một run của `ppe_detect` (đọc từ `ppe.runs_dir`, xếp theo mAP50-95
  ppe9 test, run cũ: ppe8 test). Run train ở 960/1280 tự dùng đúng cỡ ảnh đó khi suy luận.
- **Mục PPE bắt buộc**: mũ, áo phản quang, găng tay, giày kín (mục model không có lớp thì bị khoá).
- **Ngưỡng**: conf box PPE, conf phát hiện người, conf phương tiện.
- Bấm **Áp dụng**: đổi ngay khi đang chạy (đổi model mất vài giây; bật/tắt pose thì ID người bắt đầu lại).
  Cài đặt lưu ở `data/settings.json` và được dùng lại khi chạy **không** có `--config` / `--ppe`. Xoá file đó để về mặc định.

## Vẽ vùng cấm

Trên dashboard bấm **Vẽ vùng cấm**: click thêm điểm, click lại điểm đầu để đóng vùng, kéo điểm để di chuyển, click
lên cạnh để chèn điểm, chuột phải xoá điểm/vùng, `Z` hoàn tác, `Enter` lưu, `Esc` huỷ. Lưu ở `data/zones.json`
(toạ độ chuẩn hoá 0..1, đổi độ phân giải vẫn đúng). Đọc được `zone.json` của bản zone-monitor cũ.

## API

Tài liệu tự sinh tại `/docs`.

| Endpoint | Mô tả |
|---|---|
| `GET /api/status` | Người trong khung (box, PPE, cảnh báo), cảnh báo đang diễn ra, FPS, latency |
| `GET /api/events?limit=50&type=ppe` | Sự kiện gần nhất (`type`: `ppe`, `zone`, `fall`; `session=true`: chỉ phiên hiện tại + sự kiện đang diễn ra) |
| `POST /api/events/new-session` | Nút dọn danh sách (biểu tượng thùng rác): phiên mới, đếm lại từ 0; DB/CSV vẫn giữ đủ |
| `GET /api/me` | Quyền của người đang xem: `admin` hoặc `viewer` (máy khác nhập mật khẩu người xem: chỉ được GET) |
| `GET /api/events.csv` | Xuất toàn bộ sự kiện |
| `GET /api/events/stream` | Server-Sent Events: `alarm_start`, `alarm_end`, `status` (mỗi 0,5 s) |
| `GET /api/events/{id}/snapshot.jpg` | Ảnh lúc bắt đầu sự kiện |
| `GET` / `PUT /api/zones` | Đọc / ghi vùng: `{"zones": [[[x, y], ...], ...]}` |
| `GET /api/models` | Model PPE chọn được (`models/*.pt` + run trong `ppe.runs_dir`, kèm mAP, imgsz) |
| `GET` / `PUT /api/settings` | Bật/tắt PPE / té ngã, model PPE, ngưỡng, mục bắt buộc – đổi ngay khi đang chạy |
| `GET /video` | Video MJPEG đã vẽ |

`--webhook URL`: tự POST JSON mỗi khi bắt đầu / kết thúc sự kiện.

## Đánh giá cảnh báo thiếu mũ trên video CMOT

[CMOT](https://github.com/XZ-YAN/CMOT-Dataset) (Yan et al. 2024, J. Comput. Civ. Eng., CC BY-NC 4.0 – chỉ nghiên
cứu phi thương mại, không commit video) gồm 100 video công trường, nhãn theo track: `people-helmet` /
`people-no-helmet` (box cả người). Tải từ link Alibaba Cloud Drive trong README của CMOT rồi giải nén, vd `D:/datasets/CMOT`.

```bash
python tools/cmot_eval.py list   --cmot D:/datasets/CMOT                    # kiểm tra tìm đủ video + fps
python tools/cmot_eval.py videos --cmot D:/datasets/CMOT --draw_gt          # -> data/clips/cmot/*.mp4 (demo dashboard)
python tools/cmot_eval.py eval   --cmot D:/datasets/CMOT --subset test      # -> data/cmot_eval/<thời_gian>/
python tools/cmot_eval.py eval   --cmot D:/datasets/CMOT --names <video> --max_frames 300 --save_video   # thử nhanh
```

Chấm theo **người** (đúng cách hệ thống báo động): người dự đoán ghép với người GT theo IoU; người vi phạm = track GT
không mũ ≥ `--min_s` giây (mặc định 1 s). Mỗi cảnh báo `no_helmet` là TP / FP (người có mũ hoặc không ghép được) /
trùng (người đã được báo, do đổi ID) / bỏ qua. Ghi `summary.json` (P, R, F1 theo người, F1 tính cả trùng là sai,
độ trễ báo, P/R/F1 theo frame), `per_video.csv`, `alerts.csv` (từng cảnh báo + kết quả). Video CMOT tới 2460 px,
người nhỏ: thử `--imgsz 960`/`1280`; `--min_h 40` để bỏ người quá nhỏ (đầu không đủ pixel để nhìn mũ).
fps lấy từ `seqinfo.ini` / file video, không có thì `--fps` (bảng fps từng video có trong README của CMOT).

## Cấu trúc

```
configs/default.yaml        mọi tham số (model, ngưỡng, luật, đường dẫn); ghi đè bằng --config <file.yaml>
configs/bytetrack_tuned.yaml  ByteTrack chỉnh để ít đổi ID (new_track_thresh 0.6, track_buffer 90)
monitor/core.py             Engine: người + track (+ pose) -> PPE -> gán -> luật -> vẽ -> sự kiện
monitor/ppe.py              model PPE + gán box PPE cho người theo keypoint
monitor/vehicles.py         model 2: phát hiện phương tiện + luật người ở gần xe
monitor/measured.py         luật giống bản đo trong báo cáo (rules.mode: measured)
monitor/action.py           model té ngã / nằm từ chuỗi keypoint
monitor/rules.py            Debouncer (bật/tắt có độ trễ), điểm chân, phát hiện nằm/té
monitor/zones.py            đọc/ghi/vẽ vùng cấm
monitor/events.py           SQLite + ảnh chụp
monitor/draw.py             vẽ box, khung xương, nhãn
dashboard/server.py         FastAPI: MJPEG, SSE, REST API
dashboard/settings.py       danh sách model PPE chọn được + lưu cài đặt (data/settings.json)
dashboard/web/index.html    giao diện
run.py                      chạy không cần web (cửa sổ / ghi video)
tools/cmot_eval.py          video CMOT -> mp4 demo + chấm cảnh báo thiếu mũ theo người
data/                       (không commit) zones.json, events.db, snapshots/, clips/
models/                     (không commit) yolo11n.pt, yolo26n-pose.pt, ppe.pt
```

Nguồn: phần vùng cấm + dashboard lấy từ dự án zone-monitor (`Desktop\theis`, commit 39ba044); ý tưởng luật theo
track từ `ppe_detect/src/pipeline`.
