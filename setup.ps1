# Cai dat tren may moi (laptop demo). Chay trong thu muc repo:
#   powershell -ExecutionPolicy Bypass -File setup.ps1
# Lam: kiem tra Python 3.10+ -> cai PyTorch (ban CUDA neu co GPU NVIDIA) -> cai thu vien -> kiem tra model + clip mau.
# Chay lai bao nhieu lan cung duoc (cai roi thi bo qua).
Set-Location $PSScriptRoot

function Fail($msg) { Write-Host "`n[LOI] $msg" -ForegroundColor Red; exit 1 }
function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }

Step "Python"
$v = ""
try { $v = (& python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null) } catch {}
if (-not $v -or [version]$v -lt [version]"3.10") {
    Fail "Can Python 3.10 tro len (dang co: '$v'). Tai o python.org/downloads, khi cai nho tick 'Add python.exe to PATH', roi mo lai PowerShell."
}
Write-Host "Python $v"

Step "PyTorch"
$gpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
$torch = (& python -c "import torch; print(torch.cuda.is_available())" 2>$null)
if (-not $torch -or ($gpu -and $torch -ne "True")) {
    if ($gpu) {
        Write-Host "Co GPU NVIDIA -> cai PyTorch ban CUDA 12.6 (~2.5 GB, vai phut)"
        & python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126
    } else {
        Write-Host "Khong thay GPU NVIDIA -> cai PyTorch ban CPU (chay duoc nhung cham, ~3-8 FPS)"
        & python -m pip install --upgrade torch torchvision
    }
    if ($LASTEXITCODE -ne 0) { Fail "Cai PyTorch khong thanh cong (xem loi o tren; thuong do mang)." }
} else {
    Write-Host "Da co PyTorch (GPU: $torch)"
}

Step "Thu vien (requirements.txt)"
& python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Fail "Cai thu vien khong thanh cong (xem loi o tren)." }

Step "Model + clip mau"
$need = "models/ppe.pt", "models/ppe_yolo26s_960.pt", "models/yolo11n.pt", "models/yolo26n-pose.pt", "data/clips/sample.mp4"
$miss = $need | Where-Object { -not (Test-Path $_) -or (Get-Item $_).Length -lt 100000 }
if ($miss) { Fail ("Thieu file: " + ($miss -join ", ") + ". Chay 'git pull' (repo co san cac file nay).") }
Write-Host "Du: $($need -join ', ')"

Step "Kiem tra"
& python -c "import torch, ultralytics, cv2, fastapi, uvicorn, yaml; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'khong (CPU)'); print('ultralytics', ultralytics.__version__)"
if ($LASTEXITCODE -ne 0) { Fail "Import thu vien loi (xem o tren)." }

Write-Host "`nXONG. Chay dashboard:" -ForegroundColor Green
Write-Host "  VS Code: File -> Open Folder -> thu muc nay -> F5 (lan dau cai extension Python neu VS Code goi y)"
Write-Host "  Hoac:    python -m dashboard.server --source data/clips/sample.mp4"
Write-Host "  Model khuyen dung: cot Cai dat -> Mo hinh PPE -> models/ppe_yolo26s_960.pt -> Ap dung"
