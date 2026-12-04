# 本机 YOLO 检测训练。参数会原样传给 train_detect.py。
# 只导出数据集： .\scripts\train_detect.ps1 --images <图片目录> --meta <sample_meta.csv> --export-only
# 训练：         .\scripts\train_detect.ps1 --images <图片目录> --meta <sample_meta.csv> --epochs 30 --device cpu
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
py -3.11 "$PSScriptRoot\train_detect.py" @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
