# MIE ONNX Runtime：CPU 与 GPU 安装

`onnxruntime` 与 `onnxruntime-gpu` 使用相同的 Python 导入名 `onnxruntime`，**同一虚拟环境里只能安装其中一种**。

## CPU（默认）

在仓库根目录、使用 MIE 实际启动所用的解释器：

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[onnx]'
.\.venv\Scripts\python.exe -c "import onnxruntime as ort; print(ort.__version__); print(ort.get_available_providers())"
```

未设置 `MIE_DETECTOR_DEVICE` / `MIE_LAYOUT_DEVICE` 时，YOLO 与 ONNX 版式模型均使用 CPU。

## GPU（例如 RTX 4090）

建议新建隔离虚拟环境，避免继承系统里的 CPU 版 wheel（`启动.cmd` 在缺环境时可能带 `--system-site-packages` 创建 `.venv`）：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[onnx-gpu]'
.\.venv\Scripts\python.exe -m pip show onnxruntime-gpu
.\.venv\Scripts\python.exe -c "import sys, onnxruntime as ort; print(sys.executable); print(ort.__version__); print(ort.get_available_providers())"
nvidia-smi
```

按本机驱动、CUDA、cuDNN 对照 [ONNX Runtime CUDA 依赖表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) 选择可安装的 ORT 版本。

## 设备环境变量

| 变量 | 默认 | 含义 |
|------|------|------|
| `MIE_DETECTOR_DEVICE` | `cpu` | YOLO 检测：`cpu` 或 `cuda` |
| `MIE_LAYOUT_DEVICE` | `cpu` | ONNX 版式：`cpu` 或 `cuda`（NPZ 版式不受影响） |
| `MIE_ONNX_CUDA_DEVICE_ID` | `0` | 进程内 CUDA 设备编号 |

`cuda` 表示优先 CUDA；EP 不可用、会话构建/预热失败时会**启动阶段一次性回退 CPU**（原因写入初始化日志）。修改环境变量后需重启 MIE 进程。

首轮灰度示例（仅 YOLO CUDA）：

```powershell
$env:MIE_DETECTOR_DEVICE = 'cuda'
$env:MIE_LAYOUT_DEVICE = 'cpu'
$env:MIE_ONNX_CUDA_DEVICE_ID = '0'
& '.\启动.cmd'
```

回滚：将有问题的变量设为 `cpu` 并重启，或换回仅安装 `.[onnx]` 的 CPU 环境。