# 服务器安装 PaddleOCR 3.8（与 2.8.1 并存）

## 你需要先提供 / 确认的信息

| 项 | 说明 |
|----|------|
| **操作系统** | Linux x86_64（用 `install-server-ocr38.sh`）或 Windows（用 `install-server-ocr38.ps1` + `start-ocr.cmd`） |
| **Python** | 3.9–3.12，推荐 **3.11**；路径如 `/usr/bin/python3.11` |
| **部署目录** | 例如 `/opt/mie-ocr38`，把整个 `ocr_service` 文件夹拷进去 |
| **监听** | 默认 `0.0.0.0:8219`（**不要占用现有 8199**） |
| **CPU / GPU** | 默认 **CPU**；若 GPU 需说明 **CUDA 11.8 还是 12.6**（与驱动一致） |
| **网络** | 能 `pip` 下载；首次 OCR 能下模型（或提前离线拷 `models/`） |
| **防火墙** | 若 MIE 在别的机器，放行 **8219** 到工位 IP |
| **运行用户** | 如 `mie`，与现有 2.8.1 进程用户可相同，但 **venv 必须不同** |

不必提供现有 2.8.1 的安装路径——**不要动那套环境**即可。

## 一键安装（Linux）

```bash
# 1. 上传本目录到服务器，例如 /opt/mie-ocr38
cd /opt/mie-ocr38

# 2. 安装（交互式）
chmod +x install-server-ocr38.sh start-ocr.sh
./install-server-ocr38.sh

# 或非交互 CPU：
OCR_DEVICE=cpu OCR_PORT=8219 OCR_HOST=0.0.0.0 ./install-server-ocr38.sh
```

### GPU 示例

```bash
CUDA_VARIANT=cu118 OCR_DEVICE=gpu OCR_PORT=8219 ./install-server-ocr38.sh
```

## 启动与验证

```bash
# 前台
OCR_HOST=0.0.0.0 OCR_PORT=8219 ./start-ocr.sh

# 或 systemd（安装脚本可选写入）
sudo systemctl enable --now mie-ocr38
curl -sS http://127.0.0.1:8219/health | python3 -m json.tool
```

## MIE 切换

```bash
export MIE_OCR_BASE_URL=http://192.168.2.33:8219
export MIE_OCR_SIGNATURE=paddleocr-3.8.0-v6-small-cpu-r1
```

旧线对照：`http://192.168.2.33:8199` + `paddleocr-site-v1`。

## 本目录文件

| 文件 | 作用 |
|------|------|
| `install-server-ocr38.sh` | Linux 一键安装 |
| `install-server-ocr38.ps1` | Windows 一键安装 |
| `start-ocr.sh` / `start-ocr.cmd` | 启动 HTTP 服务 |
| `ocr_service.py` | 服务实现 |
| `requirements-service.txt` | FastAPI 等 |