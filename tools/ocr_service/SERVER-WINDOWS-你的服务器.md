# Windows 服务器部署（已按你的环境写好默认值）

| 项 | 你的环境 |
|----|----------|
| 系统 | Windows 64 位 |
| Python | `C:\Users\PC\AppData\Local\Programs\Python\Python311\python.exe` |
| GPU | RTX 4090，驱动 610.x（用 Paddle **cu126** GPU 包，与 CUDA 12 运行时兼容） |
| 目录 | `D:\soft\paddleocr3.8.0` |
| 端口 | **8219**（2.8.1 继续 **8199**） |
| 开机启动 | 计划任务 `MIE-PaddleOCR-38` |

---

## 第一步：拷贝文件

把本仓库 **`tools\ocr_service` 整个文件夹**里的内容拷到服务器  
`D:\soft\paddleocr3.8.0\`  
（需包含 `ocr_service.py`、`install-server-ocr38.ps1`、`start-ocr-server.cmd` 等）

## 第二步：一键安装（管理员 PowerShell）

```powershell
cd D:\soft\paddleocr3.8.0

powershell -ExecutionPolicy Bypass -File .\install-server-ocr38.ps1 `
  -PythonExe 'C:\Users\PC\AppData\Local\Programs\Python\Python311\python.exe' `
  -Device gpu `
  -CudaVariant cu126 `
  -Port 8219 `
  -RegisterAutoStart `
  -AddFirewallRule
```

- `-RegisterAutoStart` 会写开机计划任务（需管理员）。
- `-AddFirewallRule` 放行入站 TCP **8219**（工位机访问需要）。

若 **GPU 装失败**（wheel 或 CUDA 不匹配），改用 CPU 先接通：

```powershell
powershell -ExecutionPolicy Bypass -File .\install-server-ocr38.ps1 -Device cpu -RegisterAutoStart -AddFirewallRule
```

## 第三步：验证

```powershell
# 若刚装完未重启，可手动测自启脚本
Start-ScheduledTask -TaskName 'MIE-PaddleOCR-38'
Start-Sleep -Seconds 20
Invoke-RestMethod http://127.0.0.1:8219/health | ConvertTo-Json -Depth 5
```

应看到 `"status": "ready"`，GPU 时 `device` 相关以 health 为准。

前台调试（有窗口、看日志）：

```powershell
cd D:\soft\paddleocr3.8.0
.\start-ocr-server.cmd
```

## 第四步：MIE 指向

```
MIE_OCR_BASE_URL=http://192.168.2.33:8219
MIE_OCR_SIGNATURE=paddleocr-3.8.0-v6-small-cpu-r1
MIE_OCR_HTTP_TRANSPORT=binary

工位 MIE 默认以 **JPEG 二进制** `POST /api/ocr`（无 Base64 JSON）；需将本目录更新版 `ocr_service.py` 同步到服务器并重启 8219 服务后生效。未升级前 MIE 会自动回退 JSON。
```

旧线不变：`http://192.168.2.33:8199` + `paddleocr-site-v1`。

## 运维

| 操作 | 命令 |
|------|------|
| 看日志 | `D:\soft\paddleocr3.8.0\logs\ocr38-YYYYMMDD.log` |
| 手动启任务 | `Start-ScheduledTask -TaskName 'MIE-PaddleOCR-38'` |
| 取消开机启 | `Unregister-ScheduledTask -TaskName 'MIE-PaddleOCR-38' -Confirm:$false` |
| 查进程 | `Get-NetTCPConnection -LocalPort 8219` |

**不要**在 2.8.1 的原 Python 环境里 `pip install paddleocr==3.8.0`。