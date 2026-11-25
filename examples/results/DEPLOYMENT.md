# 部署与调用记录

本机验证日期为 2026-11-24。

- Ubuntu 22.04，Miniconda，Python 3.12.16
- NVIDIA RTX 3090 24 GB
- OXR-1.0 和 LFM3-Omni-2B 权重已下载并完成本地加载
- scripts/smoke.py 真实 OCR、文本生成和图片理解调用通过
- FastAPI GET /health 返回 HTTP 200
- 同一服务进程内 TXT、PDF、PNG 上传问答均返回 HTTP 200
- document-agent 命令行调用通过
- pytest 执行通过，32 passed
- pip check 执行通过

health.json、text-response.json、pdf-response.json、png-response.json 和 cli-response.json 为实际调用结果。
HTTP 验证服务绑定 127.0.0.1:8765，验证完成后已关闭。默认启动端口仍为 8000。
