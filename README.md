# Local Multimodal Document Agent

这是我用 LangChain 搭建的本地文档问答项目。v0.1 先把环境安装、模型加载、文档解析和接口调用串起来，方便后续继续开发。

文档解析使用 SoMark OXR，回答生成使用 LiquidAI LFM3-Omni-2B。支持上传 PDF、图片、TXT 和 Markdown，也可以直接在命令行调用。模型权重下载到本地后，推理通过本地进程执行。

## 处理流程

PDF 按页转成图片，图片交给 OXR 提取文本。TXT 和 Markdown 直接读取。提取的文本按段落拆分，超长段落按 4000 字符拆分并保留 200 字符重叠，根据问题选取相关段落，再通过 LangChain Runnable 调用 LFM3 生成回答。返回结果包含文档名和材料编号。

FastAPI 和命令行共用同一套处理逻辑。服务默认绑定本机 8000 端口，使用单进程运行，模型推理请求在进程内顺序执行。

## 开发环境

本次部署使用以下环境。

| 项目 | 版本或配置 |
| --- | --- |
| 系统 | Ubuntu 22.04 |
| Python | 3.12.16 |
| 环境管理 | Miniconda |
| 显卡 | NVIDIA RTX 3090，24 GB |
| PyTorch | 2.15.0 |
| Transformers | 5.24.0 |

Python 依赖版本保存在 requirements.lock.txt，模型提交保存在 model-revisions.json。

## 安装

先安装 Miniconda，进入项目根目录。

```bash
bash scripts/setup.sh
conda activate "$PWD/.conda-env"
```

脚本默认使用 ~/miniconda3/bin/conda，环境创建在项目的 .conda-env 目录。如果 Miniconda 安装在其他位置，可以指定路径。

```bash
CONDA_EXE=/path/to/miniconda3/bin/conda bash scripts/setup.sh
```

## 下载模型

```bash
export HF_HOME="$PWD/.cache/huggingface"
export HF_MODULES_CACHE="$PWD/.cache/modules"
python scripts/download.py
```

下载完成后目录结构如下。

```text
models/
├── OXR-1.0/
└── LFM3-Omni-2B/
```

下载脚本使用 model-revisions.json 中的提交版本，下载中断后可以重新运行。加载模型会执行检查点中的官方自定义代码。

## 启动 API

```bash
bash scripts/serve.sh
```

浏览器打开 http://127.0.0.1:8000/docs 可以查看 Swagger 并上传文档。

健康检查。

```bash
curl http://127.0.0.1:8000/health
```

文档问答。

```bash
curl --fail-with-body http://127.0.0.1:8000/ask \
  -F 'file=@examples/policy.txt' \
  -F 'question=等待期内意外住院能报销吗？'
```

PDF 调用。

```bash
curl --fail-with-body http://127.0.0.1:8000/ask \
  -F 'file=@examples/policy.pdf' \
  -F 'question=文档中是否约定了意外住院等待期？'
```

/ask 接收 multipart/form-data，file 为文档，question 为问题。支持 txt、md、pdf、png、jpg、jpeg、webp，单文件上限 20 MB，文本文件使用 UTF-8 编码。参数和无效文档返回 422，不支持的文件类型返回 415，超限文件返回 413。返回 answer、chunks 和 source 字段。/health 用于检查服务进程，模型在处理请求时加载。

模型目录默认是项目根目录下的 models，也可以通过 MODEL_DIR 环境变量指定绝对路径。

## 命令行

```bash
document-agent examples/policy.txt "等待期内意外住院能报销吗？"
document-agent examples/policy.pdf "文档中是否约定了意外住院等待期？" --output output/answer.json
```

使用其他模型目录时加上 --models /absolute/path/models。

## 测试

仓库内的保险条款和图片均为开发测试样例。

```bash
python -m pytest -q
python -m pip check
python scripts/smoke.py
```

pytest 检查段落处理、检索、模型目录隔离、接口参数、异常清理和 CLI 防覆盖。smoke.py 使用真实权重执行 OCR、文本生成和图片理解。首次运行前需要先下载模型。

本机已运行文本、PDF 和图片的端到端调用。接口实际部署记录和调用结果放在 examples/results。

## 项目结构

```text
src/document_agent/
├── api.py          # FastAPI 上传与问答接口
├── cli.py          # 命令行入口
├── service.py      # 文档解析与问答流程
├── pipeline.py     # LangChain 检索与生成链
└── models.py       # OXR、LFM3 模型适配
scripts/
├── setup.sh        # 创建环境、安装依赖
├── download.py     # 下载固定提交的模型
├── serve.sh        # 启动本地服务
└── smoke.py        # 真实模型调用测试
tests/
examples/
```

## 常见启动问题

运行 nvidia-smi 确认驱动可用，再检查 Python 中的 CUDA。

```bash
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

如果提示缺少 model.safetensors，检查模型目录并重新运行下载脚本。下载需要访问 Hugging Face，连接失败时检查本机网络和代理。服务处理失败的具体异常会写入启动终端。

## 上游项目

模型和上游代码使用各自的许可证，文件随权重一起下载。

- [LiquidAI LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B)
- [SoMark OXR](https://github.com/SoMarkAI/OXR)
- [OXR-1.0 权重](https://huggingface.co/SoMarkAI/OXR-1.0)

## 源码打包

```bash
python scripts/package.py
```

压缩包生成在 dist 目录，包含源码、脚本、测试和调用样例。解压后进入项目目录，从安装步骤开始即可。
