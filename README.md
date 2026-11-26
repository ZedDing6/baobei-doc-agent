# OmniAlign Lab · 学习路线 v0.2

我用这个项目研究 LFM3-Omni 的多模态融合与对齐，把模态输入、模型内部计算、SFT、GRPO 和检查点推理放在同一个本地工程中。代码采用 PyTorch 和 Transformers，训练使用原生 PyTorch LoRA。

Conda 环境名为 omni-align，路径为 ~/miniconda3/envs/omni-align。VS Code 已配置该解释器。

学习与逐步调试清单见 [学习路线](docs/LEARNING_PATH.md)。工程应用路线使用独立的 omni-align-engineering 项目和环境。

## 修订与调试入口

原生 PyTorch 第一版已保存在 GitHub train 分支历史中。本地 v0.2 保留这条训练主线。模型来源、官方参考及项目适配说明见 [核对记录](docs/REFERENCE_REVIEW.md)。

项目移动位置后，从当前项目根目录执行一次下面的安装命令，将环境的源码引用绑定到新位置。

~~~bash
conda activate omni-align
python -m pip install --no-build-isolation --no-deps -e .
python -c 'import omni_align; print(omni_align.__file__)'
~~~

用 VS Code 打开当前项目根目录，第一轮按 F5 选择“01 — 文本输入到文本输出”，再依次查看图片、音频和视频入口。训练从“07 — SFT 缩小架构 CPU”开始，每次创建新的 outputs/debug-runs/run-* 目录。

建议依次观察 Processor 输入、占位符 token、编码器输出、投影结果、语言主干输出，再进入 labels / loss / backward。

## 安装与启动

在项目根目录执行。

~~~bash
bash scripts/setup.sh
conda activate omni-align
export HF_HOME="$PWD/.cache/huggingface"
export HF_MODULES_CACHE="$PWD/.cache/modules"
python scripts/download.py
python scripts/prepare_training_data.py
~~~

setup.sh 创建或复用独立的 Python 3.12 环境。依赖版本记录在 requirements.lock.txt。模型使用 model-revisions.json 固定的官方提交，推理和训练从本地模型目录加载。

## 哪些文件负责什么

| 文件 | 用途 |
| --- | --- |
| models/LFM3-Omni-2B/config.json | 模型维度、层数、特殊 token 和子模块配置 |
| models/LFM3-Omni-2B/configuration_lfm3_omni.py | 多模态架构配置类 |
| models/LFM3-Omni-2B/modeling_lfm3_omni.py | 模态融合、文本和语音损失、生成状态机 |
| models/LFM3-Omni-2B/modeling_lfm3.py | 语言主干，包含卷积与注意力层 |
| models/LFM3-Omni-2B/modeling_lfm3_vl.py | 视觉编码器 |
| models/LFM3-Omni-2B/processing_lfm3_omni.py | 对话模板、媒体占位符展开与输入组装 |
| models/LFM3-Omni-2B/feature_extraction_lfm3_omni.py | 音频特征提取 |
| models/LFM3-Omni-2B/modeling_liquid_codec.py | 波形与音频码转换 |
| src/omni_align/data.py | 数据与媒体读取、assistant 标签掩码 |
| src/omni_align/runtime.py | 加载模型、缩小架构、原子保存检查点 |
| src/omni_align/lora.py | 注意力和模态投影层的 LoRA、冻结参考策略 |
| src/omni_align/objectives.py | 奖励、组内优势、回答 token 概率和 GRPO 损失 |
| src/omni_align/train.py | SFT / GRPO 主循环与训练恢复 |
| src/omni_align/infer.py | 加载训练适配器进行推理 |
| scripts/debug_omni.py | 八种多模态调用链，记录张量形状并检查反向传播 |
| scripts/check_training.py | CPU 缩小架构的更新、恢复、推理与多模态训练检查 |
| scripts/check_gpu.sh | 完整权重的 GPU 训练验收 |
| scripts/prepare_training_data.py | 生成图片、音频和视频帧样例 |
| configs/ | SFT、GRPO 和执行检查配置 |
| data/ | JSONL 数据与合成媒体 |
| .vscode/launch.json | VS Code 调试入口 |

模型架构源码随 download.py 下载。修改架构时编辑 models 目录中的对应文件，核对配置与权重形状后重新启动进程。

## 主流程

~~~mermaid
flowchart TD
    D[JSONL 对话和媒体] --> P[Processor 展开模态占位符]
    P --> V[视觉 / 音频编码器]
    V --> A[模态投影层 + LoRA]
    A --> M[LFM3 语言主干 + LoRA]
    T[文本 embedding] --> M
    M --> S{训练方式}
    S -->|SFT| L[assistant 文本与语音标签]
    L --> CE[文本交叉熵 + 可选语音损失]
    S -->|GRPO| G[同一问题采样多个文本回答]
    G --> R[奖励和组内优势]
    R --> Q[当前 / 旧 / 冻结参考策略概率]
    Q --> RL[裁剪策略目标 + KL]
    CE --> B[反向传播]
    RL --> B
    B --> O[梯度裁剪与 AdamW 更新]
    O --> C[保存适配器、参考策略、优化器和 RNG]
    C --> I[恢复训练 / 检查点推理]
~~~

默认冻结原始权重，在语言主干注意力的 q_proj、v_proj 上训练 LoRA。adapt_projectors=true 时，也会训练视觉和音频投影层 linear_1、linear_2 的 LoRA，进行联合适配。编码器保持冻结。

## 检查执行链路

~~~bash
python scripts/debug_omni.py
python scripts/check_training.py --media
python -m pytest -q
bash scripts/check_gpu.sh
~~~

debug_omni.py 使用完整权重，输出 reports/omni-debug/trace.json 和 WAV。check_training.py 使用缩小的官方架构，在 CPU 上检查实际参数更新、逐位一致的断点恢复、GRPO 初始化与多模态 SFT。check_gpu.sh 使用完整权重和 CUDA，生成 GPU 验收结果。

合成媒体用于检查输入、输出和训练执行。视频入口接收预解码 NPY 帧数组，容器文件需要先转换为帧数组。

## SFT

~~~bash
python -m omni_align.train --config configs/sft.json
python -m omni_align.train --config configs/sft_multimodal.json
~~~

第一份配置使用文本数据，第二份使用图片、音频、视频和语音目标。训练前执行 prepare_training_data.py。

每行 JSONL 包含 messages，最后一条是 assistant 回答。本版本监督最后一轮 assistant，前面的消息作为上下文。示例格式如下。

~~~json
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4."}]}
~~~

多模态 content 为列表，path 相对 JSONL 所在目录。

~~~json
{"messages":[{"role":"user","content":[{"type":"image","path":"red.png"},{"type":"text","text":"What color is this?"}]},{"role":"assistant","content":"Red."}]}
~~~

音频使用 type=audio 和 WAV 路径，程序转为单声道并重采样到 16 kHz。视频使用 type=video、NPY 路径和 fps，数组形状为 [帧数,高度,宽度,3]。行数据上设置 soundtrack=true 时，视频和紧随其后的音频按时间交错。

语音目标使用 assistant content 中的 audio_out，波形重采样到 24 kHz，并构造 audio_out_codes 和 audio_labels。multimodal.jsonl 的最后一行提供样例。

## GRPO

~~~bash
python -m omni_align.train --config configs/grpo.json --init outputs/sft/latest.pt
~~~

grpo.json 使用完整答案精确匹配奖励。数据行提供 answer，回答 strip 后与 answer 比较，奖励为 0 或 1。任务奖励可以直接在 objectives.reward 中修改。

grpo_smoke.json 使用显式长度奖励，检查采样、优势和参数更新。

~~~bash
python -m omni_align.train --config configs/grpo_smoke.json --init outputs/sft/latest.pt
~~~

每组逐个采样，再计算旧策略概率、裁剪策略目标与 KL。参考策略固定为本次 GRPO 初始化时的适配器快照，从 SFT 初始化时也会包含 SFT 适配器。

采样使用 temperature=1、top_k=0、top_p=1，概率计算采用相同的文本 token 屏蔽规则。相同奖励产生零优势，日志字段 zero_advantages 会显示该情况。

## 恢复和推理

max_steps 是累计更新步数。每一步原子保存 latest.pt，包含适配器、冻结参考快照、优化器状态和随机数状态。恢复会校验配置、数据、媒体内容、基础权重和模型源码。v0.2 的 --resume 使用 v0.2 检查点，第一版检查点可用 --init 初始化新的训练阶段。

~~~bash
python -m omni_align.train --config configs/sft.json --resume outputs/sft/latest.pt --max-steps 20
python -m omni_align.train --config configs/grpo.json --resume outputs/grpo/latest.pt --max-steps 20
python -m omni_align.infer --checkpoint outputs/sft/latest.pt --question "Explain multimodal alignment."
python -m omni_align.infer --checkpoint outputs/sft-multimodal/latest.pt --data data/multimodal.jsonl --index 1
~~~

推理结果位于 outputs/inference。语音输出可加 --mode audio 或 --mode interleaved。适配器检查点由本项目的 infer 模块加载。

已有检查点的输出目录需要使用 --resume，或者用 --output 指定新目录。--init 初始化新的训练阶段，--resume 恢复同一阶段。初始化与目标配置的 rank、alpha 和 adapt_projectors 需要一致。

## VS Code 调试

用 VS Code 打开项目根目录，安装推荐的 Python 和 Python Debugger 扩展。解释器默认是 /home/nhy/miniconda3/envs/omni-align/bin/python。

按 F5 选择全模态调用链、SFT、GRPO 或适配器推理。第一次可以选“07 — SFT 缩小架构 CPU”，再切到完整权重。训练调试每次使用新的输出目录。

建议依次设置以下断点。

1. data.prepare，查看 input_ids、labels 和媒体张量。
2. lora.LoRALinear.forward，查看基础输出和低秩增量。
3. train.sft_step，跟踪 loss.backward。
4. train.grpo_step，查看回答、奖励和优势。
5. objectives.completion_logps / grpo_loss，检查 token 对齐和损失。
6. runtime.save_checkpoint，查看保存与恢复字段。

Transformers 将模型自定义代码加载到 .cache/modules 下。justMyCode=false 已开启，用 F11 可以进入实际执行的源码。每次训练的输出目录包含 sources.json，列出模型、Processor 和语言主干源码路径，可直接打开这些文件设置断点。

终端逐步调试命令如下。

~~~bash
python scripts/debug_omni.py --case text --skip-backward --pdb
python -m pdb -m omni_align.train --config configs/sft.json
~~~

--device cpu 可以在 CPU 上执行。--tiny 创建缩小的随机初始化架构，检查点带有 tiny 标记，加载时会校验该标记。

## 模型与打包

使用模型前阅读随权重下载的 LICENSE。上游地址为 [LiquidAI/LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B)。

~~~bash
python scripts/package.py
~~~

压缩包包含源码、配置、样例、测试和 VS Code 配置。模型权重通过 download.py 获取。


## 本机执行记录

2026-11-25，使用 Miniconda 环境 omni-align 和 NVIDIA RTX 3090，已执行以下检查。

- 完整权重 LoRA SFT 更新、检查点保存和恢复。
- 完整权重 GRPO 采样、奖励计算和适配器更新。
- 文本、图片、音频、视频帧及语音目标的 SFT。
- 视觉和音频投影层适配器更新。
- 训练检查点加载与推理。
- CPU 缩小架构的断点恢复一致性检查。
- 第一版完成了 9 项单元测试。

修订版的执行结果以本轮 reports 中生成的结果为准。
