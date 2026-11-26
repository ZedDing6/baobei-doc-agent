# 官方参考与本项目的对应关系

核对日期为 2026-11-25。v1 的原始提交为 9544feba1411542b13f9d77aa83b445e7f4527bd，保存在 train 分支历史中。v2 保留原生 PyTorch 训练入口，并修复路径、掩码与恢复检查。

## 模型来源

模型固定为 LiquidAI/LFM3-Omni-2B，提交 c01718a568e53ae936e6b5e1ff5ab2de7d7f388b。

本机模型的 27 个文件已与最初下载该提交时 Hugging Face 保存的内容摘要核对一致。Python 架构源码、配置、主权重和音频 codec 均在核对范围内。逐文件结果见 model-source-audit.json。

这次校验使用原始下载元数据作为摘要依据，模型文件未重新从网络下载。完整权重训练使用该检查点的原始架构。--tiny 是显式的缩小随机架构测试入口，其检查点标记与完整权重分开。

上游模型地址见 [固定提交](https://huggingface.co/LiquidAI/LFM3-Omni-2B/tree/c01718a568e53ae936e6b5e1ff5ab2de7d7f388b)。

## SFT 参考

官方示例使用 AutoModelForMultimodalLM、AutoProcessor、PEFT LoRA 和 Transformers Trainer。示例将用户输入遮蔽为 -100，监督 assistant 的回答。本项目调用同一检查点的 Processor、forward 和模型内置损失，使用完整对话与回答前缀的 token 对齐构造最后一轮 assistant 标签。

本项目的数据读取、单样本训练循环、输出目录和原子检查点由项目实现。多模态媒体加载及语音标签属于检查点接口适配。包含训练目标的语音码与文本标签分别交给官方 forward 的 audio_labels 和 labels。

参考示例为 Liquid4All/cookbook 提交 3d0cbcb7dc40b690e3e4996c5b78e4d3020f8232 的 finetuning/notebooks/lfm3_omni_sft_with_transformers.ipynb。
[官方 Omni SFT 示例](https://github.com/Liquid4All/cookbook/blob/3d0cbcb7dc40b690e3e4996c5b78e4d3020f8232/finetuning/notebooks/lfm3_omni_sft_with_transformers.ipynb)

## LoRA 参考

低秩增量使用 delta_W = (alpha / rank) * B @ A，B 零初始化，基础层冻结。视觉和音频投影层可通过 adapt_projectors 配置选择适配。测试检查了该公式、冻结参数和参考快照。

官方示例的目标模块覆盖语言主干中的多种线性层，并使用 r=16、alpha=32、dropout=0.05。本项目的默认配置使用 q_proj/v_proj、r=8、alpha=16、dropout=0，并可增加投影层。这些是本地实验配置选择。

本项目的 LoRA 层和 .pt 检查点由项目实现，加载入口是 omni_align.infer。PEFT 的适配器保存格式是另一套接口，不能把本项目检查点路径直接交给 PeftModel.from_pretrained。

LoRA 定义和目标模块配置参考 [PEFT 文档](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora)。

## GRPO 参考

本项目采用按回答平均的裁剪策略目标，组内优势为 (reward - group_mean) / (group_sample_std + 1e-4)。KL 项采用 exp(ref_logp - logp) - (ref_logp - logp) - 1。v2 将组内标准差对齐到 TRL 的样本标准差定义。

采样与概率评分使用 temperature=1 和一致的文本模式 token 屏蔽规则。旧策略概率在每组更新前固定，参考策略为本阶段初始化时的 LoRA 快照。来自 SFT 的初始化会作为该阶段的参考快照。

奖励、采样循环和上述目标由项目实现。TRL GRPOTrainer 提供更多训练目标和批处理选项。本项目当前覆盖单设备、单 prompt 逐次采样及文本 completion，相关公式和行为通过回归测试核对。

对应参考为 TRL v1.18.2 的 GRPOTrainer 和 nanstd。
[GRPOTrainer 源码](https://github.com/huggingface/trl/blob/v1.18.2/trl/trainer/grpo_trainer.py)
[nanstd 源码](https://github.com/huggingface/trl/blob/v1.18.2/trl/trainer/utils.py)

## v2 修订

- 概率评分保留 prompt 的左侧 padding 掩码，并明确限制为单 prompt。
- GRPO 组内标准差采用样本标准差。
- 独立使用 LoRALinear 时也冻结基础层。
- 恢复训练校验模型 Python 源码摘要。
- 数据错误提前报告，检查非有限音频、空视频、帧 dtype 和 fps。
- 每次 VS Code 训练调试创建新输出目录。
- 入口脚本绑定当前项目源码，迁移后通过 editable 安装重新绑定命令行入口。

v2 的 --resume 使用 v2 检查点。v1 检查点可以通过 --init 初始化新的 v2 训练阶段，v1 原始代码仍可用于原样恢复 v1。

## 工程定位

这是可逐步调试、可复现的本地单卡实验工程。它使用公开模型接口与公开算法定义，配置、数据、模型摘要和随机状态可追溯。源码对照与执行检查的范围如上，训练效果需要对应任务数据来验证。


## 可直接复用的上游示例

官方已有以下示例，本项目的原生训练循环用于逐步调试，复用上游训练器是另一条可验证的训练入口。

- [Omni SFT](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_omni_sft_with_transformers.ipynb) 使用 LFM3-Omni-2B、PEFT 和 Transformers Trainer。
- [Omni VQA SFT](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_omni_vqa_sft_with_transformers.ipynb) 面向图像问答。
- [LFM3 GRPO](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_grpo_with_trl.ipynb) 使用 LFM3-1.7B 与 TRL。
- [LFM3-VL GRPO](https://github.com/Liquid4All/cookbook/blob/main/finetuning/notebooks/lfm3_vl_grpo_with_trl.ipynb) 使用 LFM3-VL-2B 与 TRL。

这些示例的模型、任务和训练配置不同。跨到 Omni 的 GRPO 需要验证生成返回值、概率计算、媒体张量与奖励数据。本次原生修订未替换为 TRL，后续引入时保留该核对边界。
