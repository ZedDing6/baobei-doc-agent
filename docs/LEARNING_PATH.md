# 学习路线与 MiniMind 对照

本路线直接跟踪 PyTorch 张量、损失和参数更新。LFM3-Omni 的编码器与主干继续使用固定提交的模型源码，MiniMind 用于参考训练步骤的组织与阅读粒度。

## 对照入口

| 要梳理的内容 | MiniMind 入口 | 本项目入口 |
| --- | --- | --- |
| 数据、标签和 forward | trainer/train_full_sft.py 的 train_epoch | data.prepare / train.sft_step |
| LoRA 冻结与优化器参数 | trainer/train_lora.py | lora.inject / LoRALinear.forward |
| 采样、奖励、优势和策略目标 | trainer/train_grpo.py 的 grpo_train_epoch | train.grpo_step / objectives.py |
| 保存、随机状态和恢复 | trainer/trainer_utils.py | train.main / runtime.save_checkpoint |

参考来自 [MiniMind](https://github.com/jingyaogong/minimind)。该项目的网络结构、数据集和训练配置与 LFM3-Omni 不同，对照时先确认算法定义和张量位置。

## 第一次调试

1. F5 选择“01 — 文本输入到文本输出”，查看 Processor 生成的 input_ids、attention_mask。
2. 在模型 forward 中查看 embedding、language_model 和 lm_head 的输入输出。
3. 依次选择图片、音频、视频、语音输出入口，确认模态占位符数和投影特征数相同。
4. F5 选择“07 — SFT 缩小架构 CPU”，在 data.prepare、sft_step、optimizer.step 处打断点。
5. F5 选择“09 — GRPO 缩小架构 CPU”，跟踪 completions、rewards、group_advantages、old、reference、logps。
6. 缩小架构检查完后，再选择完整权重 GPU 配置。

每次训练调试创建一个新的 outputs/debug-runs 目录。--tiny 的输出为随机缩小架构，其检查点带有单独标记。

## SFT 要检查的张量

- input_ids 是 [1,L]，内容包含文本和模态占位符。
- labels 也是 [1,L]，上下文与 padding 为 -100，assistant 回答保留 token ID。
- 模型内部完成 causal shift，标签在进入 forward 前保持原始位置。
- loss 必须有限。backward 后 LoRA 参数可以有梯度，基础权重保持冻结。
- optimizer.step 后检查 LoRA B 的变化，第一次 B 为零时 A 的梯度可能为零。

对应回归测试比较了官方 Transformers causal loss 和显式 shift 后的交叉熵。

## GRPO 要检查的张量

假设 prompt 有 P 个 token，回答有 R 个 token。

- 回答 token y0 由位置 P-1 的 logits 预测。
- completion_logps 返回 R 个值，旧策略和参考策略在采样阶段 detach。
- 评分沿用 prompt 的 attention_mask，padding 不参与上下文计算。
- ratio = exp(current_logp - old_logp)。
- 优势在同一问题的回答组内计算。
- 参考项使用 exp(reference_logp-current_logp) - (reference_logp-current_logp) - 1。
- 梯度只经过 current_logp 对应的当前策略。

更新前 ratio 通常为 1，组内优势之和接近 0，因此标量 loss 可能为 0。此时仍可以有非零梯度，测试覆盖了这个例子与有限差分梯度核对。

## 标准差定义

本路线 v0.2 采用样本标准差，与所核对的 TRL 定义一致。MiniMind 当前 train_grpo.py 使用总体标准差。两者会改变优势幅度，对照时必须记下这一选择。原始 v1 的定义仍可从 train 分支历史读取。

## 恢复检查

scripts/check_training.py 检查“一次运行两步”和“运行一步后恢复到第二步”的适配器逐位一致。v0.2 的 --resume 校验数据、媒体、配置、基础权重和模型源码。v1 检查点可以通过 --init 开始新的 v0.2 阶段。

这条学习路线维护自己的训练循环。工程路线的 Trainer、PEFT 与 TRL 检查点在独立项目和环境中使用。
