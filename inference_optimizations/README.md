# Qwen3-8B 免训练实验

新增实验只使用未微调的 Qwen3-8B BF16。上一轮的工程文件、API 结果、五组正式评分以及模型权重保留原样。

## 目录和运行

服务器实验根目录为 `.`。基模仍在 `models/Qwen3-8B`，BGE 使用原有本地缓存，RAG 使用现有 RoleCS 索引。预实验按既有 RoleCS 验证集分话题抽取，每个对话取最后一个有参考回复的用户轮次。两份 RoleCS 子集相互独立。索引审计和去重在 CPU 完成。

```bash
cd .
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python inference_optimizations/plan.py audit
```

GPU 实验在机箱风扇故障的位置和可用 GPU 确认后运行。主流程在具备项目 SSH 权限的本机运行 `run_local.py`，需要 Python 3.11、paramiko、openai、filelock、numpy 和 matplotlib。`FINANCE_SSH_PASSWORD` 和 `DEEPSEEK_API_KEY` 可在本机进程环境中注入，也可以由脚本交互输入。评分通过本机调用 DeepSeek，密钥不进入服务器。

```bash
python inference_optimizations/run_local.py --chassis-fan-confirmed
```

脚本依次完成 RoleCS 预实验、可选的独立验证确认、冻结配置、CSConv 推理和 Judge 评分。如需手动执行服务器阶段，设置 `FINANCE_BASE_MODEL=models/Qwen3-8B` 后用 `.venv/bin/python inference_optimizations/infer.py pilot --chassis-fan-confirmed`。在对应验证选择或冻结文件可用后，其他阶段是 `confirm` 和 `formal`。

每阶段使用 GPU 1 的 UUID，批次和并发均为 1。每个生成 token 间主动让显卡休息，逐条采集温度、功率、显存和风扇转速。样本之间有冷却间隔。温度达到 78°C、遥测失效、GPU 错误或 OOM 时入口失败并保留已提交的样本文件。无硬件故障自动重试。确认故障已处理后才能手工续跑。未使用系统级功率调整。

## 评估口径

- Exp4 原生 Thinking 的推理段最多 320 tokens，必要时补一个结束标记，再留 512 tokens 给面向客户的答复。评估只发送最终答复。
- Exp5 只改系统提示词。Exp6 用旧索引和现有 BGE 模型，在 RoleCS 验证评估 1、3、5 三个 Top-K。验证对话 ID、衍生项及完全相同对话或检索查询被过滤。
- Exp7 只检查一次。质检输出 KEEP 时保留草稿，确有实质问题且产生合规改写时替换。Exp8 用 RoleCS 结果选择，设有明显提升和 Correctness 门槛。没有验证收益时允许空组合，重复配置的答案会显式标注复用。
- 正式推理复用原 Baseline 2 已保存的 371 个样本和实际历史上下文。原六项评分指标、匿名候选标识和 DeepSeek V4 Pro 评分提示词保持不变。新一轮把旧 Baseline 2 的相同原始回复作为共同参照与五组新增结果一起匿名评分，便于查看面板差异。保留前五组原成绩，配对差异分别报告同面板参照和历史参照，不混报。
- 本机累计预算覆盖前一轮已记账费用，总预算 25 元，程序停止线 23.5 元。执行价格核对为 [DeepSeek 官方价目表](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。
- 逐样本原始答复、评分请求、返回理由、温度功率数据分别在 `outputs/` 和 `logs/`。正式汇总位于 `outputs/results/`，包括十组完整表格、各维度与配对差值、逐条评分及莫兰迪风格图。最终选择以相同面板对原模的可信收益为依据；没有可信提升时保留原模。

## 实验结论

正式实验沿用 371 组 CSConv，与前一轮的 Baseline 2 对话上下文逐条一致。前五组保留首次评分，新增五组与同一批原模回复共同匿名评分。历史原模得分 4.851，同批原模得分 4.819，两者回答相同；评估改进以本轮同批配对差异为准。

| 新增实验 | 综合分 | 同批对原模差值 | 95% 配对区间 |
|---|---:|---:|---|
| Exp4 Thinking | 4.789 | −0.0302 | [−0.0625, −0.0005] |
| Exp5 Prompt | 4.762 | −0.0566 | [−0.0809, −0.0356] |
| Exp6 RAG（Top-K=5） | 4.790 | −0.0291 | [−0.0582, −0.0043] |
| Exp7 自我反思 | 4.834 | +0.0151 | [+0.0065, +0.0248] |
| Exp8 原模配置，直接复用 | 4.819 | 0.0000 | [0.0000, 0.0000] |

小测中 RAG 的 Top-K=5 得分高于另两个 K 值，但它和其他方法均未达到预设的组合门槛，所以 Exp8 保留原模。验证集选择完成后冻结了配置，未按正式分数改动。

自我反思是唯一同批配对区间在零以上的新增方法。平均收益 0.0151 分小于预设的 0.02 分实用门槛，运行时每条平均耗时 9.22 秒，含本轮的低负载间隔。历史原模实测 1.10 秒，未使用相同的低负载间隔，两者的耗时不可直接当作模型速度对比。Thinking 平均 42.23 秒，没有带来综合分提升。Prompt 和 RAG 的综合分在本轮也低于同批原模。

**最终核心模型选择原始 Qwen3-8B。** 保留原有系统提示词和非 Thinking 解码路径。两轮 API 累计账本估算 ¥12.16，本轮评分约 ¥5.16；最终以服务商账单为准。模型和检索索引保存在服务器项目对应目录。
