# 金融客服五组模型实验

本目录包含五组金融客服实验代码、运行配置和实验产物。正式评估已覆盖全部 371 组 CSConv 对话。小测产物使用 `_smoke` 后缀。

## 项目布局

把本文件所在的完整目录放在：
`./`

其父目录应包含：
- `../Qwen3-8B/`：原始基模，可用 `FINANCE_BASE_MODEL` 覆盖路径。
- `大语言模型课程大作业/data/RoleCS.json`
- `大语言模型课程大作业/data/CSConv.json`
- `大语言模型课程大作业/manifest.json`

代码：`common.py`、`prepare.py`、`train.py`、`api_client.py`、`rag.py`、`pipeline.py`、`summarize.py`、`inference_interface.py`、`doctor.py`。
输出目录会自动创建：`configs/`、`logs/`、`processed/`、`outputs/`、`rag/`、`figures/`、`adapters/`。

## 1. 环境

环境优先复用已验证可运行的 PyTorch 2.7.1+cu126，并在隔离 venv 中补依赖。如果先前的 .venv 已创建完成，直接使用；下面创建命令只在还没有该环境时执行一次。慢盘创建环境可能耗时较长，也可把 venv 放到 /home 下，实验代码、数据索引和结果仍留在项目中。
```bash
cd '.'
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
mkdir -p logs configs
python -m pip freeze > configs/environment.lock.txt
python doctor.py > logs/doctor.log 2>&1
cat logs/doctor.log
```

依赖组合已对照固定版本 TRL 的 DPOConfig/DPOTrainer 源码检查，仍须以服务器的 `doctor.py` 和 GPU 小测为准。现有全局环境中的其他包可能产生冲突，发现后在隔离环境修复，不修改其他项目。

## 2. API 与预算

密钥不在代码或压缩包中。只在执行 API 命令的当前 shell 注入：
```bash
read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY; echo
export DEEPSEEK_API_KEY
```

编辑 `configs/api.json`，按执行当日官方人民币计价填写每百万 token 的 `input_miss` 和 `output`。未填写时付费代码拒绝发请求，须核对单价以执行 15 元预算。价格参考：
https://api-docs.deepseek.com/quick_start/pricing/

Baseline / 偏好标注：`deepseek-flash`；最终 Judge：`deepseek-v4-pro`。实际模型信息需执行前核对：
https://api-docs.deepseek.com/api/list-models/
名称不同不能证明底层一定不同。保留响应中的 returned_model；如发现实际路由相同，应停止正式评估并更换 Judge。

预算总上限 15 元，程序停止线 13.5 元。每次请求前写入费用预留，成功后按返回的输入、输出和缓存用量结算，异常请求保留预留。正式批次使用北京时间 18:05 至次日 08:55 的空闲时段价格。费用流水应始终保留，最终以平台账单为准。

首次少量 RoleCS 验证集 API 小测用于确认模型可用性、评分格式和费用；不能用 CSConv 调参。必须把 API 费用估计好，再冻结评估样本数。

## 3. 数据准备和小测

```bash
python prepare.py > logs/prepare.log 2>&1
cat processed/data_audit.json
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py sft --smoke > logs/sft_smoke.log 2>&1
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py dpo --smoke > logs/dpo_smoke.log 2>&1
```

固定随机种子 42，按 source 话题分层、完整对话 90/10 划分。CSConv 仅在独立去污染审计和最终评估流程读取：审计只产生客户-客服相邻对的规范化哈希并剔除 RoleCS 中重合的完整对话，评估内容不会进入训练或索引。train/val 对话 ID 保存在 processed 中。

SFT 只对客服回复正文及结束符计算 Loss。使用显式空 think 块的非思考模板；system/user 与空 think 前缀不计算 Loss。长对话按用户-客服轮次单位切成不重叠窗口，个别极长单轮保留右端并记录代码中的截断策略。小测优先选择长对话，运行 2 个 optimizer steps。

DPO 小测优先用真实筛选偏好对；正式偏好数据尚未生成时，使用明确标记的结构测试样本：RoleCS 回复为 chosen，固定无帮助短回复为 rejected。它们只用于验证 DPO 能否前后向运行、参考模型和权重保存，不用于正式训练、质量结论或实验分数。正式 DPO 不会回退到这些样本。

小测只产生 sft_smoke/dpo_smoke Adapter，不产生中间 Checkpoint。它们不是两份正式实验权重；确认小测日志和 Adapter 正常后，可以将这两个小测目录移到单独 smoke 归档目录，只保留正式 sft/dpo。

若小测 OOM：先检查是否有其他训练占卡，并提供日志；不自动改成 QLoRA 或静默截短序列，先确定修改方案。小测真实显存峰值保存在 outputs/*_smoke_summary.json。

## 4. 完整 SFT

```bash
CUDA_VISIBLE_DEVICES=0 python train.py sft > logs/sft.log 2>&1
```

BF16 LoRA：r=16、alpha=32、dropout=.05，attention+MLP 线性层，最大长度 2048；每卡 batch=1，双卡梯度累积=8，单卡梯度累积=16，有效 batch=16；2 epochs，学习率 1e-4，cosine，warmup=.05，梯度检查点。每 100 个优化器步保存可恢复的 LoRA 检查点，常态只保留最新一个（outputs/sft/checkpoint-*）；结束时另保存最终 Adapter 到 adapters/sft/。检查点包含优化器、调度器和随机数状态。重启会从最新完整检查点接续。完整 TrainingArguments、Loss 日志、样本数、耗时和峰值显存会保存。

不要在同一个日志和输出目录反复训练多个参数版本。若修改实验配置，应复制为带明确 run ID 的独立实验目录并保存失败记录；不得基于 CSConv 分数调参。

## 5. 偏好生成、筛选和完整 DPO

```bash
CUDA_VISIBLE_DEVICES=0 python pipeline.py preferences-generate --limit 1000 > logs/preferences_generate.log 2>&1
# 先标注少量样本，查看真实质量筛选率与费用；样本固定打乱，含独立验证对话。
python pipeline.py preferences-label --limit 40 > logs/preferences_pilot.log 2>&1
cat outputs/preference_summary.json
cat logs/api_costs.jsonl
# 只有费用估算表明能给最终评估留足预算时，才继续扩展。--limit 0 表示全部候选。
python pipeline.py preferences-label --limit 0 > logs/preferences_label.log 2>&1
python pipeline.py preferences-export
CUDA_VISIBLE_DEVICES=0 python train.py dpo > logs/dpo.log 2>&1
```

候选来自 RoleCS 原始回复与 SFT 生成回复，每组对话最多一个位置。训练和验证沿用完整对话划分，绝不混入 CSConv。偏好筛选不假定原始回复优于模型回复：两种展示顺序各判断一次，只保留两次偏好一致、平均分差 >=0.8、较优答案 >=3.5 的偏好对；此外过滤空白、重复、截断和 chosen 中明显无工具依据的操作成功声明。正则过滤是保守启发式，存在误杀与漏检，应抽查原始标签和理由。

保留每次 API 原始响应和理由；预算停止或异常时已完成结果不会丢失，preferences-export 不调用 API。目标约 300~600 对只是预期，保留真实通过数量；任何正式训练/验证 split 为空时 DPO 拒绝运行，不伪造补齐。

DPO 1 epoch，学习率 5e-6，beta=.1；训练 LoRA 沿用 SFT。固定 reference 为 SFT Adapter；同一冻结基模加载 policy/reference 两个小 Adapter，并预计算参考 log probabilities。默认关闭 DPO dropout，启用 use_logits_to_keep 降低显存。最终 adapters/dpo/ 是相对原始基模可独立加载的最终 Adapter，不需要叠加 SFT Adapter。

## 6. RAG 和统一推理接口

```bash
python rag.py > logs/rag.log 2>&1
```

仅 RoleCS train split 建库。下载的 bge-small-zh-v1.5 是预训练 embedding 模型，不是新增业务数据。FAISS 余弦检索，Top-K=3，最多约 1536 Qwen tokens 案例上下文。默认 CPU 编码，避免与大模型争抢 GPU 显存。历史案例不作为当前客户的账户状态或权威业务事实，Exp3 复用 DPO 最终 Adapter。

统一接口示例（在 experiments 目录中）：
```python
from inference_interface import CustomerServiceModel
model = CustomerServiceModel("exp3")
result = model.reply([{"role": "user", "content": "我的会员费好像扣了两次，应该怎么办？"}])
print(result["response"])
```

接口不执行真实金融业务，也不声称真实业务办理成功；本阶段专注对话模型实验，没有前端。

## 7. 验证推理与评分

先完成五组 RoleCS 验证集 smoke 回复。smoke 入口会优先加载对应小测 Adapter；如果希望检查正式 Adapter，请将小测目录先移出 adapters/。
```bash
python pipeline.py infer --group baseline1 --smoke > logs/baseline1_smoke.log 2>&1
CUDA_VISIBLE_DEVICES=0 python pipeline.py infer --group baseline2 --smoke > logs/baseline2_smoke.log 2>&1
CUDA_VISIBLE_DEVICES=0 python pipeline.py infer --group exp1 --smoke > logs/exp1_smoke.log 2>&1
CUDA_VISIBLE_DEVICES=0 python pipeline.py infer --group exp2 --smoke > logs/exp2_smoke.log 2>&1
CUDA_VISIBLE_DEVICES=0 python pipeline.py infer --group exp3 --smoke > logs/exp3_smoke.log 2>&1
python pipeline.py judge --smoke > logs/judge_smoke.log 2>&1
```

Exp3 小测使用独立的小型检索库。请先运行 python rag.py --smoke。正式运行前用 python rag.py 创建完整索引。以上 smoke 均不读取 CSConv 参考答案进行生成。

## 8. 冻结并运行统一评估

综合 smoke API 真实花费、角色上下文长度及官方单价，预先选定 371 或更小的统一样本数（例如 100），不能看 CSConv 结果后择优删题。
```bash
python pipeline.py freeze-eval --count 371
python pipeline.py infer --group baseline1 > logs/baseline1.log 2>&1
CUDA_VISIBLE_DEVICES=0 python pipeline.py infer --group baseline2 > logs/baseline2.log 2>&1
CUDA_VISIBLE_DEVICES=0 python pipeline.py infer --group exp1 > logs/exp1.log 2>&1
CUDA_VISIBLE_DEVICES=0 python pipeline.py infer --group exp2 > logs/exp2.log 2>&1
CUDA_VISIBLE_DEVICES=0 python pipeline.py infer --group exp3 > logs/exp3.log 2>&1
python pipeline.py judge > logs/judge.log 2>&1
python summarize.py > logs/summary.log 2>&1
```

每组 CSConv 对话固定取最后一个有效用户问题，并使用同一历史上下文。基础历史最多 4096 Qwen tokens，按完整消息从最早部分裁剪；五组使用同一函数裁剪，同一基础 System Prompt，Qwen 贪心解码、DeepSeek temperature=0，均最大输出 512 tokens、关闭 thinking。Exp3 唯一区别是增加检索案例。不同模型 tokenizer 不同，因此 token 数仅为各模型实际消耗，不能当作完全相同的文本长度。

最终 Judge 固定另一 DeepSeek 模型、同一 Prompt 和五项 1~5 分锚点。每个样本把五条匿名回复放在同一次请求中，按样本固定随机顺序，节省重复历史输入开销；这种批量评分仍可能有位置/相对比较偏差。同系列 Judge 也可能偏好 DeepSeek 风格，需要在实验记录中披露，不能声称完全无偏。

程序验证五组 ID 集合、锁定样本集合、上下文哈希和评分范围一致；不合法评分保留原始响应并报错，不以 0 分或估计分替代。输入输出均缓存，重跑跳过已成功的请求。保留逐条理由、费用、耗时、token 与截断统计。

生成 comparison.csv/json、per_sample_scores.csv、by_topic.csv、paired_differences.csv、评分图和 Loss 图。对话级配对 bootstrap 给出 95% 置信区间。性能下降同样保留，不自动改变指标、样本或评分标准。

## 9. 当前待验证与运行记录

- 服务器已读检查：数据 SHA256 正确；RoleCS 11,232 组；CSConv 371 组、4,801 个有效客户-客服位置；5 个模型分片存在；GPU 为 2x3090；BF16 可用。
- RoleCS 原始完整对话 token P50/P90/P95/P99/max 为 906/1561/1741/2020/2850，89 组超过 2048；这是未加入统一 System Prompt 的原始统计，训练窗口数以实际预处理为准。
- `VALIDATION.json` 记录离线逻辑验证。服务器 GPU 小测结果见 `outputs/*_smoke_summary.json`，五组推理、匿名评分和用量见 `outputs/*_smoke.jsonl` 与 `logs/api_costs.jsonl`。\n- 正式任务查看 `logs/sft.log`、`logs/rag.log`、`logs/preferences_queue.log`、`logs/dpo.log` 和各阶段 `.exit` 文件。

执行任一步出错，请保留 logs/ 对应文件并提供最后约 80 行，以便继续诊断。

## 执行状态与本机验证边界

本包通过 Python 语法检查，以及对评分 JSON 校验、客服 Loss 掩码和长对话分窗的隔离逻辑测试。隔离测试使用内存测试夹具，不读取真实 CSConv、不调用 API、不产生实验结果。真实 Qwen tokenizer 的掩码检查和 BF16 GPU 训练需要在服务器运行 doctor.py 和 smoke 命令后才能确认。

正式评估冻结后会校验源代码、API 配置和评估样本清单哈希，发现变动即拒绝继续。请勿在看到 CSConv 分数后修改训练参数、Prompt、Judge 标准或样本选择。

当前基模路径为 models/Qwen3-8B，可用 FINANCE_BASE_MODEL 环境变量覆盖。2026-12-01 新目录的训练依赖已安装。API 配置已按官方高峰期人民币价格填写保守上限。

## 本次运行的自动后续步骤

训练任务由服务器后台执行，付费 API 在发起 SSH 的本机执行。服务器仅归档课程数据、模型结果和费用记录。续跑入口是 `run_remaining_local.py`，由已验证主机密钥的 SSH 连接同步产物。运行前要保留本机 `logs/api_costs.jsonl`，并使用环境变量提供 `FINANCE_SSH_PASSWORD` 和 `DEEPSEEK_API_KEY`。本机 Python 需要 `paramiko`、`openai`、`filelock` 和 `numpy`。

入口等待正式 SFT 和 DPO 候选生成完成，执行偏好筛选、DPO 训练、四组本地推理、API 基线及匿名 Judge。启动正式评估前写入 `outputs/evaluation_budget.json`，按小测成本和预留金额决定样本数，再锁定评估样本与 Prompt。完整的 371 组优先。API 费用不足只按预先确定的分层顺序减少样本数。续跑继续使用同一费用账本和已有模型输出。

自动运行器是本次实验的调度辅助工具。各模块的独立运行命令见前文，统一推理 API 为 `CustomerServiceModel.reply(messages)`。

## 正式运行记录

- 正式 SFT 的第 900 步检查点来自双卡训练。机器冷却问题导致第 980 步停止，随后固定使用 GPU 0 从该检查点恢复至第 1,296 步。有效 batch 始终为 16。切换了 GPU 数和随机数流，不能保证数值逐位一致。早期尝试及双卡参数归档在 `logs/attempts/`。
- DPO 训练和验证分别使用 180 对和 19 对筛选后的样本。最终 SFT 与 DPO Adapter 分别位于 `adapters/sft/` 与 `adapters/dpo/`。
- `outputs/comparison.csv` 汇总五组评分、平均耗时及 Token 用量，`outputs/paired_differences.csv` 给出相邻方法的配对差异，`outputs/per_sample_scores.csv` 保留逐样本评分理由。五组原始回复与匿名 Judge 的 JSONL 也位于 `outputs/`。
- `figures/` 保存评分图与训练 Loss 曲线。截止正式实验结束，本机 API 账本估算总额约 7.00 元，包含小测。
