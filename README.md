# FinServe-LLM

中文金融客服模型评测与在线客服系统。项目包含两部分：在封存的 371 段 `CSConv` 对话上对比 `Qwen3-8B`、`Qwen3-1.7B`、`Qwen2.5-7B-Instruct` 和 `Llama-3.1-8B-Instruct` 共 35 组配置（双 Judge 独立评分），以及基于表现最优的 `Qwen2.5-7B-Instruct + Self-Reflection (Exp7)` 构建的可运行客服网页、SQLite 模拟业务库与 40 题业务功能测试。

- [模型实验报告](financial_customer_service_combined_report.md)（汇总表与图表见 `results_public/`）
- [模拟业务测试报告（40 题）](eval_business/results/qwen25_7b_reflection/business_eval_report.md)
- [网页与模拟业务说明](docs/service_app_guide.md)

## 运行客服网页

网页端默认通过 OpenAI 兼容 API 调用 `Qwen/Qwen2.5-7B-Instruct` 并开启 `Self-Reflection` 质检，普通无 GPU 电脑即可启动；同时支持在页面右上角设置中切换硅基流动、阿里云百炼、DeepSeek、本地模型或离线业务演示模式。

```bash
python -m pip install -r requirements-app.txt
python web_app.py
```

启动后访问 `http://localhost:8501`。在根目录 `.env` 中配置 `SILICONFLOW_API_KEY`（或 `DASHSCOPE_API_KEY` / `DEEPSEEK_API_KEY`，变量名见 `.env.example`），也可在页面设置中临时填入当前会话的 Key。未配置 Key 时自动回退至离线业务引擎，SQLite 模拟库与安全规则校验仍正常运行。

复现 40 题模拟业务自动化测试（含 SQLite 终态一致性核验）：

```bash
python eval_business/run_eval.py --provider siliconflow_qwen25 --reflection --run-name qwen25_7b_reflection
```

## 仓库布局

| 位置 | 内容 |
| --- | --- |
| `web_app.py`、`service_app/` | 客服网页服务、SQLite 模拟业务库、知识库、安全校验、意图路由与模型接口 |
| `configs/service_app.json` | 客服网页默认模型、API 路由与业务规则配置 |
| `eval_business/` | 40 题单轮/多轮模拟业务自动化测试脚本与最终评测结果 |
| `docs/` | 网页使用说明、运行截图与 Qwen3-8B 原始实验流程 |
| 根目录脚本 | Qwen3-8B 的数据处理、LoRA 训练、RAG、推理、DeepSeek 评分和汇总脚本 |
| `inference_optimizations/` | Qwen3-8B 的免训练实验代码 |
| 三个后续模型目录 | 相同任务的模型适配、训练、推理和汇总代码 |
| `second_judge_codex_luna/` | 匿名评分数据包生成和独立 Codex 评分工作器 |
| `results_public/` | 四个模型的 DeepSeek 汇总表、Luna 汇总表和莫兰迪图表 |
| `reproducibility/` | 脱敏后的参数快照、数据指纹和检索设置 |

## 模型训练与评测复现

使用 Linux 与支持 BF16 的 CUDA GPU。原环境使用 Python 虚拟环境和 `torch 2.7.1+cu126`。先确认本地 CUDA PyTorch，再安装项目依赖：

```bash
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

基模默认放在仓库的 `models/<模型名>/`，也可以通过 `FINANCE_BASE_MODEL` 指向当前运行模型的本地目录。`FINANCE_GPU_UUID` 用于选择 GPU，UUID 可由 `nvidia-smi --query-gpu=index,uuid --format=csv,noheader` 查看。Qwen2.5 和 Llama 也可运行各自的 `select_gpu.py` 写入本机 GPU 配置。

RoleCS 与 CSConv 通过原始发布页取得。将对应的 `RoleCS.json` 和 `CSConv.json` 放在 `data/`，或设置 `FINANCE_DATA_DIR`。论文原始 CSConv 有 1,855 段对话，本次归档基于本地 371 段切片。逐样本复现需要同一版数据及样本顺序，源文件 SHA-256 见 `reproducibility/data_audit.json`。官方全量数据可以用于独立重跑，应单独标注其评估范围。

```bash
python prepare.py
python train.py sft --smoke
python rag.py --smoke
```

完整 DPO 需要 180/19 条 RoleCS 偏好对。可从有权访问的原归档复用 `processed/preferences_train.jsonl` 与 `processed/preferences_val.jsonl`，或按原始流程从 RoleCS 重建。后三个模型复用根目录的 `processed/` 和 `rag/` 输入，并依赖 Qwen3-8B 当次运行的 `outputs/baseline2.jsonl` 来校验对话上下文。逐模型的输入指纹和配置锁应在本机生成。`reproducibility/` 中的历史快照用于查阅原实验设置。

DeepSeek 评分从环境变量读取 `DEEPSEEK_API_KEY`。Codex 工作器依赖 Codex CLI 和 Paramiko，SSH 主机、端口、用户名、远端评分目录均从环境读取，变量名见 `.env.example`。在生成上下文、推理回复和配置锁齐备后，再启动收费评分。发布目录中的表格可以直接浏览。

## 数据与权重来源

本仓库包含项目代码、复现实验说明和汇总指标，不含任何真实 API 密钥或个人敏感信息；网页端账户、交易与工单均为教学模拟数据。模型权重由对应的 Qwen 和 Llama 官方渠道提供，数据与模型沿用各自发布条款。完整对话、DPO 偏好对、权重、逐样本回复及评分理由保存在独立的实验归档。
