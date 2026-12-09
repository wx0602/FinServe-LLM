# FinServe AI 智能客服网页与模拟业务系统说明

本模块实现了**中文金融服务 AI 智能客服网页系统**、**SQLite 模拟业务后端**与 **40 题自动化业务评测套件**，基于第一阶段 `CSConv` 评测优选出的 **`Qwen2.5-7B-Instruct + Self-Reflection (Exp7)`** 方案落地。

## 1. 快速启动

```bash
# 1. 安装轻量化运行依赖（普通无独显电脑即可运行）
python -m pip install -r requirements-app.txt

# 2. 配置 API Key（推荐在仓库根目录新建 .env 文件，勿提交至 Git）
# SILICONFLOW_API_KEY=sk-你的硅基流动Key
# 或 DASHSCOPE_API_KEY=sk-你的百炼Key
# （如暂不配置 Key，系统会自动回退至离线业务演示引擎，SQLite 与安全校验仍完整运行）

# 3. 启动 FinServe AI 网页服务
python web_app.py
```

启动后访问 **`http://localhost:8501`**。点击界面右上角 **齿轮图标（⚙）** 可随时切换模拟客户、模型后端、是否开启 `Self-Reflection` 质检、临时填写会话级 API Key 或一键重置 SQLite 数据库；点击 **数据库图标** 可打开默认隐私脱敏的 SQLite 实时状态核查窗口。

## 2. 模拟业务与安全规则

- **10 项模拟业务能力**：账户查询、交易查询、知识库业务咨询、异常/合规退款申请、关闭自动续费、工单创建、无编号工单查询、工单撤销、结构化人工交接、异常与敏感信息检测。
- **5 大安全校验边界**（`service_app/safety.py` 强制执行，LLM 无法绕过）：
  1. **操作二次确认**：退款、关续费、建单、撤单均采用 `stage → confirm → commit` 两阶段确认，未确认绝不写库；纯咨询绝不触发变更；
  2. **权限边界**：单笔自助退款上限 ¥500，已确认理财申购与账户风控解冻禁止 AI 自助执行，强制引导人工专员；
  3. **防重复校验**：禁止对已退款或退款审核中的交易重复提交，禁止重复创建关联同一交易的未完结工单；
  4. **状态与时效校验**：拦截冻结账户资金变更、失败/处理中/入账类交易退款、超过 30 天交易退款、未开启续费重复取消及已办结工单撤销；
  5. **隐私与越权保护**：严格校验证件/单号归属当前登录账户（拦截跨用户查询），自动检测并脱敏完整身份证号、银行卡号、密码与验证码。

## 3. 运行 40 题业务自动化测试

```bash
# 使用默认最优配置（Qwen/Qwen2.5-7B-Instruct + Self-Reflection）运行 40 题
python eval_business/run_eval.py --provider siliconflow_qwen25 --reflection --run-name qwen25_7b_reflection
```

测试脚本为每道题独立创建并重置临时 SQLite 数据库，逐题核验对话回复准确性、安全合规性与数据库终态一致性，自动导出 `business_eval_report.md`、`case_results.json`、`summary_metrics.json`、`category_summary.csv` 与结果图 `business_eval_morandi.png`。
