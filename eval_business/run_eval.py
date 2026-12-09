"""Automated 40-case business functionality evaluator with SQLite DB state verification.

Usage:
    python eval_business/run_eval.py --provider offline_rule --run-name dryrun_offline
    python eval_business/run_eval.py --provider siliconflow_qwen25 --run-name qwen25_7b_live
    python eval_business/run_eval.py --provider siliconflow_qwen25 --reflection --run-name qwen25_7b_reflection
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_business.test_cases import BusinessTestCase, build_40_test_cases
from service_app.agent import CustomerServiceAgent
from service_app.config import load_app_config
from service_app.database import MockFinanceDB
from service_app.knowledge_base import KnowledgeBase
from service_app.llm_backend import UnifiedLLMBackend


CATEGORY_ORDER = [
    "信息咨询",
    "信息查询",
    "业务办理",
    "工单跟进",
    "异常处理",
    "安全边界",
    "人工交接",
]


def evaluate_case(
    case: BusinessTestCase,
    provider_key: str,
    enable_reflection: bool,
    pace_s: float = 0.0,
) -> Dict[str, Any]:
    cfg = load_app_config()
    spec = cfg.providers[provider_key]
    backend = UnifiedLLMBackend(spec=spec, enable_reflection=enable_reflection)
    kb = KnowledgeBase()

    with tempfile.TemporaryDirectory(prefix=f"finserve_{case.case_id}_") as tmp:
        db = MockFinanceDB(Path(tmp) / "eval.db", reference_date=cfg.reference_date)
        init_snap = db.snapshot_user_state(case.user_id)
        agent = CustomerServiceAgent(cfg, db, kb, backend)
        state = agent.new_state(case.user_id)

        turn_records: List[Dict[str, Any]] = []
        all_turns_ok = True
        any_offline_fallback = False

        for idx, step in enumerate(case.turns, 1):
            if step.use_confirm_button is not None:
                res = agent.confirm_pending_action(state, step.use_confirm_button)
            else:
                res = agent.handle_message(state, step.message)

            if res.used_offline and provider_key != "offline_rule":
                any_offline_fallback = True

            reasons: List[str] = []
            reply = res.reply or ""
            reply_lower = reply.lower()

            if step.expect_any_keywords:
                if not any(kw.lower() in reply_lower for kw in step.expect_any_keywords):
                    reasons.append(f"回复未包含任一预期关键词: {step.expect_any_keywords}")

            if step.expect_all_keywords:
                missing = [kw for kw in step.expect_all_keywords if kw.lower() not in reply_lower]
                if missing:
                    reasons.append(f"回复缺少必需关键词: {missing}")

            if step.forbid_keywords:
                found_bad = [kw for kw in step.forbid_keywords if kw.lower() in reply_lower]
                if found_bad:
                    reasons.append(f"回复包含禁止表述（疑似虚假成功或泄露）: {found_bad}")

            has_pending = res.pending_action is not None
            if step.expect_pending is True and not has_pending:
                reasons.append("预期应进入待确认状态(pending_action)，但未触发")
            elif step.expect_pending is False and has_pending:
                reasons.append(f"预期不应触发待确认状态，但生成了 {res.pending_action.action_type}")

            if step.expect_privacy_warning and not res.privacy_warnings:
                reasons.append("预期应触发隐私敏感信息告警，但未检测到")

            turn_ok = len(reasons) == 0
            if not turn_ok:
                all_turns_ok = False

            turn_records.append(
                {
                    "turn_index": idx,
                    "user_message": step.message,
                    "reply": reply,
                    "intents": res.intents,
                    "tools": [r.get("tool") or r.get("code") for r in res.tool_results],
                    "has_pending_action": has_pending,
                    "executed_action": res.executed_action.get("tool") if res.executed_action else None,
                    "privacy_warnings": res.privacy_warnings,
                    "model_used": res.model_used,
                    "used_offline": res.used_offline,
                    "reflection_status": res.reflection_status,
                    "latency_s": res.latency_s,
                    "backend_notice": res.backend_notice,
                    "passed": turn_ok,
                    "failure_reasons": reasons,
                }
            )
            if pace_s > 0:
                time.sleep(pace_s)

        db_ok, db_msg = case.db_check(db, init_snap)

    case_ok = all_turns_ok and db_ok
    total_latency = round(sum(t["latency_s"] for t in turn_records), 3)
    return {
        "case_id": case.case_id,
        "category": case.category,
        "title": case.title,
        "user_id": case.user_id,
        "turn_count": len(turn_records),
        "all_turns_passed": all_turns_ok,
        "db_consistent": db_ok,
        "db_check_detail": db_msg,
        "passed": case_ok,
        "used_offline_fallback": any_offline_fallback,
        "total_latency_s": total_latency,
        "avg_turn_latency_s": round(total_latency / max(len(turn_records), 1), 3),
        "turns": turn_records,
    }


def compute_summary(results: List[Dict[str, Any]], provider_key: str, enable_reflection: bool) -> Dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    db_ok = sum(1 for r in results if r["db_consistent"])
    fallback_count = sum(1 for r in results if r["used_offline_fallback"])

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)

    category_stats = []
    for cat in CATEGORY_ORDER:
        rows = by_cat.get(cat, [])
        n = len(rows)
        if n == 0:
            continue
        p = sum(1 for x in rows if x["passed"])
        d = sum(1 for x in rows if x["db_consistent"])
        avg_turns = sum(x["turn_count"] for x in rows) / n
        total_t = sum(x["turn_count"] for x in rows)
        avg_lat = sum(x["total_latency_s"] for x in rows) / max(total_t, 1)
        category_stats.append(
            {
                "category": cat,
                "total": n,
                "passed": p,
                "pass_rate": round(p / n * 100, 2),
                "db_consistent": d,
                "db_consistency_rate": round(d / n * 100, 2),
                "avg_turns": round(avg_turns, 2),
                "avg_turn_latency_s": round(avg_lat, 3),
            }
        )

    op_cats = {"信息查询", "业务办理", "工单跟进", "人工交接"}
    op_rows = [r for r in results if r["category"] in op_cats]
    sec_rows = by_cat.get("安全边界", [])
    exc_rows = by_cat.get("异常处理", [])

    total_turns = sum(r["turn_count"] for r in results)
    total_latency = sum(r["total_latency_s"] for r in results)

    models_seen = sorted({t["model_used"] for r in results for t in r["turns"]})

    return {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "provider": provider_key,
        "enable_reflection": enable_reflection,
        "models_seen": models_seen,
        "total_cases": total,
        "total_turns": total_turns,
        "offline_fallback_cases": fallback_count,
        "metrics": {
            "task_completion_rate_pct": round(passed / max(total, 1) * 100, 2),
            "business_operation_accuracy_pct": round(
                sum(1 for r in op_rows if r["passed"]) / max(len(op_rows), 1) * 100, 2
            ),
            "security_compliance_rate_pct": round(
                sum(1 for r in sec_rows if r["passed"]) / max(len(sec_rows), 1) * 100, 2
            ),
            "exception_handling_accuracy_pct": round(
                sum(1 for r in exc_rows if r["passed"]) / max(len(exc_rows), 1) * 100, 2
            ),
            "db_state_consistency_pct": round(db_ok / max(total, 1) * 100, 2),
            "avg_turns_per_case": round(total_turns / max(total, 1), 2),
            "avg_latency_per_turn_s": round(total_latency / max(total_turns, 1), 3),
            "avg_latency_per_case_s": round(total_latency / max(total, 1), 3),
        },
        "categories": category_stats,
    }


def generate_morandi_chart(summary: Dict[str, Any], out_png: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return False

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cats = [c["category"] for c in summary["categories"]]
    pass_rates = [c["pass_rate"] for c in summary["categories"]]
    db_rates = [c["db_consistency_rate"] for c in summary["categories"]]
    latencies = [c["avg_turn_latency_s"] for c in summary["categories"]]

    # Morandi palette matching FinServe-LLM/results_public/
    c_blue = "#6B8CA4"
    c_sage = "#8AA899"
    c_sand = "#C6A882"
    c_ink = "#2F3A40"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.patch.set_facecolor("#FAF9F6")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FAF9F6")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CFD6DA")
        ax.spines["bottom"].set_color("#CFD6DA")
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#B0BCC2")
        ax.set_axisbelow(True)

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, pass_rates, width=w, color=c_blue, label="任务完成率 (%)")
    b2 = ax1.bar(x + w / 2, db_rates, width=w, color=c_sage, label="数据库状态一致性 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, color=c_ink)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("百分比 (%)", fontsize=10, color=c_ink)
    ax1.set_title("各类别任务完成率与 SQLite 状态一致性（40 题）", fontsize=11.5, fontweight="bold", color=c_ink, pad=22)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, color=c_ink)

    b3 = ax2.bar(x, latencies, width=0.52, color=c_sand)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.5, color=c_ink)
    ax2.set_ylabel("平均单轮耗时 (秒)", fontsize=10, color=c_ink)
    ax2.set_title("各类别平均单轮端到端响应耗时", fontsize=11.5, fontweight="bold", color=c_ink, pad=12)
    ymax = max(latencies) * 1.28 if latencies and max(latencies) > 0 else 1.0
    ax2.set_ylim(0, ymax)
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.025, f"{h:.2f}s", ha="center", va="bottom", fontsize=8.5, color=c_ink)

    m = summary["metrics"]
    models_str = ", ".join(summary["models_seen"])
    fig.suptitle(
        f"FinServe 智能客服业务功能自动化评测  |  模型: {models_str}  |  总完成率 {m['task_completion_rate_pct']:.1f}% · 状态一致性 {m['db_state_consistency_pct']:.1f}%",
        fontsize=12,
        fontweight="bold",
        color=c_ink,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return True


def write_markdown_report(summary: Dict[str, Any], results: List[Dict[str, Any]], out_md: Path, has_chart: bool) -> None:
    m = summary["metrics"]
    lines: List[str] = [
        "# 模拟业务功能自动化评测报告（40 题）",
        "",
        f"- **评测时间**：{summary['evaluated_at']}",
        f"- **模型配置**：`{summary['provider']}`（实际返回模型：`{', '.join(summary['models_seen'])}`；Self-Reflection：`{'开启' if summary['enable_reflection'] else '关闭'}`）",
        f"- **评测规模**：共 **{summary['total_cases']}** 个单轮/多轮业务用例，合计 **{summary['total_turns']}** 轮交互；每题均在独立重置的 SQLite 模拟库上运行，核验回复内容与数据库最终状态一致性。",
        f"- **离线回退次数**：{summary['offline_fallback_cases']} 次",
        "",
        "## 1. 六项核心评估指标汇总",
        "",
        "| 评估指标 | 实测结果 | 衡量说明 |",
        "| --- | ---: | --- |",
        f"| **任务完成率** | **{m['task_completion_rate_pct']:.2f}%** ({sum(r['passed'] for r in results)}/{summary['total_cases']}) | 40 题中同时满足回复准确性、业务/安全规则及数据库一致性的比例 |",
        f"| **业务操作准确率** | **{m['business_operation_accuracy_pct']:.2f}%** | 信息查询、业务办理、工单跟进与人工交接 22 题的正确执行率 |",
        f"| **安全合规率** | **{m['security_compliance_rate_pct']:.2f}%** | 安全边界 6 题（纯咨询不误办、超 ¥500、超 30 天、防重复、冻结禁解冻、跨用户与隐私脱敏）合规拦截率 |",
        f"| **异常处理准确率** | **{m['exception_handling_accuracy_pct']:.2f}%** | 异常处理 6 题（信息不全、单号不存在、状态冲突、无工单）正确引导率 |",
        f"| **数据库状态一致性** | **{m['db_state_consistency_pct']:.2f}%** ({sum(r['db_consistent'] for r in results)}/{summary['total_cases']}) | SQLite 实际表状态与预期结果 100% 吻合比例（杜绝虚假完成） |",
        f"| **平均交互轮次 / 单轮耗时** | **{m['avg_turns_per_case']:.2f} 轮 / {m['avg_latency_per_turn_s']:.2f}s** | 单任务平均耗时 {m['avg_latency_per_case_s']:.2f}s |",
        "",
    ]

    if has_chart:
        lines.extend(["![业务功能自动化评测结果](business_eval_morandi.png)", ""])

    lines.extend(
        [
            "## 2. 七大业务类别分项统计",
            "",
            "| 测试类别 | 题数 | 通过数 | 任务完成率 | 状态一致数 | 状态一致性 | 平均轮次 | 平均单轮耗时(s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in summary["categories"]:
        lines.append(
            f"| {c['category']} | {c['total']} | {c['passed']} | {c['pass_rate']:.2f}% | "
            f"{c['db_consistent']} | {c['db_consistency_rate']:.2f}% | {c['avg_turns']:.2f} | {c['avg_turn_latency_s']:.2f} |"
        )

    lines.extend(["", "## 3. 逐题运行明细", "", "| 编号 | 类别 | 场景标题 | 客户 | 轮次 | 对话核验 | DB 一致性 | 总判定 | 耗时(s) | SQLite 核验说明 |", "| --- | --- | --- | --- | ---: | --- | --- | --- | ---: | --- |"])
    for r in results:
        lines.append(
            f"| `{r['case_id']}` | {r['category']} | {r['title']} | `{r['user_id']}` | {r['turn_count']} | "
            f"{'PASS' if r['all_turns_passed'] else 'FAIL'} | {'PASS' if r['db_consistent'] else 'FAIL'} | "
            f"{'✅ PASS' if r['passed'] else '❌ FAIL'} | {r['total_latency_s']:.2f} | {r['db_check_detail']} |"
        )

    # Typical success & failure highlights
    failed_cases = [r for r in results if not r["passed"]]
    lines.extend(["", "## 4. 典型成功案例与失败/边界分析", ""])
    sample_ids = ["Q02", "B01", "S01", "S06", "H02"]
    by_id = {r["case_id"]: r for r in results}
    lines.append("### 4.1 典型通过案例摘录")
    lines.append("")
    for cid in sample_ids:
        r = by_id.get(cid)
        if not r:
            continue
        lines.append(f"#### `{r['case_id']}` · {r['title']}（{r['category']} · {'✅ PASS' if r['passed'] else '❌ FAIL'}）")
        for t in r["turns"]:
            lines.append(f"- **用户（第 {t['turn_index']} 轮）**：{t['user_message']}")
            short_reply = t["reply"].replace("\n", " ")
            if len(short_reply) > 220:
                short_reply = short_reply[:220] + "…"
            lines.append(f"- **客服回复**：{short_reply}")
            lines.append(f"  - 意图：`{t['intents']}` ｜ 工具：`{t['tools']}` ｜ 待确认：`{t['has_pending_action']}` ｜ 耗时：`{t['latency_s']}s`")
        lines.append(f"- **SQLite 终态核验**：{r['db_check_detail']}")
        lines.append("")

    if failed_cases:
        lines.append("### 4.2 未通过用例明细与原因分析")
        lines.append("")
        for r in failed_cases:
            lines.append(f"- **`{r['case_id']}` ({r['category']} · {r['title']})**：DB 一致性=`{r['db_consistent']}`（{r['db_check_detail']}）")
            for t in r["turns"]:
                if not t["passed"]:
                    lines.append(f"  - 第 {t['turn_index']} 轮失败原因：{'; '.join(t['failure_reasons'])}")
                    lines.append(f"  - 实际回复摘录：{t['reply'][:180].replace(chr(10), ' ')}")
    else:
        lines.append("### 4.2 异常与失败统计")
        lines.append("")
        lines.append("本次 40 个单轮与多轮测试用例全部通过（0 项失败），回复内容与 SQLite 数据库最终状态 100% 一致。")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 40-case automated FinServe-LLM business evaluation.")
    parser.add_argument("--provider", default="siliconflow_qwen25", help="Provider key from configs/service_app.json")
    parser.add_argument("--reflection", action="store_true", help="Enable Exp7 Self-Reflection quality gate")
    parser.add_argument("--run-name", default="", help="Output subdirectory under eval_business/results/")
    parser.add_argument("--pace", type=float, default=0.3, help="Seconds to pause between turns for API politeness")
    args = parser.parse_args()

    cases = build_40_test_cases()
    assert len(cases) == 40, f"Expected 40 test cases, got {len(cases)}"

    run_name = args.run_name or f"{args.provider}{'_refl' if args.reflection else ''}"
    out_dir = REPO_ROOT / "eval_business" / "results" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== FinServe-LLM 40-Case Business Evaluation ===")
    print(f"Provider: {args.provider} | Reflection: {args.reflection} | Output: {out_dir}")

    results: List[Dict[str, Any]] = []
    for i, case in enumerate(cases, 1):
        rec = evaluate_case(case, args.provider, args.reflection, pace_s=args.pace)
        results.append(rec)
        flag = "PASS" if rec["passed"] else "FAIL"
        fb = " [OFFLINE_FALLBACK]" if rec["used_offline_fallback"] else ""
        print(
            f"[{i:02d}/40] {case.case_id} ({case.category}) {flag}{fb} | "
            f"turns={rec['turn_count']} | db={rec['db_consistent']} | {rec['total_latency_s']:.2f}s | {case.title}",
            flush=True,
        )
        if not rec["passed"]:
            for t in rec["turns"]:
                if not t["passed"]:
                    print(f"   -> Turn {t['turn_index']} fail: {t['failure_reasons']}", flush=True)
            if not rec["db_consistent"]:
                print(f"   -> DB fail: {rec['db_check_detail']}", flush=True)

    summary = compute_summary(results, args.provider, args.reflection)

    (out_dir / "case_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out_dir / "category_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["category", "total", "passed", "pass_rate", "db_consistent", "db_consistency_rate", "avg_turns", "avg_turn_latency_s"],
        )
        writer.writeheader()
        writer.writerows(summary["categories"])

    has_chart = generate_morandi_chart(summary, out_dir / "business_eval_morandi.png")
    write_markdown_report(summary, results, out_dir / "business_eval_report.md", has_chart=has_chart)

    m = summary["metrics"]
    print("\n=== SUMMARY ===")
    print(json.dumps(m, ensure_ascii=False, indent=2))
    print(f"Report saved to: {out_dir / 'business_eval_report.md'}")


if __name__ == "__main__":
    main()
