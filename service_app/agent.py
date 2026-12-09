"""Multi-turn intent recognition, dialog state management, tool orchestration, and grounded response engine."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .config import AppConfig
from .database import MockFinanceDB
from .knowledge_base import KnowledgeBase
from .llm_backend import UnifiedLLMBackend
from .safety import PendingAction, detect_sensitive_info, mask_sensitive_text
from .tools import BusinessToolkit


TX_ID_RE = re.compile(r"\b(TX\d{6,14})\b", re.IGNORECASE)
TICKET_ID_RE = re.compile(r"\b(TK\d{6,14})\b", re.IGNORECASE)
AMOUNT_RE = re.compile(r"(\d+(?:\.\d{1,2})?)\s*(?:元|块|rmb|cny)", re.IGNORECASE)

# System prompt adapted from the team's Qwen2.5-7B-Instruct validated prompt + strict tool-grounding constraints.
SERVICE_SYSTEM_PROMPT = """你是“FinServe”线上金融服务平台的专业中文 AI 客服。请严格遵守以下规范：
1. 【多轮上下文与记忆】：结合完整对话历史与系统已查明的事实直接答复，记住用户已提供的信息与诉求变化，绝不重复索要系统已查出的编号或信息。
2. 【区分咨询与办理】：用户仅咨询规则、流程或“能不能取消/能不能退款”时，只解答规则与账户现状，绝不声称已为其提交或办理。
3. 【严格以系统返回事实为依据】：下方会提供本轮数据库真实查询结果、安全校验结论、知识库条款或待确认操作摘要。回答中所有金额、交易号、工单号、状态、处理人、退款单号必须与系统结果完全一致，严禁编造任何未出现在系统结果中的信息。
4. 【确认机制与红线】：
   - 仅当 `pending_action_awaiting_user_confirmation` 非空（处于 awaiting_confirmation）时，才请用户回复“确认”或点击页面确认按钮，并明确告知待执行操作详情和影响，绝不能声称“已办理成功”；当该字段为 null 时，不要让用户直接回复“确认”，而应引导其明确表达具体需求（如“帮我退掉这笔重复扣款”）；
   - 当工具返回 `need_tx_selection`（用户未指明具体哪笔交易）时，必须列出候选交易的**交易编号（如 `TX...`）、商户名称与金额**，请用户告知要处理哪一笔；
   - 当系统安全规则拦截（如超 500 元权限上限、超 30 天、重复提交、冻结账户、跨用户编号、无权解冻）时，清晰说明拦截原因并给出下一步（如转人工或提交申诉工单）；
   - 保护用户隐私，绝不在聊天中索要完整身份证号、密码、验证码或完整银行卡号。
5. 【表达风格】：耐心、专业、简洁、条理清晰，若用户一次提出多个问题，请逐项回应。"""


INTENT_ROUTER_PROMPT = """你是金融客服系统的意图路由器。根据对话历史、当前用户消息以及已知实体，输出严格 JSON（不要输出任何额外解释）：
{
  "intents": ["从下列集合选1-3个"],
  "is_consultation_only": true或false,
  "tx_id": "若用户明确提到交易号或上下文指代唯一交易号，填TX...，否则空字符串",
  "ticket_id": "若用户明确提到工单号，填TK...，否则空字符串",
  "amount_hint": null或数字,
  "keyword": "交易筛选关键词，如 会员/理财/转账/手续费/信用报告，无则空字符串",
  "ticket_category": "费用争议/账户风控与解冻/理财与赎回/投诉与升级/技术故障/综合咨询",
  "ticket_title": "若需创建工单的简短标题，否则空字符串",
  "reason": "退款/建单/转人工的原因摘要",
  "user_frustrated": true或false
}
允许的 intents 集合：
- query_account（查账户余额、状态、会员、自动续费状态、信用额度）
- query_transactions（查账单、扣款、交易明细、为何重复扣款、某笔交易状态）
- query_tickets（查工单进度、处理人、历史工单）
- business_consult（咨询规则、流程、收费标准、时效、“能不能取消/能不能退/怎么解冻”等纯询问）
- apply_refund（用户明确要求办理退款/退费）
- cancel_auto_renew（用户明确要求关闭/取消自动续费）
- create_ticket（用户明确要求提交/创建工单或投诉单）
- cancel_ticket（用户明确要求撤销/取消某条工单）
- unfreeze_account（用户要求解除账户冻结）
- handoff_to_human（用户明确要求转人工、找主管、强烈投诉或多次受阻）
- open_chat（寒暄、致谢或开放式金融服务问答）

重要区分：如果用户只是问“能不能取消自动续费？”“可以退吗？”“怎么解冻？”，设 is_consultation_only=true，不要放 apply_refund/cancel_auto_renew/cancel_ticket/create_ticket。"""


@dataclass
class DialogState:
    user_id: str
    history: List[Dict[str, str]] = field(default_factory=list)
    pending_action: Optional[PendingAction] = None
    known_facts: List[str] = field(default_factory=list)
    active_tx_id: str = ""
    active_ticket_id: str = ""
    candidate_tx_ids: List[str] = field(default_factory=list)
    failed_attempts: int = 0
    turn_logs: List[Dict[str, Any]] = field(default_factory=list)

    def add_fact(self, fact: str) -> None:
        fact = fact.strip()
        if fact and fact not in self.known_facts:
            self.known_facts.append(fact)
            if len(self.known_facts) > 15:
                self.known_facts = self.known_facts[-15:]


@dataclass
class TurnResult:
    reply: str
    intents: List[str]
    tool_results: List[Dict[str, Any]]
    pending_action: Optional[PendingAction]
    executed_action: Optional[Dict[str, Any]]
    privacy_warnings: List[str]
    model_used: str
    used_offline: bool
    reflection_status: str
    latency_s: float
    backend_notice: Optional[str] = None


class CustomerServiceAgent:
    """Orchestrates multi-turn dialog state, intent routing, safety-checked tools, and LLM response."""

    def __init__(
        self,
        config: AppConfig,
        db: MockFinanceDB,
        kb: KnowledgeBase,
        backend: UnifiedLLMBackend,
    ):
        self.config = config
        self.db = db
        self.kb = kb
        self.backend = backend
        self.toolkit = BusinessToolkit(db=db, kb=kb, rules=config.business_rules)

    def new_state(self, user_id: Optional[str] = None) -> DialogState:
        return DialogState(user_id=user_id or self.config.default_user_id)

    def confirm_pending_action(self, state: DialogState, confirmed: bool) -> TurnResult:
        """Direct confirmation entry point for Streamlit confirmation buttons or automated tests."""
        label = "确认执行当前操作" if confirmed else "取消当前操作"
        return self.handle_message(state, label, explicit_confirmation=confirmed)

    def handle_message(
        self,
        state: DialogState,
        user_message: str,
        explicit_confirmation: Optional[bool] = None,
    ) -> TurnResult:
        start_time = time.perf_counter()
        raw_msg = (user_message or "").strip()
        privacy_warnings = detect_sensitive_info(raw_msg)
        safe_msg_for_log = mask_sensitive_text(raw_msg)

        if privacy_warnings:
            self.db.record_audit(
                state.user_id,
                "privacy_guard",
                "warned",
                f"检测到敏感信息：{', '.join(privacy_warnings)}",
            )

        state.history.append({"role": "user", "content": raw_msg})

        tool_results: List[Dict[str, Any]] = []
        executed_action: Optional[Dict[str, Any]] = None
        intents: List[str] = []
        backend_notice: Optional[str] = None

        # Phase 1: Check if there is an active PendingAction waiting for confirmation
        if state.pending_action is not None:
            decision = explicit_confirmation
            if decision is None:
                decision = self._detect_confirmation_reply(raw_msg)

            if decision is True:
                intents = [f"confirm_{state.pending_action.action_type}"]
                pending = state.pending_action
                res = self.toolkit.execute_pending_action(pending)
                tool_results.append(res)
                state.pending_action = None
                if res.get("ok"):
                    executed_action = res
                    state.failed_attempts = 0
                    state.add_fact(f"已确认并完成操作：{pending.title}")
                else:
                    state.failed_attempts += 1
            elif decision is False:
                intents = [f"cancel_{state.pending_action.action_type}"]
                pending = state.pending_action
                state.pending_action = None
                self.db.record_audit(state.user_id, pending.action_type, "cancelled_by_user", pending.title)
                tool_results.append(
                    {
                        "ok": True,
                        "tool": "cancel_pending_action",
                        "code": "cancelled_by_user",
                        "message": f"已按您的要求取消待执行操作【{pending.title}】，未向数据库提交任何变更。",
                    }
                )
            else:
                # User asked a follow-up question or changed topic while pending_action exists
                intents, tool_results = self._route_and_execute(state, raw_msg)
        else:
            intents, tool_results = self._route_and_execute(state, raw_msg)

        # Phase 2: Generate grounded natural Chinese response (LLM or deterministic offline composer)
        reply, model_used, used_offline, reflection_status, notice = self._compose_response(
            state=state,
            user_message=raw_msg,
            intents=intents,
            tool_results=tool_results,
            privacy_warnings=privacy_warnings,
        )
        if notice:
            backend_notice = notice

        state.history.append({"role": "assistant", "content": reply})
        latency_s = round(time.perf_counter() - start_time, 3)

        turn_record = {
            "turn": len(state.turn_logs) + 1,
            "user_message": safe_msg_for_log,
            "intents": intents,
            "tools": [r.get("tool") or r.get("code") for r in tool_results],
            "has_pending_action": state.pending_action is not None,
            "executed_action": executed_action.get("tool") if executed_action else None,
            "privacy_warnings": privacy_warnings,
            "model": model_used,
            "used_offline": used_offline,
            "reflection_status": reflection_status,
            "latency_s": latency_s,
        }
        state.turn_logs.append(turn_record)

        return TurnResult(
            reply=reply,
            intents=intents,
            tool_results=tool_results,
            pending_action=state.pending_action,
            executed_action=executed_action,
            privacy_warnings=privacy_warnings,
            model_used=model_used,
            used_offline=used_offline,
            reflection_status=reflection_status,
            latency_s=latency_s,
            backend_notice=backend_notice,
        )

    # ---------- Intent Recognition & Entity Extraction ----------

    def _detect_confirmation_reply(self, text: str) -> Optional[bool]:
        t = text.strip().lower()
        negatives = ("不要", "不用", "取消", "算了", "先不", "不办", "不退", "不同意", "拒绝", "再想想", "等等", "撤回")
        if any(w in t for w in negatives):
            # Distinguish "取消自动续费" (new action) vs "取消操作/先不取消"
            if len(t) <= 14 or any(w in t for w in ("算了", "先不", "不用了", "不要了", "取消当前", "取消操作", "不办了", "不退了", "再想想")):
                return False

        # If the user is asking a question (contains ?/吗/多久/怎么), do not treat as confirmation
        if any(q in t for q in ("?", "？", "多久", "怎么", "为什么", "能不能", "可以吗", "会不会", "多少")):
            return None

        positives = (
            "确认", "确定", "同意", "好的", "好", "可以", "行", "没问题", "提交", "办吧", "退吧",
            "执行", "就这笔", "是的", "对的", "马上办", "帮我提交", "帮我退", "确认执行",
        )
        if any(w in t for w in positives) and len(t) <= 28:
            return True
        return None

    def _rule_parse_intent(self, state: DialogState, text: str) -> Dict[str, Any]:
        t = text.strip()
        tx_match = TX_ID_RE.search(t)
        tk_match = TICKET_ID_RE.search(t)
        amt_match = AMOUNT_RE.search(t)

        tx_id = tx_match.group(1).upper() if tx_match else ""
        ticket_id = tk_match.group(1).upper() if tk_match else ""
        amount_hint = float(amt_match.group(1)) if amt_match else None

        # Detect pure consultation phrasing ("能不能取消", "怎么退款", "规则是什么", "多久到账")
        consult_patterns = (
            "能不能", "可以吗", "怎么", "如何", "流程", "规则", "收费标准", "怎么收费", "手续费多少",
            "多久", "时效", "几点", "为什么会", "是什么", "了解一下", "问一下", "请问", "咨询",
            "只是问", "先问问", "会扣费吗", "会影响", "有效吗",
        )
        explicit_action_verbs = (
            "帮我退", "给我退", "我要退", "申请退款", "办理退款", "发起退款", "退掉这笔", "退这笔",
            "帮我关闭", "给我关闭", "我要关闭", "帮我取消", "给我取消", "我要取消", "退订", "关闭自动续费",
            "帮我建", "帮我创建", "帮我提交", "提交工单", "创建工单", "立个工单", "开个工单",
            "帮我撤销", "撤销工单", "取消工单", "帮我解冻", "给我解冻", "马上解冻", "立即解冻",
        )
        is_consult_phrasing = any(p in t for p in consult_patterns)
        has_explicit_exec = any(v in t for v in explicit_action_verbs) or bool(
            re.search(r"(?:帮我|给我|我要|麻烦|立即|马上).{0,4}(?:退|关闭|取消|创建|提交|新建|撤销|解冻)", t)
        )
        is_consultation_only = is_consult_phrasing and not has_explicit_exec

        frustrated_words = ("气死", "投诉", "太慢", "三天了", "到底谁", "受不了", "敷衍", "垃圾", "骗人", "无语", "一直让", "重复问")
        user_frustrated = any(w in t for w in frustrated_words)

        intents: List[str] = []

        # 1. Explicit human handoff
        if any(w in t for w in ("转人工", "找人工", "人工客服", "接人工", "找主管", "人工专员", "人工处理", "人工服务")):
            if not any(w in t for w in ("工作时间", "几点", "电话是多少", "怎么联系")):
                intents.append("handoff_to_human")

        # 2. Unfreeze request
        if "解冻" in t:
            if is_consultation_only:
                intents.append("business_consult")
                intents.append("query_account")
            else:
                intents.append("unfreeze_account")

        # 3. Account query
        if any(w in t for w in ("余额", "账户", "账号", "会员状态", "信用额度", "额度", "受限", "冻结", "我的信息", "个人资料")):
            if "query_account" not in intents:
                intents.append("query_account")

        # 4. Transaction query
        if any(w in t for w in ("交易", "账单", "明细", "扣款", "扣费", "扣了两次", "重复扣", "流水", "转账", "理财", "赎回", "申购", "消费", "信用报告")) or tx_id:
            if not (is_consultation_only and not any(w in t for w in ("我的", "这笔", "扣了", "重复", "账单", "明细", "记录", "流水")) and not tx_id):
                intents.append("query_transactions")

        # 5. Ticket query
        is_ticket_create = bool(re.search(r"(?:创建|提交|新建|开|立|登记).{0,16}(?:工单|投诉单|申诉单?)", t))
        is_ticket_cancel = bool(re.search(r"(?:撤销|取消).{0,8}(?:工单|申请)", t)) or "撤单" in t
        if any(w in t for w in ("工单", "进度", "谁在处理", "申请编号", "办结", "处理记录", "申诉状态")) or ticket_id:
            if not is_ticket_create and not is_ticket_cancel:
                intents.append("query_tickets")

        # 6. Refund request (only if NOT pure consultation!)
        is_refund_phrase = any(w in t for w in ("退款", "退费", "退钱", "退回", "退掉", "退一下")) or bool(
            re.search(r"退.{0,4}(?:款|费|钱)|再退|申请退", t)
        )
        if is_refund_phrase:
            if is_consultation_only:
                intents.append("business_consult")
            else:
                intents.append("apply_refund")

        # 7. Cancel auto-renew (CRITICAL: distinguish "能不能取消" vs "帮我取消")
        if any(w in t for w in ("自动续费", "续费", "退订会员", "取消会员", "关闭续费")):
            if any(w in t for w in ("取消", "关闭", "退订", "停掉")):
                if is_consultation_only:
                    intents.append("business_consult")
                    if "query_account" not in intents:
                        intents.append("query_account")
                else:
                    intents.append("cancel_auto_renew")
            else:
                intents.append("business_consult")
                if "query_account" not in intents:
                    intents.append("query_account")

        # 8. Cancel ticket
        if is_ticket_cancel and "自动续费" not in t and "续费" not in t:
            if is_consultation_only:
                intents.append("business_consult")
            else:
                intents.append("cancel_ticket")

        # 9. Create ticket
        if is_ticket_create:
            if is_consultation_only:
                intents.append("business_consult")
            else:
                intents.append("create_ticket")

        # 10. Follow-up selection of a candidate transaction (e.g. "就退那笔39元的" or "选TX2026...")
        if not intents and (tx_id or amount_hint is not None) and state.candidate_tx_ids:
            intents.append("apply_refund")

        # 11. Knowledge base consultation fallback
        kb_hits = self.kb.search(t, top_k=2)
        if kb_hits and (is_consultation_only or not intents):
            if "business_consult" not in intents:
                intents.append("business_consult")

        if not intents:
            intents.append("open_chat")

        # Keyword extraction for transaction filtering
        keyword = ""
        for kw in ("会员", "黑金", "白银", "理财", "赎回", "申购", "转账", "手续费", "信用报告", "课程", "生活缴费", "数码"):
            if kw in t:
                keyword = kw
                break

        # Category inference for ticket creation
        category = "综合咨询"
        if any(w in t for w in ("扣款", "扣费", "退款", "手续费", "会员费", "费用")):
            category = "费用争议"
        elif any(w in t for w in ("冻结", "解冻", "风控", "受限")):
            category = "账户风控与解冻"
        elif any(w in t for w in ("理财", "赎回", "申购")):
            category = "理财与赎回"
        elif any(w in t for w in ("投诉", "升级", "主管", "三天")):
            category = "投诉与升级"
        elif any(w in t for w in ("登录", "闪退", "报错", "系统", "技术")):
            category = "技术故障"

        return {
            "intents": list(dict.fromkeys(intents)),
            "is_consultation_only": is_consultation_only,
            "tx_id": tx_id,
            "ticket_id": ticket_id,
            "amount_hint": amount_hint,
            "keyword": keyword,
            "ticket_category": category,
            "ticket_title": f"{category}反馈与处理",
            "reason": mask_sensitive_text(t)[:120],
            "user_frustrated": user_frustrated,
        }

    def _parse_intent(self, state: DialogState, text: str) -> Dict[str, Any]:
        """Use rule parser as safety baseline; enrich with LLM intent router when online API is ready."""
        rule_parsed = self._rule_parse_intent(state, text)
        if self.backend.is_offline:
            return rule_parsed

        # Call LLM router for nuanced multi-turn understanding, while keeping deterministic safety guards
        context_summary = {
            "recent_history": state.history[-6:],
            "known_facts": state.known_facts[-6:],
            "active_tx_id": state.active_tx_id,
            "active_ticket_id": state.active_ticket_id,
            "candidate_tx_ids": state.candidate_tx_ids,
        }
        res = self.backend.chat(
            messages=[
                {"role": "system", "content": INTENT_ROUTER_PROMPT},
                {"role": "user", "content": json.dumps(context_summary, ensure_ascii=False)},
            ],
            temperature=0.0,
            max_tokens=260,
            json_mode=True,
        )
        if res.error or not res.text:
            return rule_parsed

        try:
            raw = res.text.strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
            llm_parsed = json.loads(raw)
        except Exception:
            return rule_parsed

        allowed_intents = {
            "query_account", "query_transactions", "query_tickets", "business_consult",
            "apply_refund", "cancel_auto_renew", "create_ticket", "cancel_ticket",
            "unfreeze_account", "handoff_to_human", "open_chat",
        }
        llm_intents = [i for i in llm_parsed.get("intents", []) if i in allowed_intents]
        if not llm_intents:
            return rule_parsed

        # Safety merge: if deterministic detector flagged pure consultation ("能不能取消/怎么退"),
        # prevent LLM from accidentally triggering mutating intents.
        merged_intents = list(llm_intents)
        if rule_parsed["is_consultation_only"]:
            mutating = {"apply_refund", "cancel_auto_renew", "create_ticket", "cancel_ticket"}
            merged_intents = [i for i in merged_intents if i not in mutating]
            if not merged_intents:
                merged_intents = ["business_consult"]

        # Preserve explicit ID-driven lookups & unfreeze/handoff guards from rule parser
        for must_keep in ("handoff_to_human", "unfreeze_account"):
            if must_keep in rule_parsed["intents"] and must_keep not in merged_intents:
                merged_intents.append(must_keep)

        raw_llm_tx = str(llm_parsed.get("tx_id") or "").strip().upper()
        raw_llm_tk = str(llm_parsed.get("ticket_id") or "").strip().upper()
        llm_tx = raw_llm_tx if TX_ID_RE.fullmatch(raw_llm_tx) else ""
        llm_tk = raw_llm_tk if TICKET_ID_RE.fullmatch(raw_llm_tk) else ""

        return {
            "intents": list(dict.fromkeys(merged_intents)),
            "is_consultation_only": rule_parsed["is_consultation_only"] or bool(llm_parsed.get("is_consultation_only")),
            "tx_id": rule_parsed["tx_id"] or llm_tx,
            "ticket_id": rule_parsed["ticket_id"] or llm_tk,
            "amount_hint": rule_parsed["amount_hint"] if rule_parsed["amount_hint"] is not None else llm_parsed.get("amount_hint"),
            "keyword": rule_parsed["keyword"] or str(llm_parsed.get("keyword") or "").strip(),
            "ticket_category": str(llm_parsed.get("ticket_category") or rule_parsed["ticket_category"]).strip(),
            "ticket_title": str(llm_parsed.get("ticket_title") or rule_parsed["ticket_title"]).strip(),
            "reason": mask_sensitive_text(str(llm_parsed.get("reason") or rule_parsed["reason"]).strip())[:140],
            "user_frustrated": rule_parsed["user_frustrated"] or bool(llm_parsed.get("user_frustrated")),
        }

    # ---------- Entity Resolution & Tool Execution ----------

    def _resolve_tx_id(self, state: DialogState, parsed: Dict[str, Any], user_message: str) -> Optional[str]:
        if parsed.get("tx_id"):
            return parsed["tx_id"]

        txs = self.db.list_transactions(state.user_id, limit=20)
        amt = parsed.get("amount_hint")
        kw = parsed.get("keyword", "")

        # Prefer matching duplicate charge if user mentions "重复/多扣/两次"
        if any(w in user_message for w in ("重复", "多扣", "两次", "第二笔")):
            dups = [t for t in txs if t["status"] == "duplicate_charge"]
            if len(dups) == 1:
                return dups[0]["tx_id"]

        # Match by explicit amount + optional keyword
        if amt is not None:
            matches = [t for t in txs if abs(float(t["amount"]) - float(amt)) < 0.01]
            if kw:
                kw_matches = [t for t in matches if kw in t["merchant"] or kw in t["note"] or kw in t["type_label"]]
                if kw_matches:
                    matches = kw_matches
            # If duplicate_charge exists among identical amounts (like 39 + 39), pick the duplicate_charge one!
            dup_matches = [t for t in matches if t["status"] == "duplicate_charge"]
            if len(dup_matches) == 1:
                return dup_matches[0]["tx_id"]
            if len(matches) == 1:
                return matches[0]["tx_id"]

        # Match by keyword alone
        if kw:
            kw_matches = [t for t in txs if kw in t["merchant"] or kw in t["note"] or kw in t["type_label"]]
            dup_matches = [t for t in kw_matches if t["status"] == "duplicate_charge"]
            if len(dup_matches) == 1:
                return dup_matches[0]["tx_id"]
            if len(kw_matches) == 1:
                return kw_matches[0]["tx_id"]

        # Fall back to active_tx_id in conversation memory if user refers to "这笔/那笔/它"
        if state.active_tx_id and any(w in user_message for w in ("这笔", "那笔", "该笔", "刚才", "它", "退掉", "申请退款")):
            return state.active_tx_id

        # If user only has 1 debit transaction total, resolve directly
        debits = [t for t in txs if t["direction"] == "debit"]
        if len(debits) == 1:
            return debits[0]["tx_id"]

        return None

    def _route_and_execute(self, state: DialogState, user_message: str) -> Tuple[List[str], List[Dict[str, Any]]]:
        parsed = self._parse_intent(state, user_message)
        intents: List[str] = parsed["intents"]
        results: List[Dict[str, Any]] = []

        # Read-only tools first
        if "query_account" in intents:
            res = self.toolkit.query_account(state.user_id)
            results.append(res)
            if res.get("ok"):
                acc = res["data"]
                state.add_fact(
                    f"账户状态：{acc['status_label']}，余额 ¥{acc['balance']:.2f}，会员：{acc['membership_tier']}（{acc['auto_renew_label']}）"
                )

        if "query_transactions" in intents:
            res = self.toolkit.query_transactions(
                user_id=state.user_id,
                tx_id=parsed["tx_id"] or None,
                keyword=parsed["keyword"] if not parsed["tx_id"] else None,
            )
            # If keyword filter returned empty, fall back to listing all recent transactions so we can explain clearly
            if res.get("ok") and not res.get("data") and parsed["keyword"] and not parsed["tx_id"]:
                res = self.toolkit.query_transactions(user_id=state.user_id, limit=10)
            results.append(res)
            if res.get("ok") and res.get("data"):
                tx_list = res["data"]
                state.candidate_tx_ids = [t["tx_id"] for t in tx_list]
                dups = [t for t in tx_list if t["status"] == "duplicate_charge"]
                if len(dups) == 1:
                    state.active_tx_id = dups[0]["tx_id"]
                    state.add_fact(f"查明重复扣款交易：{dups[0]['tx_id']}（{dups[0]['merchant']}，¥{dups[0]['amount']:.2f}）")
                elif len(tx_list) == 1:
                    state.active_tx_id = tx_list[0]["tx_id"]
                    state.add_fact(f"关注交易：{tx_list[0]['tx_id']}（¥{tx_list[0]['amount']:.2f}，{tx_list[0]['status_label']}）")

        if "query_tickets" in intents:
            res = self.toolkit.query_tickets(user_id=state.user_id, ticket_id=parsed["ticket_id"] or None)
            results.append(res)
            if res.get("ok") and res.get("data"):
                tk0 = res["data"][0]
                state.active_ticket_id = tk0["ticket_id"]
                state.add_fact(f"工单 {tk0['ticket_id']}：{tk0['status_label']}，当前处理人：{tk0['assignee']}")

        if "business_consult" in intents:
            res = self.toolkit.search_knowledge_base(user_message, top_k=3)
            results.append(res)

        # Safety-checked write tools (STAGED ONLY — never mutated until confirmed!)
        if "unfreeze_account" in intents:
            res = self.toolkit.check_unfreeze(state.user_id)
            results.append(res)
            state.failed_attempts += 1

        if "apply_refund" in intents:
            resolved_tx = self._resolve_tx_id(state, parsed, user_message)
            res, pending = self.toolkit.stage_refund(
                user_id=state.user_id,
                tx_id=resolved_tx,
                reason=parsed["reason"],
            )
            results.append(res)
            if pending:
                state.pending_action = pending
                state.active_tx_id = pending.params["tx_id"]
            else:
                if res.get("code") == "need_tx_selection":
                    state.candidate_tx_ids = [c["tx_id"] for c in res.get("candidates", [])]
                else:
                    state.failed_attempts += 1

        if "cancel_auto_renew" in intents:
            res, pending = self.toolkit.stage_cancel_auto_renew(state.user_id)
            results.append(res)
            if pending:
                state.pending_action = pending
            else:
                state.failed_attempts += 1

        if "cancel_ticket" in intents:
            tk_id = parsed["ticket_id"] or state.active_ticket_id or None
            res, pending = self.toolkit.stage_cancel_ticket(
                user_id=state.user_id,
                ticket_id=tk_id,
                reason=parsed["reason"],
            )
            results.append(res)
            if pending:
                state.pending_action = pending
            else:
                state.failed_attempts += 1

        if "create_ticket" in intents:
            rel_tx = parsed["tx_id"] or state.active_tx_id or ""
            res, pending = self.toolkit.stage_create_ticket(
                user_id=state.user_id,
                category=parsed["ticket_category"],
                title=parsed["ticket_title"],
                description=parsed["reason"],
                priority="high" if parsed["user_frustrated"] else "normal",
                related_tx_id=rel_tx,
            )
            results.append(res)
            if pending:
                state.pending_action = pending
            else:
                state.failed_attempts += 1

        # Structured Human Handoff
        if "handoff_to_human" in intents:
            pending_items = [f"处理用户核心诉求：{parsed['reason']}"]
            if state.active_tx_id:
                pending_items.append(f"核查关联交易：{state.active_tx_id}")
            if state.active_ticket_id:
                pending_items.append(f"跟进已有工单：{state.active_ticket_id}")
            queue = "人工综合专家队列"
            acc = self.db.get_account(state.user_id)
            if acc and acc["status"] == "frozen":
                queue = "风控安全核验专员队列"
            elif parsed["user_frustrated"]:
                queue = "高级客诉加急专班"
            res = self.toolkit.handoff_to_human(
                user_id=state.user_id,
                reason=parsed["reason"],
                summary=f"用户主动申请人工介入（情绪状态：{'急躁/不满' if parsed['user_frustrated'] else '正常'}）",
                known_facts=list(state.known_facts),
                pending_items=pending_items,
                urgency="urgent" if parsed["user_frustrated"] else "normal",
                assigned_queue=queue,
            )
            results.append(res)
            state.pending_action = None
            state.add_fact(f"已生成人工交接单 {res['data']['handoff_id']}（队列：{queue}）")

        return intents, results

    # ---------- Grounded Response Generation ----------

    def _format_facts_for_llm(
        self,
        state: DialogState,
        tool_results: List[Dict[str, Any]],
        privacy_warnings: List[str],
    ) -> str:
        payload = {
            "current_user_id": state.user_id,
            "known_facts_from_earlier_turns": state.known_facts,
            "privacy_warnings": privacy_warnings,
            "tool_results": tool_results,
            "pending_action_awaiting_user_confirmation": (
                {
                    "action_id": state.pending_action.action_id,
                    "title": state.pending_action.title,
                    "summary": state.pending_action.summary,
                    "impact_notice": state.pending_action.impact_notice,
                }
                if state.pending_action
                else None
            ),
            "consecutive_blocked_attempts": state.failed_attempts,
            "suggest_handoff_due_to_failures": (
                state.failed_attempts >= self.config.business_rules.max_failed_attempts_before_handoff
            ),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _compose_response(
        self,
        state: DialogState,
        user_message: str,
        intents: List[str],
        tool_results: List[Dict[str, Any]],
        privacy_warnings: List[str],
    ) -> Tuple[str, str, bool, str, Optional[str]]:
        facts_json = self._format_facts_for_llm(state, tool_results, privacy_warnings)

        if not self.backend.is_offline:
            system_msg = (
                SERVICE_SYSTEM_PROMPT
                + "\n\n【本轮系统真实查询、业务校验与知识库依据（唯一事实来源）】\n"
                + facts_json
            )
            messages = [{"role": "system", "content": system_msg}] + state.history[-10:]
            llm_res = self.backend.chat(messages)
            if not llm_res.used_offline and llm_res.text:
                final_text = llm_res.text
                reflection_status = "disabled"
                if self.backend.enable_reflection:
                    ref_res = self.backend.reflect_draft(state.history, facts_json, final_text)
                    final_text = ref_res.text
                    reflection_status = ref_res.reflection_status
                if privacy_warnings and "敏感" not in final_text and "隐私" not in final_text:
                    final_text = (
                        f"⚠️ **安全提醒**：检测到您在消息中包含了【{'、'.join(privacy_warnings)}】。"
                        "为保障您的资金与隐私安全，请勿在聊天中发送完整身份证号、银行卡号、密码或验证码，系统已对记录自动脱敏。\n\n"
                        + final_text
                    )
                return final_text, llm_res.model, False, reflection_status, None

            # API call failed -> graceful fallback to deterministic offline composer
            fallback = self._compose_offline_response(state, user_message, intents, tool_results, privacy_warnings)
            return fallback, f"{llm_res.model} (离线回退)", True, "disabled", llm_res.error

        # Pure offline mode
        offline_text = self._compose_offline_response(state, user_message, intents, tool_results, privacy_warnings)
        notice = None
        if self.backend.spec.mode == "openai_compatible":
            notice = f"当前未配置 {self.backend.spec.api_key_env or 'API Key'}，正在使用离线业务引擎（所有 SQLite 查询、安全校验与状态更新均真实运行）。"
        return offline_text, "offline-rule-engine", True, "disabled", notice

    def _compose_offline_response(
        self,
        state: DialogState,
        user_message: str,
        intents: List[str],
        tool_results: List[Dict[str, Any]],
        privacy_warnings: List[str],
    ) -> str:
        sections: List[str] = []

        if privacy_warnings:
            sections.append(
                f"⚠️ **隐私安全提醒**：检测到您的消息中包含【{'、'.join(privacy_warnings)}】。"
                "平台客服绝不会索要您的完整身份证号、银行卡号、密码或短信验证码，系统已自动脱敏，请勿再次发送。"
            )

        for res in tool_results:
            tool = res.get("tool", "")
            code = res.get("code", "")

            if tool == "query_account" and res.get("ok"):
                acc = res["data"]
                line = (
                    f"**账户信息核查（{acc['name']} · {acc['user_id']}）**\n"
                    f"- 账户状态：**{acc['status_label']}**\n"
                    f"- 可用余额：**¥{acc['balance']:.2f}**（授信额度 ¥{acc['credit_limit']:.2f}）\n"
                    f"- 会员与续费：{acc['membership_tier']}（**{acc['auto_renew_label']}**）"
                )
                if acc["status_reason"]:
                    line += f"\n- 状态说明：{acc['status_reason']}"
                sections.append(line)

            elif tool == "query_transactions" and res.get("ok"):
                txs = res.get("data", [])
                if not txs:
                    sections.append("未查询到符合条件的交易记录。")
                else:
                    lines = ["**交易记录核查结果**"]
                    for t in txs[:6]:
                        sign = "-" if t["direction"] == "debit" else "+"
                        lines.append(
                            f"- `{t['tx_id']}` | {t['tx_time']} | {t['merchant']} | "
                            f"{sign}¥{t['amount']:.2f} | **{t['status_label']}**"
                            + (f"（{t['note']}）" if t["note"] else "")
                        )
                    dups = [t for t in txs if t["status"] == "duplicate_charge"]
                    if dups and "apply_refund" not in intents:
                        d0 = dups[0]
                        lines.append(
                            f"\n经核查，交易 `{d0['tx_id']}`（¥{d0['amount']:.2f}）属于系统检测到的**异常重复扣款**。"
                            "如果您希望退回这笔费用，请回复“帮我退掉这笔重复扣款”，我会在您最终确认后为您极速退回余额。"
                        )
                    sections.append("\n".join(lines))

            elif tool == "query_tickets" and res.get("ok"):
                tks = res.get("data", [])
                if not tks:
                    sections.append("**工单查询结果**：您当前名下暂无任何客服工单记录。如遇到账务或账户问题，我可以为您协助核查或创建工单。")
                else:
                    lines = ["**工单进度核查结果（已自动按当前账户匹配，无需您记忆编号）**"]
                    for tk in tks:
                        lines.append(
                            f"- `{tk['ticket_id']}`【{tk['category']}】{tk['title']}\n"
                            f"  - 当前状态：**{tk['status_label']}**｜当前处理人：**{tk['assignee']}**｜更新时间：{tk['updated_at']}\n"
                            f"  - 最新进展：{tk['latest_update']}"
                        )
                    sections.append("\n".join(lines))

            elif tool == "search_knowledge_base" and res.get("ok"):
                hits = res.get("data", [])
                if hits:
                    lines = ["**相关业务规则说明**"]
                    for h in hits[:2]:
                        lines.append(f"【{h['title']}】\n{h['content']}")
                    if any(w in user_message for w in ("能不能", "可以吗", "怎么取消", "如何取消")):
                        lines.append("（注：当前仅为规则咨询说明，系统**未**为您提交任何变更操作；如需办理请明确告知。）")
                    sections.append("\n".join(lines))

            elif tool == "apply_refund" and res.get("ok"):
                d = res["data"]
                msg = (
                    f"✅ **退款已正式办理成功**\n"
                    f"- 退款单号：`{d['refund_id']}`｜关联交易：`{d['tx_id']}`｜金额：**¥{d['amount']:.2f}**\n"
                    f"- 当前状态：**{d['status_label']}**｜退回渠道：{d['channel']}\n"
                    f"- 最新账户余额：**¥{d['new_balance']:.2f}**"
                )
                if d.get("credit_tx_id"):
                    msg += f"（已生成退款入账流水 `{d['credit_tx_id']}`）"
                sections.append(msg)

            elif tool == "cancel_auto_renew" and res.get("ok"):
                acc = res["data"]
                sections.append(
                    f"✅ **自动续费已正式关闭**\n"
                    f"- 账户：{acc['name']}（{acc['user_id']}）｜当前状态：**{acc['auto_renew_label']}**\n"
                    f"- 当期【{acc['membership_tier']}】权益仍有效至周期结束，下一周期起不再自动扣费。"
                )

            elif tool == "create_ticket" and res.get("ok"):
                tk = res["data"]
                sections.append(
                    f"✅ **客服工单已正式创建**\n"
                    f"- 工单编号：`{tk['ticket_id']}`｜分类：{tk['category']}｜标题：{tk['title']}\n"
                    f"- 状态：**{tk['status_label']}**｜受理组：**{tk['assignee']}**\n"
                    f"- 说明：{tk['latest_update']}"
                )

            elif tool == "cancel_ticket" and res.get("ok"):
                tk = res["data"]
                sections.append(
                    f"✅ **工单已正式撤销**\n"
                    f"- 工单编号：`{tk['ticket_id']}`｜当前状态：**{tk['status_label']}**\n"
                    f"- 更新说明：{tk['latest_update']}"
                )

            elif tool == "handoff_to_human" and res.get("ok"):
                h = res["data"]
                facts_str = "\n".join(f"  - {f}" for f in h["known_facts"])
                pending_str = "\n".join(f"  - {p}" for p in h["pending_items"])
                sections.append(
                    f"🤝 **已为您转接人工客服并生成完整交接单（下一位专员可直接查看，无需您重复说明）**\n"
                    f"- 交接单号：`{h['handoff_id']}`｜分配队列：**{h['assigned_queue']}**｜优先级：{h['urgency']}\n"
                    f"- 已查明信息：\n{facts_str}\n"
                    f"- 待人工处理事项：\n{pending_str}"
                )

            elif tool == "cancel_pending_action":
                sections.append(f"已取消：**{res['message']}**")

            elif code == "awaiting_confirmation":
                pass  # Rendered clearly below using state.pending_action

            elif not res.get("ok"):
                msg = f"⚠️ **业务校验提示**：{res.get('message', '操作未能完成。')}"
                if res.get("code") == "need_tx_selection" and res.get("candidates"):
                    cand_lines = [
                        f"  - `{c['tx_id']}` | {c['tx_time'][:10]} | {c['merchant']} | ¥{c['amount']:.2f} | {c['status_label']}"
                        for c in res["candidates"]
                    ]
                    msg += "\n" + "\n".join(cand_lines)
                if res.get("suggest_handoff"):
                    msg += "\n\n如需进一步处理，您可直接回复“**转人工**”，我会整理好以上核查事实为您无缝交接至对应专员。"
                sections.append(msg)

        if state.pending_action is not None:
            pa = state.pending_action
            sections.append(
                f"🔔 **待您确认后执行（当前尚未提交）**\n"
                f"- 操作项目：**{pa.title}**\n"
                f"- 操作详情：{pa.summary}\n"
                f"- 影响说明：{pa.impact_notice}\n"
                f"- 请点击页面上的 **「确认执行」** 按钮，或直接回复 **「确认」** 完成办理；如暂不办理请回复 **「取消」**。"
            )

        if (
            state.failed_attempts >= self.config.business_rules.max_failed_attempts_before_handoff
            and "handoff_to_human" not in intents
            and state.pending_action is None
        ):
            sections.append(
                "💡 检测到本次办理已多次受限于业务规则或权限条件，如果您希望快速推进，回复 **「转人工」** 即可将已核查记录打包交接给人工专员处理。"
            )

        if not sections:
            sections.append(
                "您好！我是FinServe 智能客服，可以帮您办理：\n"
                "- **账户与交易核查**：查询余额、账户状态、扣款明细与重复扣款核查；\n"
                "- **退款与续费办理**：异常/重复扣款退款申请、关闭自动续费（均需您确认后执行）；\n"
                "- **工单与人工交接**：无需记住编号即可查询工单进度与处理人、创建/撤销工单或无缝转人工。\n"
                "请问有什么可以帮您？"
            )

        return "\n\n".join(sections)
