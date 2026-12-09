"""Business tool layer connecting dialog actions to safety checks, KB, and SQLite."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from .config import BusinessRules
from .database import MockFinanceDB
from .knowledge_base import KnowledgeBase
from .safety import (
    PendingAction,
    mask_sensitive_text,
    validate_cancel_auto_renew,
    validate_cancel_ticket,
    validate_create_ticket,
    validate_refund_request,
    validate_unfreeze_account,
)


class BusinessToolkit:
    """Encapsulates all read tools, staged write tools (requiring confirmation), and handoff."""

    def __init__(self, db: MockFinanceDB, kb: KnowledgeBase, rules: BusinessRules):
        self.db = db
        self.kb = kb
        self.rules = rules

    # ---------- Read-only tools (safe to execute immediately) ----------

    def query_account(self, user_id: str) -> Dict[str, Any]:
        account = self.db.get_account(user_id)
        if not account:
            return {"ok": False, "code": "account_not_found", "message": f"未找到账户 {user_id}。"}
        self.db.record_audit(user_id, "query_account", "ok", f"status={account['status']}, balance={account['balance']:.2f}")
        return {"ok": True, "tool": "query_account", "data": account}

    def query_transactions(
        self,
        user_id: str,
        tx_id: Optional[str] = None,
        status: Optional[str] = None,
        tx_type: Optional[str] = None,
        keyword: Optional[str] = None,
        limit: int = 10,
    ) -> Dict[str, Any]:
        if tx_id:
            tx = self.db.get_transaction_by_id(tx_id)
            if not tx:
                self.db.record_audit(user_id, "query_transactions", "not_found", f"tx_id={tx_id}")
                return {"ok": False, "code": "tx_not_found", "message": f"未查询到交易编号 {tx_id}。"}
            if tx["user_id"] != user_id:
                self.db.record_audit(user_id, "query_transactions", "denied", f"cross_user tx_id={tx_id}")
                return {
                    "ok": False,
                    "code": "cross_user_denied",
                    "message": f"交易编号 {tx_id} 不属于当前登录账户，无法查看他人交易记录。",
                }
            refund = self.db.get_refund_for_tx(tx["tx_id"])
            self.db.record_audit(user_id, "query_transactions", "ok", f"tx_id={tx['tx_id']}")
            return {"ok": True, "tool": "query_transactions", "data": [tx], "related_refund": refund}

        rows = self.db.list_transactions(
            user_id=user_id,
            status=status,
            tx_type=tx_type,
            keyword=keyword,
            limit=limit,
        )
        refunds = self.db.list_refunds(user_id)
        self.db.record_audit(user_id, "query_transactions", "ok", f"count={len(rows)}, keyword={keyword or ''}")
        return {"ok": True, "tool": "query_transactions", "data": rows, "refunds": refunds}

    def query_tickets(self, user_id: str, ticket_id: Optional[str] = None) -> Dict[str, Any]:
        if ticket_id:
            tk = self.db.get_ticket_by_id(ticket_id)
            if not tk:
                self.db.record_audit(user_id, "query_tickets", "not_found", f"ticket_id={ticket_id}")
                return {"ok": False, "code": "ticket_not_found", "message": f"未查询到工单编号 {ticket_id}。"}
            if tk["user_id"] != user_id:
                self.db.record_audit(user_id, "query_tickets", "denied", f"cross_user ticket_id={ticket_id}")
                return {
                    "ok": False,
                    "code": "cross_user_denied",
                    "message": f"工单编号 {ticket_id} 不属于当前登录账户，无法查看他人工单。",
                }
            self.db.record_audit(user_id, "query_tickets", "ok", f"ticket_id={tk['ticket_id']}")
            return {"ok": True, "tool": "query_tickets", "data": [tk]}

        rows = self.db.list_tickets(user_id)
        self.db.record_audit(user_id, "query_tickets", "ok", f"count={len(rows)}")
        return {"ok": True, "tool": "query_tickets", "data": rows}

    def search_knowledge_base(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        hits = self.kb.search(query, top_k=top_k)
        return {"ok": True, "tool": "search_knowledge_base", "query": query, "data": hits}

    # ---------- Two-phase write tools: Stage first, execute ONLY after explicit confirmation ----------

    def stage_refund(
        self,
        user_id: str,
        tx_id: Optional[str],
        reason: str = "用户申请退款",
    ) -> Tuple[Dict[str, Any], Optional[PendingAction]]:
        """Validate a refund request and stage a PendingAction without mutating the DB."""
        if not tx_id:
            # Find candidate debit transactions for this user so we never blindly ask for an ID!
            txs = self.db.list_transactions(user_id, limit=15)
            dups = [t for t in txs if t["status"] == "duplicate_charge"]
            if len(dups) == 1:
                tx_id = dups[0]["tx_id"]
            else:
                eligible = [t for t in txs if t["direction"] == "debit" and t["status"] in ("success", "duplicate_charge")]
                return (
                    {
                        "ok": False,
                        "code": "need_tx_selection",
                        "message": "检测到您未指定具体交易编号，我已为您列出近期可核查的扣款记录，请告诉我需要处理哪一笔（说金额、商户或交易号均可）。",
                        "candidates": eligible[:5],
                    },
                    None,
                )

        check = validate_refund_request(self.db, self.rules, user_id, tx_id)
        if not check.allowed:
            self.db.record_audit(user_id, "stage_refund", f"blocked:{check.code}", f"tx_id={tx_id} | {check.message}")
            return (
                {
                    "ok": False,
                    "code": check.code,
                    "message": check.message,
                    "suggest_handoff": check.suggest_handoff,
                    "handoff_queue": check.handoff_queue,
                },
                None,
            )

        tx = check.metadata["tx"]
        instant = bool(check.metadata["instant_to_balance"])
        channel_hint = check.metadata["channel_hint"]
        clean_reason = mask_sensitive_text(reason or "异常/争议扣款退款申请")
        pending = PendingAction(
            action_id=f"ACT-{uuid.uuid4().hex[:8].upper()}",
            action_type="apply_refund",
            user_id=user_id,
            title=f"提交退款申请（{tx['tx_id']} · ¥{tx['amount']:.2f}）",
            summary=(
                f"交易编号：{tx['tx_id']}｜商户：{tx['merchant']}｜金额：¥{tx['amount']:.2f}｜"
                f"退款原因：{clean_reason}"
            ),
            impact_notice=f"{channel_hint}；确认执行后将正式写入退款单并更新交易状态。",
            params={
                "tx_id": tx["tx_id"],
                "amount": float(tx["amount"]),
                "merchant": tx["merchant"],
                "reason": clean_reason,
                "instant_to_balance": instant,
            },
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.db.record_audit(user_id, "stage_refund", "awaiting_confirmation", f"tx_id={tx['tx_id']}, amount={tx['amount']:.2f}")
        return (
            {
                "ok": True,
                "code": "awaiting_confirmation",
                "tool": "stage_refund",
                "message": f"已完成退款条件与安全校验，等待您最终确认后提交。",
                "tx": tx,
                "instant_to_balance": instant,
                "channel_hint": channel_hint,
            },
            pending,
        )

    def stage_cancel_auto_renew(self, user_id: str) -> Tuple[Dict[str, Any], Optional[PendingAction]]:
        check = validate_cancel_auto_renew(self.db, user_id)
        if not check.allowed:
            self.db.record_audit(user_id, "stage_cancel_auto_renew", f"blocked:{check.code}", check.message)
            return (
                {
                    "ok": False,
                    "code": check.code,
                    "message": check.message,
                    "suggest_handoff": check.suggest_handoff,
                    "handoff_queue": check.handoff_queue,
                },
                None,
            )
        account = check.metadata["account"]
        pending = PendingAction(
            action_id=f"ACT-{uuid.uuid4().hex[:8].upper()}",
            action_type="cancel_auto_renew",
            user_id=user_id,
            title=f"关闭【{account['membership_tier']}】自动续费",
            summary=f"账户：{account['name']}（{user_id}）｜会员类型：{account['membership_tier']}",
            impact_notice="关闭后当期已购会员权益仍有效至周期结束，下一周期不再自动扣费。",
            params={"membership_tier": account["membership_tier"]},
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.db.record_audit(user_id, "stage_cancel_auto_renew", "awaiting_confirmation", account["membership_tier"])
        return (
            {
                "ok": True,
                "code": "awaiting_confirmation",
                "tool": "stage_cancel_auto_renew",
                "message": "已核验当前账户自动续费处于开启状态，请确认是否立即关闭自动续费。",
            },
            pending,
        )

    def stage_create_ticket(
        self,
        user_id: str,
        category: str,
        title: str,
        description: str,
        priority: str = "normal",
        related_tx_id: str = "",
    ) -> Tuple[Dict[str, Any], Optional[PendingAction]]:
        clean_title = mask_sensitive_text(title or f"{category}客服工单")[:80]
        clean_desc = mask_sensitive_text(description or clean_title)[:400]
        check = validate_create_ticket(self.db, user_id, category, clean_title, related_tx_id)
        if not check.allowed:
            self.db.record_audit(user_id, "stage_create_ticket", f"blocked:{check.code}", check.message)
            return (
                {
                    "ok": False,
                    "code": check.code,
                    "message": check.message,
                    "existing_ticket": check.metadata.get("existing_ticket"),
                },
                None,
            )
        pending = PendingAction(
            action_id=f"ACT-{uuid.uuid4().hex[:8].upper()}",
            action_type="create_ticket",
            user_id=user_id,
            title=f"创建客服工单（{category}）",
            summary=f"分类：{category}｜标题：{clean_title}" + (f"｜关联交易：{related_tx_id.upper()}" if related_tx_id else ""),
            impact_notice="确认后将正式生成工单编号并分派至对应业务处理组（预计 24 小时内响应）。",
            params={
                "category": category,
                "title": clean_title,
                "description": clean_desc,
                "priority": priority,
                "related_tx_id": (related_tx_id or "").strip().upper(),
            },
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.db.record_audit(user_id, "stage_create_ticket", "awaiting_confirmation", f"category={category}, title={clean_title}")
        return (
            {
                "ok": True,
                "code": "awaiting_confirmation",
                "tool": "stage_create_ticket",
                "message": "工单信息已整理完毕，请确认是否正式提交。",
            },
            pending,
        )

    def stage_cancel_ticket(
        self,
        user_id: str,
        ticket_id: Optional[str],
        reason: str = "用户主动撤销",
    ) -> Tuple[Dict[str, Any], Optional[PendingAction]]:
        if not ticket_id:
            tickets = [t for t in self.db.list_tickets(user_id) if t["status"] in ("open", "in_progress")]
            if len(tickets) == 1:
                ticket_id = tickets[0]["ticket_id"]
            elif not tickets:
                return (
                    {
                        "ok": False,
                        "code": "no_cancellable_ticket",
                        "message": "您当前没有可自助撤销的“待受理/处理中”工单。",
                    },
                    None,
                )
            else:
                return (
                    {
                        "ok": False,
                        "code": "need_ticket_selection",
                        "message": "您有多条处理中的工单，请告知要撤销哪一条工单编号。",
                        "candidates": tickets,
                    },
                    None,
                )

        check = validate_cancel_ticket(self.db, user_id, ticket_id)
        if not check.allowed:
            self.db.record_audit(user_id, "stage_cancel_ticket", f"blocked:{check.code}", check.message)
            return (
                {
                    "ok": False,
                    "code": check.code,
                    "message": check.message,
                    "suggest_handoff": check.suggest_handoff,
                },
                None,
            )
        ticket = check.metadata["ticket"]
        pending = PendingAction(
            action_id=f"ACT-{uuid.uuid4().hex[:8].upper()}",
            action_type="cancel_ticket",
            user_id=user_id,
            title=f"撤销工单（{ticket['ticket_id']}）",
            summary=f"工单号：{ticket['ticket_id']}｜标题：{ticket['title']}｜当前状态：{ticket['status_label']}",
            impact_notice="撤销后该工单将停止处理且不可恢复。",
            params={"ticket_id": ticket["ticket_id"], "reason": mask_sensitive_text(reason)},
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.db.record_audit(user_id, "stage_cancel_ticket", "awaiting_confirmation", f"ticket_id={ticket['ticket_id']}")
        return (
            {
                "ok": True,
                "code": "awaiting_confirmation",
                "tool": "stage_cancel_ticket",
                "message": "请确认是否撤销该工单。",
                "ticket": ticket,
            },
            pending,
        )

    def check_unfreeze(self, user_id: str) -> Dict[str, Any]:
        check = validate_unfreeze_account(self.db, user_id)
        self.db.record_audit(user_id, "unfreeze_account", f"blocked:{check.code}", check.message)
        return {
            "ok": False,
            "code": check.code,
            "message": check.message,
            "suggest_handoff": check.suggest_handoff,
            "handoff_queue": check.handoff_queue,
        }

    # ---------- Final commit after user confirmation ----------

    def execute_pending_action(self, pending: PendingAction) -> Dict[str, Any]:
        """Re-validate business rules and commit the confirmed action to SQLite."""
        if pending.action_type == "apply_refund":
            tx_id = pending.params["tx_id"]
            recheck = validate_refund_request(self.db, self.rules, pending.user_id, tx_id)
            if not recheck.allowed:
                self.db.record_audit(pending.user_id, "apply_refund", f"recheck_blocked:{recheck.code}", recheck.message)
                return {"ok": False, "code": recheck.code, "message": recheck.message}
            res = self.db.execute_refund(
                user_id=pending.user_id,
                tx_id=tx_id,
                amount=float(pending.params["amount"]),
                reason=pending.params["reason"],
                instant_to_balance=bool(recheck.metadata["instant_to_balance"]),
            )
            return {"ok": True, "tool": "apply_refund", "data": res}

        if pending.action_type == "cancel_auto_renew":
            recheck = validate_cancel_auto_renew(self.db, pending.user_id)
            if not recheck.allowed:
                self.db.record_audit(pending.user_id, "cancel_auto_renew", f"recheck_blocked:{recheck.code}", recheck.message)
                return {"ok": False, "code": recheck.code, "message": recheck.message}
            account = self.db.execute_cancel_auto_renew(pending.user_id)
            return {"ok": True, "tool": "cancel_auto_renew", "data": account}

        if pending.action_type == "create_ticket":
            p = pending.params
            recheck = validate_create_ticket(
                self.db,
                pending.user_id,
                p["category"],
                p["title"],
                p.get("related_tx_id", ""),
            )
            if not recheck.allowed:
                self.db.record_audit(pending.user_id, "create_ticket", f"recheck_blocked:{recheck.code}", recheck.message)
                return {"ok": False, "code": recheck.code, "message": recheck.message}
            tk = self.db.execute_create_ticket(
                user_id=pending.user_id,
                category=p["category"],
                title=p["title"],
                description=p["description"],
                priority=p.get("priority", "normal"),
                related_tx_id=p.get("related_tx_id", ""),
            )
            return {"ok": True, "tool": "create_ticket", "data": tk}

        if pending.action_type == "cancel_ticket":
            p = pending.params
            recheck = validate_cancel_ticket(self.db, pending.user_id, p["ticket_id"])
            if not recheck.allowed:
                self.db.record_audit(pending.user_id, "cancel_ticket", f"recheck_blocked:{recheck.code}", recheck.message)
                return {"ok": False, "code": recheck.code, "message": recheck.message}
            tk = self.db.execute_cancel_ticket(pending.user_id, p["ticket_id"], p.get("reason", "用户主动撤销"))
            return {"ok": True, "tool": "cancel_ticket", "data": tk}

        return {"ok": False, "code": "unknown_action", "message": f"未知待确认操作类型：{pending.action_type}"}

    # ---------- Structured human handoff ----------

    def handoff_to_human(
        self,
        user_id: str,
        reason: str,
        summary: str,
        known_facts: List[str],
        pending_items: List[str],
        urgency: str = "normal",
        assigned_queue: str = "人工综合专家队列",
    ) -> Dict[str, Any]:
        account = self.db.get_account(user_id)
        facts = list(known_facts)
        if account:
            facts.insert(
                0,
                f"客户：{account['name']}（{user_id}），账户状态：{account['status_label']}，余额：¥{account['balance']:.2f}，会员：{account['membership_tier']}（{account['auto_renew_label']}）",
            )
        clean_facts = [mask_sensitive_text(f) for f in facts]
        clean_pending = [mask_sensitive_text(p) for p in pending_items]
        res = self.db.execute_handoff(
            user_id=user_id,
            reason=mask_sensitive_text(reason),
            urgency=urgency,
            summary=mask_sensitive_text(summary),
            known_facts=clean_facts,
            pending_items=clean_pending,
            assigned_queue=assigned_queue,
        )
        return {"ok": True, "tool": "handoff_to_human", "data": res}
