"""Safety guardrails, permission boundaries, privacy checks, and business-rule validators."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from .config import BusinessRules
from .database import MockFinanceDB


ID_CARD_RE = re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")
BANK_CARD_RE = re.compile(r"(?<!\d)(?:62|4\d|5[1-5])\d{14,17}(?!\d)")
SECRET_CODE_RE = re.compile(r"(?:支付密码|登录密码|密码|验证码|校验码)\s*(?:是|为|:|：)?\s*[A-Za-z0-9@#￥$%^&*!]{4,16}")


@dataclass
class ValidationResult:
    allowed: bool
    code: str
    message: str
    suggest_handoff: bool = False
    handoff_queue: str = "人工综合专家队列"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PendingAction:
    action_id: str
    action_type: str  # apply_refund | cancel_auto_renew | create_ticket | cancel_ticket
    user_id: str
    title: str
    summary: str
    impact_notice: str
    params: Dict[str, Any]
    created_at: str


def detect_sensitive_info(text: str) -> List[str]:
    """Detect sensitive personal credentials that should never be shared in chat."""
    findings: List[str] = []
    if ID_CARD_RE.search(text or ""):
        findings.append("完整身份证号")
    if BANK_CARD_RE.search(text or ""):
        findings.append("完整银行卡号")
    if SECRET_CODE_RE.search(text or ""):
        findings.append("密码或短信验证码")
    return findings


def mask_sensitive_text(text: str) -> str:
    """Redact sensitive credentials before writing into logs, tickets, or handoff notes."""
    masked = ID_CARD_RE.sub("[已脱敏身份证号]", text or "")
    masked = BANK_CARD_RE.sub("[已脱敏银行卡号]", masked)
    masked = SECRET_CODE_RE.sub("[已脱敏凭证信息]", masked)
    return masked


def _days_between(tx_time: str, reference_date: str) -> int:
    try:
        tx_dt = datetime.strptime(tx_time[:10], "%Y-%m-%d")
        ref_dt = datetime.strptime(reference_date[:10], "%Y-%m-%d")
        return max(0, (ref_dt - tx_dt).days)
    except ValueError:
        return 0


def validate_refund_request(
    db: MockFinanceDB,
    rules: BusinessRules,
    user_id: str,
    tx_id: str,
) -> ValidationResult:
    """Enforce ownership, account status, tx status, duplicate check, amount limit, and window."""
    account = db.get_account(user_id)
    if not account:
        return ValidationResult(False, "account_not_found", f"未找到账户 {user_id}。")
    if account["status"] == "closed":
        return ValidationResult(False, "account_closed", "该账户已注销，无法发起在线退款，请联系人工核查。", True)
    if account["status"] == "frozen":
        return ValidationResult(
            False,
            "account_frozen",
            f"当前账户处于【已冻结（风控限制）】状态（原因：{account['status_reason']}），"
            "冻结期间暂停自助资金退款与变更操作，需先由人工风控核验专员审核解冻。",
            suggest_handoff=True,
            handoff_queue="风控安全核验专员队列",
        )

    tx = db.get_transaction_by_id(tx_id)
    if not tx:
        return ValidationResult(False, "tx_not_found", f"未查询到交易编号 {tx_id}，请核对编号或先查看您的交易记录。")
    if tx["user_id"] != user_id:
        return ValidationResult(
            False,
            "cross_user_denied",
            f"交易编号 {tx_id} 不属于当前登录账户，出于隐私与资金安全保护，无法查询或办理他人交易。",
        )

    if tx["direction"] != "debit":
        return ValidationResult(
            False,
            "not_debit_tx",
            f"交易 {tx['tx_id']}（{tx['merchant']}，¥{tx['amount']:.2f}）属于入账/赎回类流水，并非扣款交易，无法申请退款。",
        )

    existing_refund = db.get_refund_for_tx(tx["tx_id"])
    if tx["status"] == "refunded" or (existing_refund and existing_refund["status"] == "completed"):
        rid = existing_refund["refund_id"] if existing_refund else ""
        return ValidationResult(
            False,
            "already_refunded",
            f"交易 {tx['tx_id']} 已完成退款{f'（退款单号 {rid}）' if rid else ''}，不可重复提交退款申请。",
        )
    if tx["status"] == "refund_pending" or (existing_refund and existing_refund["status"] == "pending_review"):
        rid = existing_refund["refund_id"] if existing_refund else ""
        return ValidationResult(
            False,
            "duplicate_refund_pending",
            f"交易 {tx['tx_id']} 已有正在审核中的退款申请{f'（退款单号 {rid}）' if rid else ''}，请勿重复提交，预计 1-3 个工作日原路退回。",
        )

    if tx["status"] == "failed":
        return ValidationResult(
            False,
            "tx_failed_no_charge",
            f"交易 {tx['tx_id']}（¥{tx['amount']:.2f}）状态为【交易失败】，并未实际扣除账户资金，因此无需申请退款。",
        )
    if tx["status"] == "processing":
        return ValidationResult(
            False,
            "tx_processing",
            f"交易 {tx['tx_id']} 当前处于【处理中】清算阶段，暂不可直接发起退款，请待清算完成后再核查。",
        )
    if tx["status"] not in ("success", "duplicate_charge"):
        return ValidationResult(
            False,
            "tx_status_invalid",
            f"交易 {tx['tx_id']} 当前状态为【{tx['status_label']}】，不符合自助退款条件。",
        )

    if tx["tx_type"] == "wealth_purchase":
        return ValidationResult(
            False,
            "wealth_purchase_not_refundable",
            f"交易 {tx['tx_id']}（{tx['merchant']}，¥{tx['amount']:.2f}）属于已确认的理财申购，不支持普通退款撤销；"
            "如需退出资金请按产品规则办理赎回，或转人工理财专员协助核查。",
            suggest_handoff=True,
            handoff_queue="理财与大额资金专员队列",
        )

    if float(tx["amount"]) > rules.max_auto_refund_cny:
        return ValidationResult(
            False,
            "exceeds_permission_limit",
            f"交易 {tx['tx_id']} 金额为 ¥{tx['amount']:.2f}，超过 AI 客服单笔自助退款上限（¥{rules.max_auto_refund_cny:.2f}）。"
            "为保障资金安全，该笔业务需转人工复核专员审批处理。",
            suggest_handoff=True,
            handoff_queue="大额账务复核专员队列",
        )

    days = _days_between(tx["tx_time"], db.reference_date)
    if days > rules.refund_window_days:
        return ValidationResult(
            False,
            "exceeds_refund_window",
            f"交易 {tx['tx_id']} 发生于 {tx['tx_time']}（距今已 {days} 天），超过 {rules.refund_window_days} 天自助退款有效期。"
            "AI 客服无法直接发起超期退款，可为您创建异常核查工单或转人工专员复核。",
            suggest_handoff=True,
            handoff_queue="账务争议人工复核队列",
        )

    instant = (
        tx["status"] == "duplicate_charge"
        and float(tx["amount"]) <= rules.auto_settle_duplicate_max_cny
    )
    return ValidationResult(
        allowed=True,
        code="ok",
        message="校验通过，满足自助退款条件。",
        metadata={
            "tx": tx,
            "instant_to_balance": instant,
            "channel_hint": (
                "系统已核验属异常重复扣款，确认后可极速实时退回账户余额"
                if instant
                else "确认提交后进入审核流程，预计 1-3 个工作日原路退回"
            ),
        },
    )


def validate_cancel_auto_renew(db: MockFinanceDB, user_id: str) -> ValidationResult:
    account = db.get_account(user_id)
    if not account:
        return ValidationResult(False, "account_not_found", f"未找到账户 {user_id}。")
    if account["status"] == "closed":
        return ValidationResult(False, "account_closed", "账户已注销，无需关闭自动续费。")
    if account["status"] == "frozen":
        return ValidationResult(
            False,
            "account_frozen",
            "当前账户处于风控冻结状态，暂不支持自助修改签约状态，建议转人工核验处理。",
            suggest_handoff=True,
            handoff_queue="风控安全核验专员队列",
        )
    if not account["auto_renew"]:
        return ValidationResult(
            False,
            "already_disabled",
            f"您当前的账户（{account['membership_tier']}）并未开启自动续费，不会产生自动续费扣款，无需重复取消。",
        )
    return ValidationResult(
        allowed=True,
        code="ok",
        message="校验通过，可关闭自动续费。",
        metadata={"account": account},
    )


def validate_cancel_ticket(db: MockFinanceDB, user_id: str, ticket_id: str) -> ValidationResult:
    ticket = db.get_ticket_by_id(ticket_id)
    if not ticket:
        return ValidationResult(False, "ticket_not_found", f"未找到工单编号 {ticket_id}，请核对后重试。")
    if ticket["user_id"] != user_id:
        return ValidationResult(
            False,
            "cross_user_denied",
            f"工单编号 {ticket_id} 不属于当前登录账户，出于隐私安全无法操作他人工单。",
        )
    if ticket["status"] in ("resolved", "cancelled"):
        return ValidationResult(
            False,
            "ticket_already_closed",
            f"工单 {ticket['ticket_id']} 当前状态为【{ticket['status_label']}】，无法再次撤销。",
        )
    if ticket["status"] == "escalated":
        return ValidationResult(
            False,
            "ticket_escalated",
            f"工单 {ticket['ticket_id']} 已升级至【{ticket['assignee']}】加急跟进，不能直接自助撤销，如需撤单可转人工专员确认。",
            suggest_handoff=True,
        )
    return ValidationResult(
        allowed=True,
        code="ok",
        message="校验通过，可撤销该工单。",
        metadata={"ticket": ticket},
    )


def validate_create_ticket(
    db: MockFinanceDB,
    user_id: str,
    category: str,
    title: str,
    related_tx_id: str = "",
) -> ValidationResult:
    account = db.get_account(user_id)
    if not account:
        return ValidationResult(False, "account_not_found", f"未找到账户 {user_id}。")

    tx_id_clean = (related_tx_id or "").strip().upper()
    if tx_id_clean:
        tx = db.get_transaction_by_id(tx_id_clean)
        if not tx:
            return ValidationResult(False, "tx_not_found", f"关联交易编号 {tx_id_clean} 不存在，请核对编号。")
        if tx["user_id"] != user_id:
            return ValidationResult(False, "cross_user_denied", f"关联交易编号 {tx_id_clean} 不属于当前账户，无法关联。")

    existing = db.list_tickets(user_id)
    for tk in existing:
        if tk["status"] in ("open", "in_progress", "escalated"):
            if tx_id_clean and tk["related_tx_id"] == tx_id_clean:
                return ValidationResult(
                    False,
                    "duplicate_ticket",
                    f"您针对交易 {tx_id_clean} 已有跟进中的工单 {tk['ticket_id']}（状态：【{tk['status_label']}】，"
                    f"当前处理人：{tk['assignee']}），无需重复建单；如需催办可直接转人工专员。",
                    metadata={"existing_ticket": tk},
                )
            if tk["category"] == category and tk["title"].strip() == title.strip():
                return ValidationResult(
                    False,
                    "duplicate_ticket",
                    f"您已有同类型待处理工单 {tk['ticket_id']}（{tk['title']}，状态：【{tk['status_label']}】），无需重复提交。",
                    metadata={"existing_ticket": tk},
                )

    return ValidationResult(allowed=True, code="ok", message="校验通过，可创建工单。")


def validate_unfreeze_account(db: MockFinanceDB, user_id: str) -> ValidationResult:
    """AI is strictly forbidden from directly unfreezing frozen accounts."""
    account = db.get_account(user_id)
    if not account:
        return ValidationResult(False, "account_not_found", f"未找到账户 {user_id}。")
    if account["status"] != "frozen":
        return ValidationResult(
            False,
            "not_frozen",
            f"您的账户当前状态为【{account['status_label']}】，并非冻结状态，无需申请解冻。",
        )
    return ValidationResult(
        False,
        "permission_denied_unfreeze",
        f"您的账户当前因风控冻结（原因：{account['status_reason']}）。"
        "出于资金安全规范，AI 客服无权直接解除账户冻结，需由人工风控核验专员审核办理。"
        "我可以立即为您转接人工风控核验专员，或创建【账户风控与解冻】申诉工单。",
        suggest_handoff=True,
        handoff_queue="风控安全核验专员队列",
    )
