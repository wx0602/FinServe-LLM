"""FastAPI web server for the FinServe AI Customer Service Platform.

Run with:
    python web_app.py
Then open:
    http://localhost:8501
"""

from __future__ import annotations

import os
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from service_app.agent import CustomerServiceAgent, DialogState, TurnResult
from service_app.config import AppConfig, load_app_config
from service_app.database import MockFinanceDB
from service_app.knowledge_base import KnowledgeBase
from service_app.llm_backend import UnifiedLLMBackend


STATIC_DIR = Path(__file__).resolve().parent / "service_app" / "static"
INDEX_HTML = STATIC_DIR / "index.html"

app = FastAPI(title="FinServe AI 智能客服平台", version="3.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


INTENT_CN_MAP = {
    "query_account": "账户与会员查询",
    "query_transactions": "交易与扣费查询",
    "query_tickets": "工单进度查询",
    "business_consult": "金融规则咨询",
    "apply_refund": "退款申请办理",
    "cancel_auto_renew": "取消自动续费",
    "create_ticket": "创建客服工单",
    "cancel_ticket": "撤销客服工单",
    "unfreeze_account": "账户解冻核验",
    "handoff_to_human": "人工专员交接",
    "open_chat": "智能客服问答",
    "confirm_apply_refund": "确认执行退款",
    "confirm_cancel_auto_renew": "确认关闭续费",
    "confirm_create_ticket": "确认创建工单",
    "confirm_cancel_ticket": "确认撤销工单",
    "cancel_apply_refund": "取消退款申请",
    "cancel_cancel_auto_renew": "取消关闭续费",
    "cancel_create_ticket": "取消创建工单",
    "cancel_cancel_ticket": "取消撤销工单",
}

NEXT_STEP_MAP = {
    "query_account": "核查账户状态与余额",
    "query_transactions": "核对交易与扣费记录",
    "query_tickets": "匹配当前账户工单",
    "business_consult": "检索金融业务知识库",
    "apply_refund": "校验退款规则并待确认",
    "cancel_auto_renew": "核验续费状态并待确认",
    "create_ticket": "整理工单要素并待确认",
    "cancel_ticket": "校验工单状态并待确认",
    "unfreeze_account": "风控边界拦截与转人工",
    "handoff_to_human": "生成结构化人工交接单",
    "confirm_apply_refund": "执行退款并更新 SQLite",
    "confirm_cancel_auto_renew": "更新账户续费状态",
    "confirm_create_ticket": "写入新工单并分派专班",
    "confirm_cancel_ticket": "更新工单状态为已撤销",
}


class RuntimeSession:
    """In-memory session holder with live right-panel service tracking."""

    def __init__(self) -> None:
        self.cfg: AppConfig = load_app_config()
        self.db: MockFinanceDB = MockFinanceDB(self.cfg.db_path, reference_date=self.cfg.reference_date)
        self.kb: KnowledgeBase = KnowledgeBase()
        self.provider_key: str = self.cfg.default_provider
        self.enable_reflection: bool = self.cfg.default_enable_reflection
        self.api_key_override: str = ""
        self.base_url_override: str = ""
        self.model_override: str = ""
        self.reset_conversation(self.cfg.default_user_id)

    def reset_conversation(self, user_id: str) -> None:
        self.state: DialogState = DialogState(user_id=user_id)
        self.display_messages: List[Dict[str, Any]] = []
        now = datetime.now()
        self.session_id: str = f"CS-{now.strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        self.started_at: str = now.strftime("%H:%M")
        self.last_intent_cn: str = "等待客户提问"
        self.last_user_summary: str = ""
        self.last_turn_time: str = self.started_at
        self.last_tools: List[str] = []
        self.last_executed: Optional[str] = None
        self.last_blocked_code: Optional[str] = None

    def agent(self) -> CustomerServiceAgent:
        spec = self.cfg.providers.get(self.provider_key) or next(iter(self.cfg.providers.values()))
        backend = UnifiedLLMBackend(
            spec=spec,
            api_key_override=self.api_key_override,
            base_url_override=self.base_url_override,
            model_override=self.model_override,
            enable_reflection=self.enable_reflection,
        )
        return CustomerServiceAgent(self.cfg, self.db, self.kb, backend)

    def serialize_pending(self) -> Optional[Dict[str, Any]]:
        pa = self.state.pending_action
        return asdict(pa) if pa is not None else None

    def build_service_tracker(self) -> Dict[str, Any]:
        acc = self.db.get_account(self.state.user_id)
        turn_count = len(self.state.turn_logs)
        pa = self.state.pending_action
        handoffs = self.db.list_handoffs(self.state.user_id)

        # Service status badge
        if handoffs and self.last_executed == "handoff_to_human":
            status_label, status_tone = "已转人工", "purple"
        elif pa is not None:
            status_label, status_tone = "待确认", "amber"
        elif self.last_executed:
            status_label, status_tone = "已办结", "green"
        elif turn_count > 0:
            status_label, status_tone = "处理中", "blue"
        else:
            status_label, status_tone = "就绪", "blue"

        # Collected info tags (privacy-safe — NEVER expose raw balance!)
        tags: List[Dict[str, str]] = []
        if acc:
            tags.append({"label": f"客户 {acc['name']}", "kind": "ok"})
            tags.append({"label": acc["membership_tier"], "kind": "ok"})
        all_user_text = " ".join(m["content"] for m in self.display_messages if m["role"] == "user")
        if any(k in all_user_text for k in ("会员费", "会员", "续费")):
            tags.append({"label": "会员服务", "kind": "ok"})
        if any(k in all_user_text for k in ("重复", "两次", "扣款", "扣费")):
            tags.append({"label": "近期扣款", "kind": "ok"})
        if self.state.active_tx_id:
            tags.append({"label": self.state.active_tx_id, "kind": "ok"})
        if self.state.active_ticket_id:
            tags.append({"label": self.state.active_ticket_id, "kind": "ok"})
        if any(k in all_user_text for k in ("找不到", "没有编号", "忘了编号")):
            tags.append({"label": "无申请编号", "kind": "info"})
        if self.last_blocked_code:
            tags.append({"label": "触发安全校验", "kind": "warn"})
        # Deduplicate while keeping order
        seen = set()
        uniq_tags = []
        for t in tags:
            if t["label"] not in seen:
                seen.add(t["label"])
                uniq_tags.append(t)

        # 4-step vertical timeline
        if turn_count == 0:
            steps = [
                {"title": "接收用户诉求", "desc": "等待客户输入金融咨询或业务请求", "state": "active", "time": self.started_at},
                {"title": "识别业务意图", "desc": "区分规则咨询与实际业务办理", "state": "todo", "time": ""},
                {"title": "查询与安全校验", "desc": "联动模拟环境核查账单/工单与权限边界", "state": "todo", "time": ""},
                {"title": "确认与业务处理", "desc": "涉及变更操作须经本人确认后落库", "state": "todo", "time": ""},
            ]
        else:
            s4_state = "done" if (self.last_executed or (handoffs and self.last_executed == "handoff_to_human")) else ("active" if pa is not None else "todo")
            s3_state = "done" if (pa is not None or self.last_executed) else "active"
            s4_desc = (
                f"已完成执行：{INTENT_CN_MAP.get(self.last_executed, self.last_executed)}"
                if self.last_executed
                else (f"待用户确认：{pa.title}" if pa is not None else "待核对查询结果并确认后续方案")
            )
            steps = [
                {"title": "接收用户诉求", "desc": f"已获取问题：{self.last_user_summary[:26]}", "state": "done", "time": self.started_at},
                {"title": "识别业务意图", "desc": f"判定为：{self.last_intent_cn}", "state": "done", "time": self.last_turn_time},
                {"title": "查询与安全校验", "desc": f"已调用模拟库工具：{', '.join(self.last_tools[:2]) or '知识库与规则检索'}", "state": s3_state, "time": self.last_turn_time},
                {"title": "等待用户确认" if pa else "处理与结果同步", "desc": s4_desc, "state": s4_state, "time": self.last_turn_time if s4_state == "done" else ""},
            ]

        # Live handoff summary
        if handoffs:
            h0 = handoffs[0]
            handoff_summary = f"已生成人工交接单 {h0['handoff_id']}（{h0['assigned_queue']}）。原因：{h0['reason']}。"
        elif turn_count > 0:
            facts = "；".join(self.state.known_facts[-3:]) if self.state.known_facts else "正在结合账户信息持续核查"
            next_hint = f"当前待用户确认「{pa.title}」" if pa else ("已执行并更新模拟业务状态" if self.last_executed else "可随时一键转人工无缝交接")
            handoff_summary = (
                f"客户{acc['name'] if acc else ''}反馈「{self.last_user_summary[:28]}」，当前识别为{self.last_intent_cn}。"
                f"已核查：{facts}。{next_hint}。"
            )
        else:
            handoff_summary = (
                f"当前服务客户：{acc['name'] if acc else ''}（{acc['status_label'].split('（')[0] if acc else ''}）。"
                "对话开始后，系统将自动汇总已查明事实与待办事项，确保转人工时无需重复说明。"
            )

        return {
            "session_id": self.session_id,
            "started_at": self.started_at,
            "status_label": status_label,
            "status_tone": status_tone,
            "current_intent": self.last_intent_cn,
            "collected_tags": uniq_tags[:6],
            "progress_steps": steps,
            "handoff_summary": handoff_summary,
        }

    def bootstrap_payload(self) -> Dict[str, Any]:
        ag = self.agent()
        status = ag.backend.status_summary()
        spec = self.cfg.providers[self.provider_key]
        return {
            "app_name": self.cfg.app_name,
            "active_user_id": self.state.user_id,
            "provider_key": self.provider_key,
            "enable_reflection": self.enable_reflection,
            "has_api_key_override": bool(self.api_key_override),
            "resolved_base_url": spec.resolve_base_url(self.base_url_override),
            "resolved_model": spec.resolve_model(self.model_override),
            "provider_mode": spec.mode,
            "api_key_env": spec.api_key_env,
            "backend_status": status,
            "providers": [
                {
                    "key": k,
                    "label": p.label,
                    "short_label": p.label.split("（")[0].replace(" · 推荐默认", ""),
                    "mode": p.mode,
                    "model": p.resolve_model(),
                }
                for k, p in self.cfg.providers.items()
            ],
            "users": self.db.list_users(),
            "snapshot": self.db.snapshot_user_state(self.state.user_id),
            "messages": self.display_messages,
            "pending_action": self.serialize_pending(),
            "known_facts": self.state.known_facts,
            "turn_count": len(self.state.turn_logs),
            "kb_articles": self.kb.list_all(),
            "tracker": self.build_service_tracker(),
        }

    def record_turn(self, user_text: str, res: TurnResult) -> Dict[str, Any]:
        now_hm = datetime.now().strftime("%H:%M")
        self.last_turn_time = now_hm
        self.last_user_summary = user_text
        primary_intent = res.intents[0] if res.intents else "open_chat"
        intent_labels = [INTENT_CN_MAP.get(i, i) for i in res.intents] or ["智能客服问答"]
        self.last_intent_cn = " · ".join(dict.fromkeys(intent_labels))
        self.last_tools = [str(r.get("tool") or r.get("code") or "") for r in res.tool_results if r.get("tool") or r.get("code")]
        self.last_executed = res.executed_action.get("tool") if res.executed_action else (
            "handoff_to_human" if "handoff_to_human" in res.intents else None
        )
        blocked = [r.get("code") for r in res.tool_results if not r.get("ok") and r.get("code")]
        self.last_blocked_code = blocked[0] if blocked else None

        # Build inline visual process card when tools/checks ran
        process_card = None
        if res.intents and primary_intent != "open_chat":
            next_step = NEXT_STEP_MAP.get(primary_intent, "生成依据答复")
            if self.last_blocked_code:
                next_step = f"安全校验拦截（{self.last_blocked_code}）"
            elif res.pending_action is not None:
                next_step = "等待用户确认办理"
            elif self.last_executed:
                next_step = "已同步写入模拟数据库"
            process_card = {
                "intent_label": self.last_intent_cn,
                "next_step": next_step,
                "is_blocked": bool(self.last_blocked_code),
                "is_committed": bool(self.last_executed),
            }

        user_msg = {"role": "user", "content": user_text, "time": now_hm}
        bot_msg = {
            "role": "assistant",
            "content": res.reply,
            "time": now_hm,
            "process_card": process_card,
            "meta": {
                "intents": res.intents,
                "tools": self.last_tools,
                "model": res.model_used,
                "used_offline": res.used_offline,
                "reflection_status": res.reflection_status,
                "latency_s": res.latency_s,
                "privacy_warnings": res.privacy_warnings,
                "backend_notice": res.backend_notice,
                "executed_action": self.last_executed,
            },
        }
        self.display_messages.append(user_msg)
        self.display_messages.append(bot_msg)
        return {
            "user_message": user_msg,
            "assistant_message": bot_msg,
            "executed_action": res.executed_action,
            "pending_action": self.serialize_pending(),
            "snapshot": self.db.snapshot_user_state(self.state.user_id),
            "known_facts": self.state.known_facts,
            "turn_count": len(self.state.turn_logs),
            "tracker": self.build_service_tracker(),
        }


SESSION = RuntimeSession()


class ChatRequest(BaseModel):
    message: str


class ConfirmRequest(BaseModel):
    confirmed: bool


class ConfigRequest(BaseModel):
    user_id: Optional[str] = None
    provider_key: Optional[str] = None
    enable_reflection: Optional[bool] = None
    api_key_override: Optional[str] = None
    base_url_override: Optional[str] = None
    model_override: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not INDEX_HTML.is_file():
        raise HTTPException(status_code=500, detail="Frontend index.html not found.")
    return HTMLResponse(
        content=INDEX_HTML.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/bootstrap")
def api_bootstrap() -> Dict[str, Any]:
    return SESSION.bootstrap_payload()


@app.post("/api/chat")
def api_chat(req: ChatRequest) -> Dict[str, Any]:
    text = (req.message or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="消息内容不能为空")
    ag = SESSION.agent()
    res = ag.handle_message(SESSION.state, text)
    return SESSION.record_turn(text, res)


@app.post("/api/confirm")
def api_confirm(req: ConfirmRequest) -> Dict[str, Any]:
    if SESSION.state.pending_action is None:
        raise HTTPException(status_code=400, detail="当前没有待确认的操作")
    ag = SESSION.agent()
    label = "确认办理" if req.confirmed else "暂不办理"
    res = ag.confirm_pending_action(SESSION.state, req.confirmed)
    return SESSION.record_turn(label, res)


@app.post("/api/config")
def api_config(req: ConfigRequest) -> Dict[str, Any]:
    if req.user_id and req.user_id != SESSION.state.user_id:
        if not SESSION.db.get_account(req.user_id):
            raise HTTPException(status_code=404, detail="客户不存在")
        SESSION.reset_conversation(req.user_id)

    if req.provider_key and req.provider_key in SESSION.cfg.providers:
        if req.provider_key != SESSION.provider_key:
            SESSION.provider_key = req.provider_key
            SESSION.base_url_override = ""
            SESSION.model_override = ""

    if req.enable_reflection is not None:
        SESSION.enable_reflection = bool(req.enable_reflection)
    if req.api_key_override is not None:
        SESSION.api_key_override = req.api_key_override.strip()
    if req.base_url_override is not None:
        SESSION.base_url_override = req.base_url_override.strip()
    if req.model_override is not None:
        SESSION.model_override = req.model_override.strip()

    return SESSION.bootstrap_payload()


@app.post("/api/reset-chat")
def api_reset_chat() -> Dict[str, Any]:
    SESSION.reset_conversation(SESSION.state.user_id)
    return SESSION.bootstrap_payload()


@app.post("/api/reset-db")
def api_reset_db() -> Dict[str, Any]:
    SESSION.db.reset_database()
    SESSION.reset_conversation(SESSION.state.user_id)
    return SESSION.bootstrap_payload()


@app.get("/api/kb")
def api_kb(q: str = "") -> Dict[str, Any]:
    q = (q or "").strip()
    items = SESSION.kb.search(q, top_k=6) if q else SESSION.kb.list_all()
    return {"items": items}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("FINSERVE_PORT", "8501"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
