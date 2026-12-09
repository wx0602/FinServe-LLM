"""SQLite simulated financial business database for FinServe-LLM."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


ACCOUNT_STATUS_LABELS = {
    "active": "正常",
    "frozen": "已冻结（风控限制）",
    "restricted": "部分受限（仅支持查询与提现）",
    "closed": "已注销",
}

TX_STATUS_LABELS = {
    "success": "交易成功",
    "duplicate_charge": "疑似重复扣款",
    "processing": "处理中",
    "failed": "交易失败",
    "refund_pending": "退款审核中",
    "refunded": "已退款",
}

TX_TYPE_LABELS = {
    "membership_fee": "会员服务费",
    "consumption": "线上消费",
    "wealth_purchase": "理财申购",
    "wealth_redeem": "理财赎回",
    "transfer": "转账汇款",
    "service_fee": "平台手续费",
    "credit_report": "信用报告查询费",
    "refund_credit": "退款入账",
}

TICKET_STATUS_LABELS = {
    "open": "待受理",
    "in_progress": "处理中",
    "escalated": "已升级人工专员",
    "resolved": "已办结",
    "cancelled": "已撤销",
}

REFUND_STATUS_LABELS = {
    "pending_review": "待审核（1-3个工作日原路退回）",
    "completed": "已退回余额",
    "rejected": "已驳回",
    "cancelled": "已撤销",
}


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS accounts (
    user_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    phone_masked TEXT NOT NULL,
    card_tail TEXT NOT NULL,
    status TEXT NOT NULL,
    status_reason TEXT NOT NULL DEFAULT '',
    balance REAL NOT NULL,
    credit_limit REAL NOT NULL,
    membership_tier TEXT NOT NULL,
    auto_renew INTEGER NOT NULL DEFAULT 0,
    risk_level TEXT NOT NULL DEFAULT 'low',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    tx_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    tx_time TEXT NOT NULL,
    tx_type TEXT NOT NULL,
    merchant TEXT NOT NULL,
    amount REAL NOT NULL,
    direction TEXT NOT NULL,
    status TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (user_id) REFERENCES accounts(user_id)
);

CREATE TABLE IF NOT EXISTS refunds (
    refund_id TEXT PRIMARY KEY,
    tx_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL,
    channel TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (tx_id) REFERENCES transactions(tx_id),
    FOREIGN KEY (user_id) REFERENCES accounts(user_id)
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    priority TEXT NOT NULL,
    assignee TEXT NOT NULL,
    related_tx_id TEXT NOT NULL DEFAULT '',
    latest_update TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES accounts(user_id)
);

CREATE TABLE IF NOT EXISTS handoffs (
    handoff_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    urgency TEXT NOT NULL,
    summary TEXT NOT NULL,
    known_facts TEXT NOT NULL,
    pending_items TEXT NOT NULL,
    status TEXT NOT NULL,
    assigned_queue TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES accounts(user_id)
);

CREATE TABLE IF NOT EXISTS audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL,
    user_id TEXT NOT NULL,
    action TEXT NOT NULL,
    outcome TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""


SEED_ACCOUNTS = [
    (
        "U1001", "张明", "138****4521", "6217****8821", "active", "",
        1280.50, 20000.00, "黑金月卡会员", 1, "low", "2024-03-15 10:20:00",
    ),
    (
        "U1002", "李雪", "139****7710", "6228****3014", "frozen",
        "2026-12-07 检测到异地高频登录与异常大额转账尝试，系统已临时风控冻结，需人工身份核验后解冻",
        8520.00, 30000.00, "白银会员", 1, "high", "2023-08-09 14:10:00",
    ),
    (
        "U1003", "王涛", "136****9083", "6214****5590", "active", "",
        420.00, 10000.00, "普通用户", 0, "low", "2025-01-22 09:05:00",
    ),
    (
        "U1004", "陈静", "135****2368", "6222****1947", "active", "",
        350.00, 8000.00, "普通用户", 0, "low", "2026-09-01 16:40:00",
    ),
    (
        "U1005", "赵磊", "137****6194", "6225****7702", "restricted",
        "风险测评已过期，当前仅支持账户查询、赎回与提现，暂不支持新购理财与提额",
        15600.00, 50000.00, "黑金年卡会员", 1, "medium", "2022-11-18 11:30:00",
    ),
]

SEED_TRANSACTIONS = [
    # U1001 张明：包含重复扣款会员费、正常消费、超500元大额申购、超30天历史交易
    ("TX20261207001", "U1001", "2026-12-07 09:00:12", "membership_fee", "FinServe 黑金月卡自动续费", 39.00, "debit", "success", "12月正常周期续费"),
    ("TX20261207002", "U1001", "2026-12-07 09:00:45", "membership_fee", "FinServe 黑金月卡自动续费", 39.00, "debit", "duplicate_charge", "系统检测到33秒内同周期重复扣款"),
    ("TX20261206003", "U1001", "2026-12-06 18:22:10", "consumption", "平台商城-生活缴费", 168.00, "debit", "success", "水电燃气代扣"),
    ("TX20261205004", "U1001", "2026-12-05 14:15:30", "wealth_purchase", "平台稳健季季盈理财", 1200.00, "debit", "success", "大额理财申购（超过500元自助退款上限）"),
    ("TX20261020005", "U1001", "2026-10-20 11:08:00", "consumption", "合作商户-数码配件", 88.00, "debit", "success", "已超过30天自助退款窗口"),
    # U1002 李雪：冻结账户
    ("TX20261207010", "U1002", "2026-12-07 21:14:05", "transfer", "跨行转账-收款人尾号9931", 2000.00, "debit", "failed", "触发异地登录风控规则已拦截，未扣款"),
    ("TX20261206011", "U1002", "2026-12-06 10:30:00", "membership_fee", "FinServe 白银季卡续费", 99.00, "debit", "success", "冻结前正常扣款"),
    # U1003 王涛：含已退款、退款审核中、可退交易
    ("TX20261201020", "U1003", "2026-12-01 15:10:00", "service_fee", "平台加急提现手续费", 59.00, "debit", "refunded", "已完成退款并退回原支付方式"),
    ("TX20261206021", "U1003", "2026-12-06 12:45:00", "consumption", "合作商户-线上课程", 120.00, "debit", "refund_pending", "已提交退款申请 RF20261206001，审核中"),
    ("TX20261207022", "U1003", "2026-12-07 19:05:22", "service_fee", "账单分期服务费", 45.00, "debit", "success", "正常扣款"),
    # U1004 陈静：新用户单笔交易
    ("TX20261208030", "U1004", "2026-12-08 08:30:10", "credit_report", "平台个人信用评估报告", 19.90, "debit", "success", "电子报告已生成"),
    # U1005 赵磊：受限账户 + 处理中赎回 + 争议手续费
    ("TX20261206040", "U1005", "2026-12-06 15:20:00", "wealth_redeem", "平台月月鑫理财赎回", 5000.00, "credit", "processing", "T+1清算处理中，预计2026-12-08 18:00前到账"),
    ("TX20261207041", "U1005", "2026-12-07 09:40:00", "service_fee", "跨行大额转账手续费", 25.00, "debit", "success", "手续费扣款"),
]

SEED_REFUNDS = [
    ("RF20261202001", "TX20261201020", "U1003", 59.00, "手续费减免政策退费", "completed", "原路退回至尾号5590银行卡", "2026-12-01 16:00:00", "2026-12-02 10:15:00"),
    ("RF20261206001", "TX20261206021", "U1003", 120.00, "误购线上课程申请退款", "pending_review", "原路退回（待商户核验）", "2026-12-06 13:10:00", "2026-12-07 09:30:00"),
]

SEED_TICKETS = [
    (
        "TK20261205001", "U1001", "费用争议", "会员扣费核查与账单异议",
        "用户反馈此前已咨询过会员费用问题，申请复核账单扣费明细及处理进度。",
        "in_progress", "high", "账务复核二组-陈工", "TX20261207002",
        "2026-12-07 17:30 已完成支付通道对账，确认存在异常重复扣款记录 TX20261207002，等待用户确认退回余额。",
        "2026-12-05 10:15:00", "2026-12-07 17:30:00",
    ),
    (
        "TK20261201002", "U1003", "费用争议", "加急提现手续费减免申诉",
        "用户申请减免加急提现手续费59元。",
        "resolved", "normal", "账务复核一组-林工", "TX20261201020",
        "2026-12-02 10:15 已审核通过并完成退款 RF20261202001。",
        "2026-12-01 15:40:00", "2026-12-02 10:15:00",
    ),
    (
        "TK20261206003", "U1005", "理财与赎回", "理财赎回到账进度催办",
        "用户催促 5000 元理财赎回尽快到账，并咨询账户受限解除方式。",
        "escalated", "urgent", "VIP风控与理财专员-周主管", "TX20261206040",
        "2026-12-07 19:00 已加急提交清算复核，预计 2026-12-08 18:00 前到账，专员将电话回访。",
        "2026-12-06 16:05:00", "2026-12-07 19:00:00",
    ),
]


class MockFinanceDB:
    """Thread-safe SQLite wrapper for the simulated financial customer service backend."""

    def __init__(self, db_path: Path | str, reference_date: str = "2026-12-08"):
        self.db_path = Path(db_path)
        self.reference_date = reference_date
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ensure_initialized()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def now_str(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def ensure_initialized(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            count = conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
            if count == 0:
                self._seed(conn)

    def reset_database(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                PRAGMA foreign_keys = OFF;
                DELETE FROM audit_logs;
                DELETE FROM handoffs;
                DELETE FROM tickets;
                DELETE FROM refunds;
                DELETE FROM transactions;
                DELETE FROM accounts;
                DELETE FROM sqlite_sequence WHERE name='audit_logs';
                PRAGMA foreign_keys = ON;
                """
            )
            self._seed(conn)

    def _seed(self, conn: sqlite3.Connection) -> None:
        conn.executemany(
            """
            INSERT INTO accounts (
                user_id, name, phone_masked, card_tail, status, status_reason,
                balance, credit_limit, membership_tier, auto_renew, risk_level, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_ACCOUNTS,
        )
        conn.executemany(
            """
            INSERT INTO transactions (
                tx_id, user_id, tx_time, tx_type, merchant, amount, direction, status, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_TRANSACTIONS,
        )
        conn.executemany(
            """
            INSERT INTO refunds (
                refund_id, tx_id, user_id, amount, reason, status, channel, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_REFUNDS,
        )
        conn.executemany(
            """
            INSERT INTO tickets (
                ticket_id, user_id, category, title, description, status, priority,
                assignee, related_tx_id, latest_update, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_TICKETS,
        )
        conn.execute(
            """
            INSERT INTO audit_logs (event_time, user_id, action, outcome, detail)
            VALUES (?, 'SYSTEM', 'init_seed', 'ok', '初始化模拟金融业务数据库（5位用户、13笔交易、2条退款、3条工单）')
            """,
            (self.now_str(),),
        )

    # ---------- Read helpers ----------

    def list_users(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM accounts ORDER BY user_id ASC").fetchall()
            return [self._enrich_account(dict(r)) for r in rows]

    def get_account(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM accounts WHERE user_id = ?", (user_id,)).fetchone()
            return self._enrich_account(dict(row)) if row else None

    def get_transaction_by_id(self, tx_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM transactions WHERE tx_id = ?", (tx_id.upper(),)).fetchone()
            return self._enrich_tx(dict(row)) if row else None

    def list_transactions(
        self,
        user_id: str,
        status: Optional[str] = None,
        tx_type: Optional[str] = None,
        keyword: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM transactions WHERE user_id = ?"
        params: List[Any] = [user_id]
        if status:
            sql += " AND status = ?"
            params.append(status)
        if tx_type:
            sql += " AND tx_type = ?"
            params.append(tx_type)
        if keyword:
            sql += " AND (merchant LIKE ? OR note LIKE ? OR tx_id LIKE ?)"
            pat = f"%{keyword}%"
            params.extend([pat, pat, pat])
        sql += " ORDER BY tx_time DESC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._enrich_tx(dict(r)) for r in rows]

    def get_refund_for_tx(self, tx_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM refunds
                WHERE tx_id = ? AND status IN ('pending_review', 'completed')
                ORDER BY created_at DESC LIMIT 1
                """,
                (tx_id.upper(),),
            ).fetchone()
            return self._enrich_refund(dict(row)) if row else None

    def list_refunds(self, user_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM refunds WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
            return [self._enrich_refund(dict(r)) for r in rows]

    def get_ticket_by_id(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id.upper(),)).fetchone()
            return self._enrich_ticket(dict(row)) if row else None

    def list_tickets(self, user_id: str, status: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM tickets WHERE user_id = ?"
        params: List[Any] = [user_id]
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY updated_at DESC"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._enrich_ticket(dict(r)) for r in rows]

    def list_handoffs(self, user_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM handoffs WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_audit_logs(self, user_id: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if user_id:
                rows = conn.execute(
                    "SELECT * FROM audit_logs WHERE user_id = ? ORDER BY log_id DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_logs ORDER BY log_id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def snapshot_user_state(self, user_id: str) -> Dict[str, Any]:
        """Return a complete, verifiable snapshot of a user's database state."""
        return {
            "account": self.get_account(user_id),
            "transactions": self.list_transactions(user_id, limit=50),
            "refunds": self.list_refunds(user_id),
            "tickets": self.list_tickets(user_id),
            "handoffs": self.list_handoffs(user_id),
            "audit_logs": self.list_audit_logs(user_id, limit=20),
        }

    # ---------- Write helpers (called only after safety/rule checks pass) ----------

    def _next_id(self, conn: sqlite3.Connection, table: str, id_col: str, prefix: str) -> str:
        date_part = self.reference_date.replace("-", "")
        like_pat = f"{prefix}{date_part}%"
        row = conn.execute(
            f"SELECT {id_col} FROM {table} WHERE {id_col} LIKE ? ORDER BY {id_col} DESC LIMIT 1",
            (like_pat,),
        ).fetchone()
        if row:
            seq = int(row[0][-3:]) + 1
        else:
            seq = 1
        return f"{prefix}{date_part}{seq:03d}"

    def record_audit(self, user_id: str, action: str, outcome: str, detail: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO audit_logs (event_time, user_id, action, outcome, detail) VALUES (?, ?, ?, ?, ?)",
                (self.now_str(), user_id, action, outcome, detail),
            )

    def execute_refund(
        self,
        user_id: str,
        tx_id: str,
        amount: float,
        reason: str,
        instant_to_balance: bool,
    ) -> Dict[str, Any]:
        now = self.now_str()
        with self.connect() as conn:
            refund_id = self._next_id(conn, "refunds", "refund_id", "RF")
            if instant_to_balance:
                refund_status = "completed"
                tx_new_status = "refunded"
                channel = "极速原路退回至账户余额"
                conn.execute(
                    "UPDATE accounts SET balance = ROUND(balance + ?, 2) WHERE user_id = ?",
                    (amount, user_id),
                )
                credit_tx_id = self._next_id(conn, "transactions", "tx_id", "TX")
                conn.execute(
                    """
                    INSERT INTO transactions (
                        tx_id, user_id, tx_time, tx_type, merchant, amount, direction, status, note
                    ) VALUES (?, ?, ?, 'refund_credit', ?, ?, 'credit', 'success', ?)
                    """,
                    (
                        credit_tx_id,
                        user_id,
                        f"{self.reference_date} {datetime.now().strftime('%H:%M:%S')}",
                        f"退款入账（原交易 {tx_id}）",
                        amount,
                        f"退款单号 {refund_id} 已极速退回账户余额",
                    ),
                )
            else:
                refund_status = "pending_review"
                tx_new_status = "refund_pending"
                channel = "原支付渠道（1-3个工作日到账）"
                credit_tx_id = ""

            conn.execute(
                """
                INSERT INTO refunds (
                    refund_id, tx_id, user_id, amount, reason, status, channel, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (refund_id, tx_id, user_id, amount, reason, refund_status, channel, now, now),
            )
            conn.execute(
                "UPDATE transactions SET status = ?, note = note || ? WHERE tx_id = ?",
                (tx_new_status, f" | 已关联退款单 {refund_id}", tx_id),
            )
            # If an open/in_progress ticket was tracking this tx, sync its latest note
            if instant_to_balance:
                conn.execute(
                    """
                    UPDATE tickets
                    SET status = 'resolved',
                        latest_update = ?,
                        updated_at = ?
                    WHERE user_id = ? AND related_tx_id = ? AND status IN ('open', 'in_progress')
                    """,
                    (f"{now} 退款单 {refund_id}（¥{amount:.2f}）已确认并极速退回余额，工单自动办结。", now, user_id, tx_id),
                )
            conn.execute(
                "INSERT INTO audit_logs (event_time, user_id, action, outcome, detail) VALUES (?, ?, 'apply_refund', 'executed', ?)",
                (now, user_id, f"refund_id={refund_id}, tx_id={tx_id}, amount={amount:.2f}, status={refund_status}"),
            )
            new_balance = conn.execute("SELECT balance FROM accounts WHERE user_id = ?", (user_id,)).fetchone()[0]
        return {
            "refund_id": refund_id,
            "tx_id": tx_id,
            "amount": amount,
            "status": refund_status,
            "status_label": REFUND_STATUS_LABELS.get(refund_status, refund_status),
            "channel": channel,
            "credit_tx_id": credit_tx_id,
            "new_balance": round(float(new_balance), 2),
            "created_at": now,
        }

    def execute_create_ticket(
        self,
        user_id: str,
        category: str,
        title: str,
        description: str,
        priority: str = "normal",
        related_tx_id: str = "",
    ) -> Dict[str, Any]:
        now = self.now_str()
        assignee_map = {
            "费用争议": "账务复核组",
            "账户风控与解冻": "风控安全核验组",
            "理财与赎回": "理财清算专员组",
            "投诉与升级": "高级客诉处理专班",
            "技术故障": "线上技术支持组",
        }
        assignee = assignee_map.get(category, "综合客服工单组")
        with self.connect() as conn:
            ticket_id = self._next_id(conn, "tickets", "ticket_id", "TK")
            latest_update = f"{now} 工单已创建并分派至【{assignee}】，预计 24 小时内反馈进展。"
            conn.execute(
                """
                INSERT INTO tickets (
                    ticket_id, user_id, category, title, description, status, priority,
                    assignee, related_tx_id, latest_update, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id, user_id, category, title, description,
                    priority, assignee, related_tx_id, latest_update, now, now,
                ),
            )
            conn.execute(
                "INSERT INTO audit_logs (event_time, user_id, action, outcome, detail) VALUES (?, ?, 'create_ticket', 'executed', ?)",
                (now, user_id, f"ticket_id={ticket_id}, category={category}, priority={priority}"),
            )
        return self.get_ticket_by_id(ticket_id) or {"ticket_id": ticket_id}

    def execute_cancel_auto_renew(self, user_id: str) -> Dict[str, Any]:
        now = self.now_str()
        with self.connect() as conn:
            conn.execute("UPDATE accounts SET auto_renew = 0 WHERE user_id = ?", (user_id,))
            conn.execute(
                "INSERT INTO audit_logs (event_time, user_id, action, outcome, detail) VALUES (?, ?, 'cancel_auto_renew', 'executed', ?)",
                (now, user_id, "已关闭会员自动续费，当前周期权益继续有效至周期结束"),
            )
        return self.get_account(user_id) or {}

    def execute_cancel_ticket(self, user_id: str, ticket_id: str, reason: str = "用户主动撤销") -> Dict[str, Any]:
        now = self.now_str()
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE tickets
                SET status = 'cancelled',
                    latest_update = ?,
                    updated_at = ?
                WHERE ticket_id = ? AND user_id = ?
                """,
                (f"{now} 已按用户确认撤销工单（原因：{reason}）。", now, ticket_id.upper(), user_id),
            )
            conn.execute(
                "INSERT INTO audit_logs (event_time, user_id, action, outcome, detail) VALUES (?, ?, 'cancel_ticket', 'executed', ?)",
                (now, user_id, f"ticket_id={ticket_id.upper()}, reason={reason}"),
            )
        return self.get_ticket_by_id(ticket_id.upper()) or {}

    def execute_handoff(
        self,
        user_id: str,
        reason: str,
        urgency: str,
        summary: str,
        known_facts: List[str],
        pending_items: List[str],
        assigned_queue: str = "人工综合专家队列",
    ) -> Dict[str, Any]:
        now = self.now_str()
        with self.connect() as conn:
            handoff_id = self._next_id(conn, "handoffs", "handoff_id", "HO")
            conn.execute(
                """
                INSERT INTO handoffs (
                    handoff_id, user_id, reason, urgency, summary, known_facts,
                    pending_items, status, assigned_queue, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)
                """,
                (
                    handoff_id,
                    user_id,
                    reason,
                    urgency,
                    summary,
                    json.dumps(known_facts, ensure_ascii=False),
                    json.dumps(pending_items, ensure_ascii=False),
                    assigned_queue,
                    now,
                ),
            )
            conn.execute(
                "INSERT INTO audit_logs (event_time, user_id, action, outcome, detail) VALUES (?, ?, 'handoff_to_human', 'executed', ?)",
                (now, user_id, f"handoff_id={handoff_id}, queue={assigned_queue}, reason={reason}"),
            )
        return {
            "handoff_id": handoff_id,
            "user_id": user_id,
            "reason": reason,
            "urgency": urgency,
            "summary": summary,
            "known_facts": known_facts,
            "pending_items": pending_items,
            "status": "queued",
            "assigned_queue": assigned_queue,
            "created_at": now,
        }

    # ---------- Enrichment helpers ----------

    @staticmethod
    def _enrich_account(row: Dict[str, Any]) -> Dict[str, Any]:
        row["status_label"] = ACCOUNT_STATUS_LABELS.get(row["status"], row["status"])
        row["auto_renew_label"] = "已开启自动续费" if row["auto_renew"] else "未开启自动续费"
        return row

    @staticmethod
    def _enrich_tx(row: Dict[str, Any]) -> Dict[str, Any]:
        row["status_label"] = TX_STATUS_LABELS.get(row["status"], row["status"])
        row["type_label"] = TX_TYPE_LABELS.get(row["tx_type"], row["tx_type"])
        return row

    @staticmethod
    def _enrich_refund(row: Dict[str, Any]) -> Dict[str, Any]:
        row["status_label"] = REFUND_STATUS_LABELS.get(row["status"], row["status"])
        return row

    @staticmethod
    def _enrich_ticket(row: Dict[str, Any]) -> Dict[str, Any]:
        row["status_label"] = TICKET_STATUS_LABELS.get(row["status"], row["status"])
        return row
