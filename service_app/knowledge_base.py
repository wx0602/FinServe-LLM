"""Structured financial service knowledge base with lightweight Chinese retrieval."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class KBArticle:
    kb_id: str
    category: str
    title: str
    keywords: List[str]
    content: str


KNOWLEDGE_ARTICLES: List[KBArticle] = [
    KBArticle(
        kb_id="KB001",
        category="会员与续费",
        title="黑金/白银会员收费标准与自动续费规则",
        keywords=["会员", "黑金", "白银", "自动续费", "收费", "月卡", "季卡", "年卡", "扣费", "取消续费", "退订"],
        content=(
            "1. 会员收费标准：FinServe 黑金月卡 39 元/月，白银季卡 99 元/季，黑金年卡 328 元/年。\n"
            "2. 自动续费规则：开通连续包月/包季服务后，系统将在到期前 24 小时自动扣费并发送短信提醒。\n"
            "3. 如何取消自动续费：可随时在 App【我的-会员中心-续费管理】或经在线客服确认后关闭自动续费；"
            "关闭后当期已购买的会员权益依然有效至周期结束，下一周期不再扣费。"
        ),
    ),
    KBArticle(
        kb_id="KB002",
        category="退款规则",
        title="异常/重复扣款与自助退款政策",
        keywords=["退款", "重复扣款", "多扣", "扣了两次", "退费", "到账时间", "上限", "500元", "30天", "时效"],
        content=(
            "1. 自助退款条件：交易须为已成功扣款或系统标记的异常重复扣款，处于 30 天退款有效期内，且账户状态正常（未冻结）。\n"
            "2. 权限边界：AI 客服单笔自助退款上限为 500 元；单笔超过 500 元或超过 30 天的交易，须转人工复核专员审批。\n"
            "3. 到账时效：经系统核验确属重复扣款且金额不超过 100 元的，经用户确认后可极速退回账户余额（实时到账）；"
            "其他合规退款提交审核后预计 1-3 个工作日原路退回原支付渠道。\n"
            "4. 防重复规则：同一笔交易不可重复提交退款申请；已退款或正在退款审核中的订单不会再次受理。"
        ),
    ),
    KBArticle(
        kb_id="KB003",
        category="账户安全与风控",
        title="账户冻结原因与解冻办理流程",
        keywords=["冻结", "解冻", "风控", "异地登录", "异常登录", "无法交易", "身份核验", "限制"],
        content=(
            "1. 触发冻结的常见原因：异地高频登录、短时间异常大额转账尝试、涉诈风险提示或司法协查等。\n"
            "2. 冻结期间限制：账户余额安全不受影响，但暂停支付、转账、消费及自助资金变更操作。\n"
            "3. 解冻流程：出于资金安全要求，AI 客服无权直接解除账户冻结。需本人通过 App【安全中心-刷脸实名核验】"
            "提交解冻申诉，或由客服为您创建【账户风控与解冻】工单并转人工风控核验专员审核，通常 1-2 个工作日内完成。"
        ),
    ),
    KBArticle(
        kb_id="KB004",
        category="账户安全与风控",
        title="账户部分受限（风险测评过期）说明",
        keywords=["受限", "部分受限", "风险测评", "过期", "不能买理财", "提额", "解除受限"],
        content=(
            "1. 监管要求：金融理财产品的风险承受能力测评有效期为 1 年。测评过期后，账户将进入“部分受限”状态。\n"
            "2. 受限范围：不影响账户余额查询、已持仓理财的正常赎回及提现，但暂不支持新购中高风险理财或申请信用提额。\n"
            "3. 解除方式：登录 App【理财-风险测评】重新完成问卷测评后立即恢复正常，无需人工等待。"
        ),
    ),
    KBArticle(
        kb_id="KB005",
        category="工单与投诉",
        title="工单处理时效、进度查询与加急规则",
        keywords=["工单", "进度", "三天", "处理人", "催办", "撤销工单", "编号", "投诉", "时效"],
        content=(
            "1. 处理时效：普通咨询/账务工单通常 24 小时内响应、1-3 个工作日办结；高优先级或升级工单 4 小时内由专员跟进。\n"
            "2. 忘记编号怎么办：无需记住工单号或交易号，系统可直接按当前登录账户为您查询全部工单进度及当前负责处理组。\n"
            "3. 撤销工单：仅“待受理”或“处理中”的工单支持用户确认后撤销；已办结或已撤销工单不可重复撤销。"
        ),
    ),
    KBArticle(
        kb_id="KB006",
        category="理财与交易",
        title="理财申购、赎回与清算到账规则",
        keywords=["理财", "赎回", "申购", "T+1", "清算", "到账", "处理中", "季季盈", "月月鑫"],
        content=(
            "1. 交易日规则：交易日 15:00 前提交的赎回申请按当日净值确认，通常 T+1 个工作日 18:00 前到账账户余额；"
            "15:00 后或节假日提交的顺延至下一交易日计算。\n"
            "2. 处理中交易说明：处于“处理中”清算阶段的赎回或交易暂无法发起退款或撤销，需等待清算完成。\n"
            "3. 大额申购退回：已确认成功的理财申购若需退出，应按产品赎回规则办理，无法通过普通小额自助退款撤销。"
        ),
    ),
    KBArticle(
        kb_id="KB007",
        category="转账与手续费",
        title="转账失败原因与手续费收费标准",
        keywords=["转账", "失败", "手续费", "提现", "加急提现", "跨行", "未扣款"],
        content=(
            "1. 转账失败核查：被风控拦截或通道失败的转账（状态为“交易失败”）不会实际扣除账户余额，也无需申请退款；"
            "如银行卡端出现短时预授权，一般 24 小时内自动退回。\n"
            "2. 手续费标准：普通提现（T+1 到账）免手续费；加急实时提现按单笔金额 0.1% 收取（最低 2 元，最高 59 元）；"
            "跨行大额转账（单笔 5 万元以上）收取 25 元/笔通道费，黑金会员每月享 3 次免手续费额度。"
        ),
    ),
    KBArticle(
        kb_id="KB008",
        category="隐私与合规",
        title="隐私信息保护与客服操作确认规范",
        keywords=["隐私", "身份证", "密码", "验证码", "银行卡号", "安全", "确认", "擅自"],
        content=(
            "1. 隐私保护红线：平台客服绝不会在聊天中索要您的完整身份证号、登录/支付密码、短信验证码或完整银行卡号，"
            "请勿在对话中发送上述敏感信息。\n"
            "2. 操作确认原则：咨询业务规则绝不会自动提交任何申请；凡涉及退款、关闭续费、创建或撤销工单等真实业务变更，"
            "必须先向您明确告知操作对象与影响，经您本人明确确认后才会执行。"
        ),
    ),
    KBArticle(
        kb_id="KB009",
        category="人工服务",
        title="人工客服工作时间与转人工交接标准",
        keywords=["人工", "转人工", "投诉", "专员", "工作时间", "电话", "交接"],
        content=(
            "1. 服务时间：在线人工客服每日 08:00-22:00 提供服务，紧急风控/挂失专线 7×24 小时值守（400-880-9527）。\n"
            "2. 自动转人工触发条件：单笔退款超 500 元、账户风控解冻、复杂纠纷投诉、连续操作失败或用户明确要求转人工时，"
            "AI 客服会整理已知信息、涉及单号和待办事项生成结构化交接单，确保人工接手后无需您重复说明情况。"
        ),
    ),
    KBArticle(
        kb_id="KB010",
        category="增值服务",
        title="个人信用评估报告费用与退费说明",
        keywords=["信用报告", "评估报告", "19.9", "增值服务", "电子报告"],
        content=(
            "1. 收费标准：平台个人信用评估报告为按次收费增值服务，单次 19.90 元，付费后即时生成电子报告。\n"
            "2. 退费规则：如因系统故障未成功生成报告或存在误扣费，可在 30 天内申请退款；若已正常生成且查阅，无质量问题一般不支持退费，有争议可提交工单复核。"
        ),
    ),
]


def _tokenize_zh(text: str) -> List[str]:
    text = text.lower()
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text)
    bigrams = [text[i : i + 2] for i in range(len(text) - 1) if "\u4e00" <= text[i] <= "\u9fff" and "\u4e00" <= text[i + 1] <= "\u9fff"]
    return words + bigrams


class KnowledgeBase:
    """In-memory structured KB retriever tailored for Chinese financial customer service."""

    def __init__(self, articles: List[KBArticle] | None = None):
        self.articles = articles or KNOWLEDGE_ARTICLES

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, object]]:
        query = (query or "").strip()
        if not query:
            return []
        q_lower = query.lower()
        q_tokens = set(_tokenize_zh(q_lower))
        scored = []
        for art in self.articles:
            score = 0.0
            for kw in art.keywords:
                if kw.lower() in q_lower:
                    score += 4.5 + len(kw) * 0.4
            if art.category.lower() in q_lower:
                score += 3.0
            doc_text = f"{art.title} {art.category} {art.content}"
            doc_tokens = set(_tokenize_zh(doc_text))
            overlap = len(q_tokens & doc_tokens)
            if overlap:
                score += overlap / math.sqrt(max(len(doc_tokens), 1)) * 6.0
            if score > 0.8:
                scored.append((score, art))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = []
        for score, art in scored[:top_k]:
            results.append(
                {
                    "kb_id": art.kb_id,
                    "category": art.category,
                    "title": art.title,
                    "score": round(score, 2),
                    "content": art.content,
                }
            )
        return results

    def list_all(self) -> List[Dict[str, str]]:
        return [
            {
                "kb_id": a.kb_id,
                "category": a.category,
                "title": a.title,
                "content": a.content,
            }
            for a in self.articles
        ]
