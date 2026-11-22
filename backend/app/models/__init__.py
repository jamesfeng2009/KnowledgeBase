"""
模型层统一导出 — 导入所有 ORM 模型，确保 SQLAlchemy metadata 注册。

遵循单一职责：本文件仅做导出，不包含业务逻辑。
"""

from app.models.action import DocumentAction
from app.models.agent import AgentConfig
from app.models.ai_eval import (
    DocParseCase,
    DocParseDataset,
    DocParseResult,
    InjectionTestCase,
    InjectionTestResult,
    InjectionTestSuite,
    JudgeCase,
    JudgeDataset,
    JudgeResult,
    RagEvalDataset,
    RagEvalQuery,
    RagEvalResult,
)
from app.models.analytics import SearchLog
from app.models.apikey import ApiKey
from app.models.approval import ToolApproval
from app.models.audit import AuditFlow
from app.models.base import Base
from app.models.behavior import UserBehavior
from app.models.billing import Subscription, Tenant, UsageRecord
from app.models.checkpoint import AgentCheckpoint, AgentCheckpointVersion
from app.models.chunk import ChunkVersion, DocumentChunk
from app.models.comment import DocumentComment
from app.models.constraint import ConstraintAuditRecord, ConstraintRule
from app.models.conversation import Conversation, Message
from app.models.event_log import AgentEventLog
from app.models.feedback import Feedback
from app.models.finetune import DatasetExport
from app.models.folder import KbFolder
from app.models.gap import KnowledgeGap
from app.models.high_risk import HighRiskAuditRecord
from app.models.knowledge import Document, DocumentVersion, KnowledgeBase
from app.models.knowledge_approval import KnowledgeApproval
from app.models.knowledge_candidate import KnowledgeCandidate
from app.models.knowledge_compounding import (
    CompoundingTask,
    KnowledgeAsset,
    KnowledgeConflict,
)
from app.models.memory import EntityEvent, KnowledgeEntity, MemoryFact
from app.models.notification import Notification
from app.models.qa import QaAnswer, QaQuestion
from app.models.research import ResearchJob
from app.models.task_outbox import TaskOutbox
from app.models.testing import (
    TestCase,
    TestExecution,
    TestPlan,
    TestProject,
    TestRequirement,
    TestReview,
)
from app.models.ticket import Ticket
from app.models.tool_audit import ToolAuditLog
from app.models.user import Department, KbMember, User
from app.models.user_model_preference import UserModelPreference
from app.models.wiki import WikiPage, WikiPageLink, WikiPageVersion

__all__ = [
    "Base",
    "Department",
    "User",
    "KbMember",
    "KnowledgeBase",
    "Document",
    "DocumentVersion",
    "KbFolder",
    "Conversation",
    "ConstraintAuditRecord",
    "ConstraintRule",
    "Message",
    "QaQuestion",
    "QaAnswer",
    "DocumentComment",
    "AuditFlow",
    "Feedback",
    # 微调数据飞轮
    "DatasetExport",
    # 推荐模块用户行为
    "UserBehavior",
    "Tenant",
    "Subscription",
    "UsageRecord",
    # 记忆层 ORM
    "MemoryFact",
    "KnowledgeEntity",
    "EntityEvent",
    # 知识缺口 ORM
    "KnowledgeGap",
    # P1-8: 高风险拦截审计
    "HighRiskAuditRecord",
    # Agent 配置与 API 密钥
    "AgentConfig",
    "ApiKey",
    # 文档智能处理（3.16）
    "DocumentAction",
    # P0-2 分块编辑 + 版本历史
    "DocumentChunk",
    "ChunkVersion",
    # 知识健康度仪表盘（3.17）
    "SearchLog",
    # 知识主动推送（3.15）
    "Notification",
    # Agent Loop 状态检查点（最新指针 + 版本历史）
    "AgentCheckpoint",
    "AgentCheckpointVersion",
    # P2-7: Agent Loop 事件日志（混合恢复 — Checkpoint + Event Log）
    "AgentEventLog",
    # P1: 工具审批持久化
    "ToolApproval",
    # P2: 用户模型偏好
    "UserModelPreference",
    # 智能测试平台
    "TestProject",
    "TestRequirement",
    "TestCase",
    "TestReview",
    "TestPlan",
    "TestExecution",
    # IT 帮助台工单
    "Ticket",
    # AI 评测（Prompt Injection + RAG 检索 + 文档解析 + AI Judge）
    "InjectionTestSuite",
    "InjectionTestCase",
    "InjectionTestResult",
    "RagEvalDataset",
    "RagEvalQuery",
    "RagEvalResult",
    "DocParseDataset",
    "DocParseCase",
    "DocParseResult",
    "JudgeDataset",
    "JudgeCase",
    "JudgeResult",
    # 知识回流层
    "KnowledgeAsset",
    "CompoundingTask",
    "KnowledgeConflict",
    # P2: 知识回流审批
    "KnowledgeApproval",
    # P3: 沉淀候选池
    "KnowledgeCandidate",
    # Deep Research 幂等提交
    "ResearchJob",
    # P2 轻量 Outbox：任务欠投递发件箱
    "TaskOutbox",
    # 工具调用审计日志（app/rag/engine.py 写入、delivery_chain 聚合读取）
    "ToolAuditLog",
    # P0-1 Wiki 模式：自动生成互链知识库
    "WikiPage",
    "WikiPageVersion",
    "WikiPageLink",
]
