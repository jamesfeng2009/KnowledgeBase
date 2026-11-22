"""
Agent Checkpoint 模型 — 单一职责：Agent Loop 状态持久化。

定位：多轮对话中断恢复、Agent Loop 迭代状态追踪。
特点：基于 PostgreSQL 的 upsert（最新指针），版本历史见 AgentCheckpointVersion。

注意：CheckpointManager（app/memory/checkpoint.py）使用原生 SQL 操作此表，
本 ORM 模型主要用于 Alembic 迁移生成和 metadata 注册。
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Integer, String, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class AgentCheckpoint(Base):
    """Agent Loop 状态检查点表。

    存储 Agent Loop 的中间状态，支持多轮对话中断恢复。
    每个 session_id 唯一对应一条记录（upsert 语义）。
    """

    __tablename__ = "agent_checkpoints"

    # session_id 对应 Conversation.id（字符串形式）
    # 作为主键，唯一标识一个会话的检查点
    session_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, comment="会话 ID（对应 Conversation ID）"
    )
    # Agent 完整状态（messages, retrieved_docs, tool_results 等）
    agent_state: Mapped[dict | None] = mapped_column(
        JSONB, nullable=True, comment="Agent 完整状态 JSON"
    )
    # 当前迭代次数
    iteration: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="当前迭代次数"
    )
    # 更新时间（每次 save_checkpoint 时更新）
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("NOW()"),
        onupdate=text("NOW()"),
        nullable=False,
        comment="最后更新时间",
    )
    # 并发防御：写方 run 归属（条件 upsert 依据 — run_id 不匹配且心跳未过期则拒写）
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True), nullable=True, comment="写入方 run ID（uuid）"
    )
    # 并发防御：run 心跳 — 每轮 checkpoint 刷新；超过 stale 阈值视为死 run 可接管
    run_heartbeat: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="run 心跳时间（每轮 checkpoint 刷新）",
    )
    # B6: 租户隔离 — 与 memory_facts 同款 fail-closed RLS（迁移 f6a7b8c9d0e1）
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True), nullable=True, comment="租户 ID（多租户隔离）"
    )


class AgentCheckpointVersion(Base):
    """Agent Loop Checkpoint 版本历史表（append-only）。

    每次 save_checkpoint 成功后追加一行（session 内 version 递增），
    保留策略由应用层裁剪（默认最近 N 版）。``agent_checkpoints`` 为
    "最新指针"，本表提供历史回溯（time-travel 能力的数据基础）。

    注意：CheckpointManager 使用原生 SQL 操作此表，本 ORM 模型主要用于
    Alembic 迁移生成和 metadata 注册。
    """

    __tablename__ = "agent_checkpoint_versions"

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True, comment="自增主键"
    )
    # session_id 对应 Conversation.id（字符串形式）
    session_id: Mapped[str] = mapped_column(
        String(64), nullable=False, comment="会话 ID（对应 Conversation ID）"
    )
    # session 内递增版本号（每次 save +1，从 1 开始）
    version: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="session 内版本号（递增）"
    )
    # 写入方 run 归属
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True), nullable=True, comment="写入方 run ID（uuid）"
    )
    # 本次版本的完整状态快照
    agent_state: Mapped[dict | None] = mapped_column(
        JSONB, nullable=True, comment="Agent 完整状态 JSON"
    )
    iteration: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="当前迭代次数"
    )
    # run 状态（running / completed / failed）
    status: Mapped[str] = mapped_column(
        String(16), default="running", nullable=False, comment="run 状态"
    )
    # 对应 EventLog seq（混合恢复：快照 + 从 base_seq 重放后续事件）
    base_seq: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="对应 EventLog seq"
    )
    # 排查关联：本次 run 的根 Span ID（跳转 span 记录器 / Langfuse trace）
    trace_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True, comment="关联的根 Span / Trace ID"
    )
    # 排查关联：触发本次 run 的用户消息 ID（chat）或 Celery task_id
    message_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True, comment="关联的用户消息 ID / task_id"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("NOW()"),
        nullable=False,
        comment="版本创建时间",
    )
    # B6: 租户隔离 — 与 agent_checkpoints 同款 fail-closed RLS（迁移 c8d9e0f1a2b3）
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True), nullable=True, comment="租户 ID（多租户隔离）"
    )

    __table_args__ = (
        # session 内版本号唯一 — 条件 upsert 串行化写者后的兜底约束；
        # 版本 INSERT 的 ON CONFLICT (session_id, version) DO NOTHING 依赖它
        UniqueConstraint(
            "session_id",
            "version",
            name="uq_agent_checkpoint_versions_session_version",
        ),
    )
