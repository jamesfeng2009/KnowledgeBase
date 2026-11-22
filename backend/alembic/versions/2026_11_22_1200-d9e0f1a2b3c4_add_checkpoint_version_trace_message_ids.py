"""checkpoint 版本表加 trace_id / message_id 排查关联列

Revision ID: d9e0f1a2b3c4
Revises: c8d9e0f1a2b3
Create Date: 2026-11-22 12:00:00

## 改了什么

仅在 ``agent_checkpoint_versions``（版本历史表）加两列可空关联 ID：

- ``trace_id``：本次 run 的根 Span ID（TraceContext._root_span_id）—
  从任意一条历史版本直接跳到 span 记录器 / Langfuse 的完整 trace 瀑布；
- ``message_id``：触发本次 run 的用户消息 ID（chat 路径）或 Celery
  task_id — 从消息详情 / 报警双向定位 checkpoint。

设计裁定：不加到 ``agent_checkpoints`` 指针表（保持精简，指针有 run_id
即够）；task_id 不单独存（Celery 的 session_id 即 ``task:{task_id}``
约定）；step_id 不进快照表（节点级 provenance 属于 agent_event_logs）；
parent_run_id 无多级 run 场景（YAGNI）。
"""

from __future__ import annotations

from alembic import op

# revision identifiers, used by Alembic.
revision = "d9e0f1a2b3c4"
down_revision = "c8d9e0f1a2b3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE agent_checkpoint_versions "
        "ADD COLUMN IF NOT EXISTS trace_id VARCHAR(64)"
    )
    op.execute(
        "ALTER TABLE agent_checkpoint_versions "
        "ADD COLUMN IF NOT EXISTS message_id VARCHAR(64)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_agent_checkpoint_versions_trace "
        "ON agent_checkpoint_versions (trace_id)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_agent_checkpoint_versions_trace")
    op.execute(
        "ALTER TABLE agent_checkpoint_versions DROP COLUMN IF EXISTS message_id"
    )
    op.execute(
        "ALTER TABLE agent_checkpoint_versions DROP COLUMN IF EXISTS trace_id"
    )
