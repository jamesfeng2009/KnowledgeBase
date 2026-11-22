"""agent checkpoint 版本化历史 + run 并发防御字段

Revision ID: c8d9e0f1a2b3
Revises: b7c8d9e0f1a2
Create Date: 2026-11-22 10:00:00

## 改了什么

1. 新建 ``agent_checkpoint_versions``（append-only 版本历史表）：
   此前 ``agent_checkpoints`` 每 session 一行、逐轮 upsert 覆盖写，
   崩溃恢复只能回到"最近一轮"，没有任何历史回溯能力。新表每次
   save 追加一行（session 内 version 递增），保留策略由应用层裁剪
   （默认最近 20 版），``agent_checkpoints`` 退化为"最新指针"，
   读路径零改动。
2. ``agent_checkpoints`` 补 ``run_id uuid`` / ``run_heartbeat timestamptz``
   真实列：并发写竞态防御的条件 upsert 需要 run 归属与心跳可索引、
   可观测（JSONB 表达式无法走索引）。
3. 新表复刻 7a8b9c0d1e2f 的 fail-closed RLS 策略（同谓词）。

版本表保留策略裁剪（DELETE 超龄版本）在应用层同事务执行，迁移不回填
历史数据（存量 checkpoint 无版本化历史，首写起生效）。
"""

from __future__ import annotations

from alembic import op

# revision identifiers, used by Alembic.
revision = "c8d9e0f1a2b3"
down_revision = "b7c8d9e0f1a2"
branch_labels = None
depends_on = None

# 与 7a8b9c0d1e2f / e8f9a0b1c2d3 完全一致的 fail-closed 谓词
# （GUC 缺失拒绝所有行）
_PREDICATE = (
    "current_setting('app.tenant_id', true) = '*' "
    "OR tenant_id::text = current_setting('app.tenant_id', true)"
)


def upgrade() -> None:
    # 1. 版本历史表（append-only）
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_checkpoint_versions (
            id BIGSERIAL PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            version INTEGER NOT NULL,
            run_id UUID,
            agent_state JSONB,
            iteration INTEGER NOT NULL DEFAULT 0,
            status VARCHAR(16) NOT NULL DEFAULT 'running',
            base_seq INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            tenant_id UUID,
            CONSTRAINT uq_agent_checkpoint_versions_session_version
                UNIQUE (session_id, version),
            CONSTRAINT ck_agent_checkpoint_versions_status
                CHECK (status IN ('running', 'completed', 'failed'))
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_agent_checkpoint_versions_session_version "
        "ON agent_checkpoint_versions (session_id, version DESC)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_agent_checkpoint_versions_tenant "
        "ON agent_checkpoint_versions (tenant_id)"
    )

    # 2. 最新指针表补 run 归属与心跳真实列
    op.execute("ALTER TABLE agent_checkpoints ADD COLUMN IF NOT EXISTS run_id uuid")
    op.execute(
        "ALTER TABLE agent_checkpoints "
        "ADD COLUMN IF NOT EXISTS run_heartbeat timestamptz"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_agent_checkpoints_run "
        "ON agent_checkpoints (run_id)"
    )

    # 3. 版本表 fail-closed RLS（同 7a8b9c0d1e2f 范式）
    op.execute("ALTER TABLE agent_checkpoint_versions ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE agent_checkpoint_versions FORCE ROW LEVEL SECURITY")
    op.execute("DROP POLICY IF EXISTS tenant_isolation ON agent_checkpoint_versions")
    op.execute(
        "CREATE POLICY tenant_isolation ON agent_checkpoint_versions FOR ALL "
        f"USING ({_PREDICATE}) WITH CHECK ({_PREDICATE})"
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS tenant_isolation ON agent_checkpoint_versions")
    op.execute("ALTER TABLE agent_checkpoint_versions DISABLE ROW LEVEL SECURITY")
    op.execute("DROP TABLE IF EXISTS agent_checkpoint_versions")
    op.execute("DROP INDEX IF EXISTS ix_agent_checkpoints_run")
    op.execute("ALTER TABLE agent_checkpoints DROP COLUMN IF EXISTS run_heartbeat")
    op.execute("ALTER TABLE agent_checkpoints DROP COLUMN IF EXISTS run_id")
