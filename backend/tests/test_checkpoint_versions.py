"""Checkpoint 版本化历史 + 并发防御（run_id/心跳）语义测试。

覆盖（对照 agent-loop-checkpoint-hardening 计划）：
- 版本追加：每次 save_checkpoint 在 agent_checkpoint_versions 追加一行
  （session 内 version 递增），base_seq 落版本表
- 保留策略：超过 retention 的旧版本被裁剪
- 条件 upsert 并发防御：存活 run（run_id 不同 + 心跳新鲜 + running）拒写；
  心跳过期（死 run）允许接管；同 run_id 可覆盖自己
- complete_run：按 run_id 定向标记 completed/failed，不误伤其他 run；
  心跳清空；版本表同步收尾
- load_checkpoint 注入 _run_id/_run_heartbeat 元数据
- delete_checkpoint 级联删除版本历史
- 防腐蚀 dropped 字段持久化进 state（_dropped_fields）

基座：conftest db_session（真实 PostgreSQL；ORM metadata 建表，
RLS 策略为迁移层产物，单元测试环境不启用）。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
import sqlalchemy as sa

REAL_STATE = {
    "iteration": 3,
    "retrieved_docs": ["d1", "d2"],
    "messages": [],
    # 生产循环逐轮写 running（engine._save_loop_checkpoint），快照必带
    "_run_status": "running",
}


def _manager(db_session):
    from app.memory.checkpoint import CheckpointManager

    return CheckpointManager(db_session)


async def _versions(db_session, session_id: str) -> list[dict]:
    rows = (
        await db_session.execute(
            sa.text(
                "SELECT version, run_id::text, iteration, status, base_seq, "
                "trace_id, message_id "
                "FROM agent_checkpoint_versions WHERE session_id = :s "
                "ORDER BY version"
            ),
            {"s": session_id},
        )
    ).all()
    return [
        {
            "version": r[0],
            "run_id": r[1],
            "iteration": r[2],
            "status": r[3],
            "base_seq": r[4],
            "trace_id": r[5],
            "message_id": r[6],
        }
        for r in rows
    ]


async def _pointer_row(db_session, session_id: str) -> dict | None:
    row = (
        await db_session.execute(
            sa.text(
                "SELECT run_id::text, run_heartbeat, "
                "agent_state->>'_run_status' "
                "FROM agent_checkpoints WHERE session_id = :s"
            ),
            {"s": session_id},
        )
    ).first()
    if row is None:
        return None
    return {"run_id": row[0], "heartbeat": row[1], "status": row[2]}


@pytest.fixture
def retention_3(monkeypatch: pytest.MonkeyPatch):
    """把版本保留条数夹紧为 3，避免触碰全局 settings。"""
    monkeypatch.setattr(
        "app.memory.checkpoint._checkpoint_version_retention", lambda: 3
    )


class TestVersionedHistory:
    async def test_versions_appended_per_save(self, db_session):
        """每次 save 追加一行版本（version 递增），base_seq 落版本表；
        排查关联 ID（trace_id/message_id）随 state 内部元数据落版本行。"""
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())

        assert await mgr.save_checkpoint(
            sid,
            {
                **REAL_STATE,
                "_trace_id": "span-root-123",
                "_message_id": "msg-456",
            },
            3,
            run_id=None,
            base_seq=7,
        )
        assert await mgr.save_checkpoint(
            sid, {**REAL_STATE, "iteration": 4}, 4, base_seq=9
        )
        await db_session.commit()

        versions = await _versions(db_session, sid)
        assert [v["version"] for v in versions] == [1, 2]
        assert versions[0]["base_seq"] == 7
        assert versions[1]["base_seq"] == 9
        # 排查关联：trace_id/message_id 落版本行（无值时为 NULL）
        assert versions[0]["trace_id"] == "span-root-123"
        assert versions[0]["message_id"] == "msg-456"
        assert versions[1]["trace_id"] is None
        # 指针表与最新版本一致
        pointer = await _pointer_row(db_session, sid)
        assert pointer is not None
        assert pointer["status"] == "running"

    async def test_retention_prunes_old_versions(
        self, db_session, retention_3
    ):
        """保留策略：只保留最近 N=3 版，更早版本被裁剪。"""
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())

        for i in range(5):
            await mgr.save_checkpoint(
                sid, {**REAL_STATE, "iteration": i}, i
            )
        await db_session.commit()

        versions = await _versions(db_session, sid)
        assert [v["version"] for v in versions] == [3, 4, 5]
        assert [v["iteration"] for v in versions] == [2, 3, 4]

    async def test_delete_checkpoint_cascades_versions(self, db_session):
        """delete_checkpoint 级联删除版本历史（不留孤儿行）。"""
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())

        await mgr.save_checkpoint(sid, dict(REAL_STATE), 3)
        await mgr.save_checkpoint(sid, {**REAL_STATE, "iteration": 4}, 4)
        await mgr.delete_checkpoint(sid)
        await db_session.commit()

        assert await _versions(db_session, sid) == []
        assert await _pointer_row(db_session, sid) is None


class TestConditionalUpsertDefense:
    async def test_live_foreign_run_rejected(self, db_session):
        """存活 run（run_id 不同 + 心跳新鲜 + running）→ 拒写。

        并发防御核心：两个并发 run 各自每轮 upsert，后来者不得覆盖
        先行者的快照。
        """
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())
        run_a = str(uuid.uuid4())

        assert await mgr.save_checkpoint(sid, dict(REAL_STATE), 3, run_id=run_a)
        # run_b 尝试覆盖 — run_a 心跳刚刚刷新（存活）→ 拒写
        run_b = str(uuid.uuid4())
        assert not await mgr.save_checkpoint(
            sid, {**REAL_STATE, "iteration": 99}, 99, run_id=run_b
        )
        await db_session.commit()

        pointer = await _pointer_row(db_session, sid)
        assert pointer["run_id"] == run_a
        assert pointer["status"] == "running"
        # 被拒写的快照不得追加版本历史
        versions = await _versions(db_session, sid)
        assert [v["iteration"] for v in versions] == [3]

    async def test_stale_run_taken_over(self, db_session):
        """心跳过期（死 run）→ 允许新 run 接管写入。"""
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())
        run_a = str(uuid.uuid4())
        run_b = str(uuid.uuid4())

        assert await mgr.save_checkpoint(sid, dict(REAL_STATE), 3, run_id=run_a)
        # 人工把心跳拨老（超过 AGENT_LOOP_STALE_SECONDS）
        await db_session.execute(
            sa.text(
                "UPDATE agent_checkpoints SET run_heartbeat = :hb "
                "WHERE session_id = :s"
            ),
            {
                "hb": datetime.now(timezone.utc) - timedelta(seconds=3600),
                "s": sid,
            },
        )
        assert await mgr.save_checkpoint(
            sid, {**REAL_STATE, "iteration": 4}, 4, run_id=run_b
        )
        await db_session.commit()

        pointer = await _pointer_row(db_session, sid)
        assert pointer["run_id"] == run_b

    async def test_same_run_can_overwrite_own_checkpoint(self, db_session):
        """同 run_id 可覆盖自己的 checkpoint（每轮心跳刷新即走此路径）。"""
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())
        run_a = str(uuid.uuid4())

        assert await mgr.save_checkpoint(sid, dict(REAL_STATE), 3, run_id=run_a)
        assert await mgr.save_checkpoint(
            sid, {**REAL_STATE, "iteration": 4}, 4, run_id=run_a
        )
        await db_session.commit()

        pointer = await _pointer_row(db_session, sid)
        assert pointer["run_id"] == run_a
        versions = await _versions(db_session, sid)
        assert [v["iteration"] for v in versions] == [3, 4]

    async def test_completed_checkpoint_always_writable(self, db_session):
        """状态非 running（completed/failed）的 checkpoint 无并发保护，
        任何调用方均可写入（正常的新 run 起点或会话边界覆写）。"""
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())
        run_a = str(uuid.uuid4())

        await mgr.save_checkpoint(
            sid,
            {**REAL_STATE, "_run_status": "completed"},
            3,
            run_id=run_a,
        )
        run_b = str(uuid.uuid4())
        assert await mgr.save_checkpoint(
            sid, {**REAL_STATE, "iteration": 9}, 9, run_id=run_b
        )
        await db_session.commit()

        pointer = await _pointer_row(db_session, sid)
        assert pointer["run_id"] == run_b


class TestCompleteRun:
    async def test_complete_run_marks_own_run_only(self, db_session):
        """complete_run 按 run_id 定向标记 — 不误伤其他 run。"""
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())
        run_a = str(uuid.uuid4())

        await mgr.save_checkpoint(
            sid, {**REAL_STATE, "_run_status": "running"}, 3, run_id=run_a
        )
        # run_b（别的 run）尝试收尾 → 不匹配，返回 False
        assert not await mgr.complete_run(sid, str(uuid.uuid4()))
        # run_a 收尾 → True
        assert await mgr.complete_run(sid, run_a, "completed")
        await db_session.commit()

        pointer = await _pointer_row(db_session, sid)
        assert pointer["status"] == "completed"
        assert pointer["heartbeat"] is None  # 收尾清空心跳
        versions = await _versions(db_session, sid)
        assert all(v["status"] == "completed" for v in versions)

    async def test_complete_run_failed_status(self, db_session):
        """异常收尾标 failed。"""
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())
        run_a = str(uuid.uuid4())

        await mgr.save_checkpoint(sid, dict(REAL_STATE), 3, run_id=run_a)
        assert await mgr.complete_run(sid, run_a, "failed")
        await db_session.commit()

        pointer = await _pointer_row(db_session, sid)
        assert pointer["status"] == "failed"


class TestLoadMetadataInjection:
    async def test_load_injects_run_metadata(self, db_session):
        """load_checkpoint 注入 _run_id/_run_heartbeat（恢复侧 stale 判定）。"""
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())
        run_a = str(uuid.uuid4())

        await mgr.save_checkpoint(sid, dict(REAL_STATE), 3, run_id=run_a)
        state = await mgr.load_checkpoint(sid)
        await db_session.commit()

        assert state is not None
        assert state["_run_id"] == run_a
        assert state["_run_heartbeat"]  # ISO 时间字符串


class TestSanitizeDroppedPersistence:
    async def test_dropped_fields_persisted_into_state(self, db_session):
        """防腐蚀剔除的字段路径持久化进 _dropped_fields — 恢复侧可感知
        "恢复后的 state ≠ 崩溃前的 state"，不再只有日志（静默丢失修复）。
        """
        mgr = _manager(db_session)
        sid = str(uuid.uuid4())

        async def _permission_filter(docs):
            return docs  # callable → 被 sanitize 剔除

        state = {
            **REAL_STATE,
            "permission_filter": _permission_filter,
        }
        assert await mgr.save_checkpoint(sid, state, 3)
        loaded = await mgr.load_checkpoint(sid)
        await db_session.commit()

        assert loaded is not None
        assert "permission_filter" not in loaded  # callable 被剔除
        dropped = loaded.get("_dropped_fields")
        assert dropped and any("permission_filter" in d for d in dropped)
