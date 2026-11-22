"""决策循环每轮 checkpoint（P2-CR）语义锁定测试。

背景：此前 agent_checkpoints 只在会话边界（memory.save_session）写入，
单次 run 中途崩溃无法断点续跑。本次改动把 save_checkpoint_with_event_log
接入 _run_decision_loop_streaming 每轮 retrieve/tool_call 动作完成处。

覆盖：
- retrieve 分支每轮动作完成即落 checkpoint（iteration 递增对齐）
- db=None 时跳过（引擎可脱离 db 运行）
- checkpoint 失败不中断主循环（旁路持久化，尽力而为）
- 单租户 NULL 会话显式走 system_scope 审计通道（与 save_session 同款契约）
- 无 session_id 时不落 checkpoint
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest

from app.rag.engine import AgenticRAGEngine, AgentState


# ======================================================================
# Fakes（对齐 test_trail_metrics.py 的桩实现，保持本文件自包含）
# ======================================================================


class _FakeLLM:
    def __init__(self, response: str = "generate") -> None:
        self.response = response

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[str | dict]:
        yield self.response


class _FakeRetriever:
    def __init__(self, candidates: list[dict[str, Any]] | None = None) -> None:
        self.candidates = candidates if candidates is not None else []

    async def search(
        self,
        query: str,
        kb_ids: list[str] | None = None,
        top_k: int = 20,
        filters: dict[str, Any] | None = None,
        classifications: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        return self.candidates


class _FakeReranker:
    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        return [
            {"index": i, "score": 0.9, "content": d.get("content", "")}
            for i, d in enumerate(documents[:top_k])
        ]


class _FakeGenerator:
    async def generate(self, **kwargs: Any) -> AsyncIterator[str]:
        yield "答案"


class _FakeMCPClient:
    async def get_tools_for_llm(self) -> list[dict[str, Any]]:
        return []

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        return "{}"


class _FakeCheckpointManager:
    """记录 save_checkpoint_with_event_log / complete_run 调用的桩。"""

    save_error: Exception | None = None
    #: 非 None 时强制返回该值（模拟条件 upsert 拒写 False）
    save_result: bool | None = None

    def __init__(self, db: Any) -> None:
        self.db = db
        self.calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    async def save_checkpoint_with_event_log(
        self,
        session_id: str,
        agent_state: dict,
        iteration: int = 0,
        base_seq: int | None = None,
        run_id: str | None = None,
    ) -> bool:
        if _FakeCheckpointManager.save_error is not None:
            raise _FakeCheckpointManager.save_error
        self.calls.append(
            {
                "session_id": session_id,
                "state": dict(agent_state),
                "iteration": iteration,
                "run_id": run_id,
            }
        )
        if _FakeCheckpointManager.save_result is not None:
            return _FakeCheckpointManager.save_result
        return True

    async def complete_run(
        self, session_id: str, run_id: str, status: str = "completed"
    ) -> bool:
        self.complete_calls.append(
            {"session_id": session_id, "run_id": run_id, "status": status}
        )
        return True


def _make_engine(llm_response: str = "retrieve") -> AgenticRAGEngine:
    return AgenticRAGEngine(
        llm=_FakeLLM(llm_response),
        mcp_client=_FakeMCPClient(),
        retriever=_FakeRetriever([{"doc_id": "d1", "content": "内容", "score": 0.9}]),
        reranker=_FakeReranker(),
        generator=_FakeGenerator(),
        cache=None,
        max_iterations=2,
    )


async def _fake_permission_filter(docs: list) -> list:
    """请求级权限过滤器桩 — async callable（PermissionFilter 契约），验证快照裁剪用。"""
    return docs


def _make_state(**overrides: Any) -> AgentState:
    state: AgentState = {
        "query": "测试问题",
        "rewritten_query": None,
        "user_id": "user-1",
        "session_id": "session-1",
        "messages": [],
        "retrieved_docs": [],
        "tool_results": [],
        "answer": "",
        "iteration": 0,
        "max_iterations": 2,
        "kb_ids": None,
        "memory_context": "",
    }
    state.update(overrides)  # type: ignore[typeddict-item]
    return state


@pytest.fixture()
def fake_checkpoint(monkeypatch: pytest.MonkeyPatch) -> list[_FakeCheckpointManager]:
    """替换 CheckpointManager 与租户解析 — 多租户直写路径。"""
    instances: list[_FakeCheckpointManager] = []
    monkeypatch.setattr(
        "app.memory.checkpoint.CheckpointManager",
        lambda db: _record_instance(instances, db),
    )
    monkeypatch.setattr(
        "app.core.tenant_context.session_tenant_id",
        _async_return(uuid.uuid4()),
    )
    return instances


def _record_instance(
    instances: list[_FakeCheckpointManager], db: Any
) -> _FakeCheckpointManager:
    mgr = _FakeCheckpointManager(db)
    instances.append(mgr)
    return mgr


class TestClobberAbort:
    @pytest.mark.asyncio
    async def test_clobber_rejection_aborts_run(
        self, fake_checkpoint: list[_FakeCheckpointManager]
    ) -> None:
        """并发败者 fail-closed：checkpoint 被条件 upsert 拒写（False）→
        循环立即中止并 yield ERROR 事件，不再消耗 LLM 迭代、不再产出答案。
        （Redis 锁降级放行时的第二道防线兜底）"""
        from app.utils.sse import SSEEvent, SSEEventType

        _FakeCheckpointManager.save_result = False
        try:
            engine = _make_engine(llm_response="retrieve")
            state = _make_state(permission_filter=_fake_permission_filter)

            chunks = []
            async for chunk in engine._run_decision_loop_streaming(
                state, db=object()
            ):
                chunks.append(chunk)

            error_events = [
                c
                for c in chunks
                if isinstance(c, SSEEvent)
                and c.event == SSEEventType.ERROR
                and c.data.get("reason") == "run_aborted_clobber"
            ]
            assert len(error_events) == 1, "拒写后应恰好 yield 一次中止 ERROR"
            # 中止后不再有后续 checkpoint 尝试（每轮一次，检索轮后即中止）
            saves = [c for m in fake_checkpoint for c in m.calls]
            assert len(saves) == 1
        finally:
            _FakeCheckpointManager.save_result = None


def _async_return(value: Any) -> Any:
    async def _resolve(_session: Any) -> Any:
        return value

    return _resolve


# ======================================================================
# 语义测试
# ======================================================================


class TestLoopCheckpoint:
    @pytest.mark.asyncio
    async def test_retrieve_loop_saves_checkpoint_per_iteration(
        self, fake_checkpoint: list[_FakeCheckpointManager]
    ) -> None:
        """每轮 retrieve 完成即落 checkpoint — iteration 与轮次对齐。

        llm 恒返 retrieve、检索非空（不触发 Clarify）、max_iterations=2：
        第 1/2 轮各落一次 checkpoint，第 3 轮 max_iterations 退出不再落。
        """
        engine = _make_engine(llm_response="retrieve")
        state = _make_state(permission_filter=_fake_permission_filter)

        async for _ in engine._run_decision_loop_streaming(state, db=object()):
            pass

        assert state["_max_iter_hit"] is True
        # 每轮 helper 都新建 manager 实例（轻量对象），按 calls 聚合断言
        saves = [c for m in fake_checkpoint for c in m.calls]
        assert [c["iteration"] for c in saves] == [1, 2]
        assert all(c["session_id"] == "session-1" for c in saves)
        # 快照包含当轮动作结果（非循环开始前的空状态）
        assert all(len(c["state"]["retrieved_docs"]) == 1 for c in saves)
        # P0-1: 快照标记 run 进行中
        assert all(
            c["state"].get("_run_status") == "running" for c in saves
        )
        # P0-2: 顶层 callable 被裁剪（permission_filter 不入快照）
        assert all("permission_filter" not in c["state"] for c in saves)

    @pytest.mark.asyncio
    async def test_skipped_without_db(
        self, fake_checkpoint: list[_FakeCheckpointManager]
    ) -> None:
        """db=None 时静默跳过 — 引擎可脱离 db 运行（单测/离线路径）。"""
        engine = _make_engine(llm_response="retrieve")
        state = _make_state()

        async for _ in engine._run_decision_loop_streaming(state):
            pass

        assert state["_max_iter_hit"] is True  # 循环本身正常执行
        assert fake_checkpoint == []

    @pytest.mark.asyncio
    async def test_checkpoint_failure_never_breaks_loop(
        self, fake_checkpoint: list[_FakeCheckpointManager], monkeypatch
    ) -> None:
        """checkpoint 写入异常仅告警 — 主循环照常跑满。"""
        _FakeCheckpointManager.save_error = RuntimeError("db down")
        try:
            engine = _make_engine(llm_response="retrieve")
            state = _make_state()

            async for _ in engine._run_decision_loop_streaming(state, db=object()):
                pass

            assert state["_max_iter_hit"] is True
            # 两次尝试都被调用（异常在桩内抛出，不影响循环推进）
            assert sum(len(m.calls) for m in fake_checkpoint) == 0
        finally:
            _FakeCheckpointManager.save_error = None

    @pytest.mark.asyncio
    async def test_single_tenant_uses_system_scope(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """单租户 NULL 会话 — 显式走 system_scope 审计通道（不 fail-open）。"""
        instances: list[_FakeCheckpointManager] = []
        scope_reasons: list[str] = []
        monkeypatch.setattr(
            "app.memory.checkpoint.CheckpointManager",
            lambda db: _record_instance(instances, db),
        )
        monkeypatch.setattr(
            "app.core.tenant_context.session_tenant_id", _async_return(None)
        )

        @asynccontextmanager
        async def _fake_system_scope(_db: Any, *, reason: str) -> AsyncIterator[None]:
            scope_reasons.append(reason)
            yield

        monkeypatch.setattr(
            "app.core.tenant_context.system_scope", _fake_system_scope
        )

        engine = _make_engine(llm_response="retrieve")
        state = _make_state()

        async for _ in engine._run_decision_loop_streaming(state, db=object()):
            pass

        assert scope_reasons == [
            "engine.loop_checkpoint_single_tenant",
            "engine.loop_checkpoint_single_tenant",
        ]
        saves = [c for m in instances for c in m.calls]
        assert [c["iteration"] for c in saves] == [1, 2]

    @pytest.mark.asyncio
    async def test_no_session_id_skips_checkpoint(
        self, fake_checkpoint: list[_FakeCheckpointManager]
    ) -> None:
        """无 session_id 直接跳过，不产生任何写入。"""
        engine = _make_engine(llm_response="generate")
        state = _make_state(session_id=None)

        await engine._save_loop_checkpoint(state, db=object())

        assert fake_checkpoint == []

    @pytest.mark.asyncio
    async def test_run_id_passthrough(
        self, fake_checkpoint: list[_FakeCheckpointManager]
    ) -> None:
        """state 内 _run_id 透传给 checkpoint 写入 — 并发防御与收尾标记的
        权威依据（run_id 贯穿：answer 包装层生成 → state → checkpoint）。"""
        engine = _make_engine(llm_response="retrieve")
        state = _make_state(_run_id="run-abc-123")

        async for _ in engine._run_decision_loop_streaming(state, db=object()):
            pass

        saves = [c for m in fake_checkpoint for c in m.calls]
        assert saves, "至少应有一次 checkpoint 写入"
        assert all(c["run_id"] == "run-abc-123" for c in saves)
        # run_id 同时随快照入 state（JSONB 内兼容读路径）
        assert all(c["state"].get("_run_id") == "run-abc-123" for c in saves)


# ======================================================================
# run 收尾标记（answer 包装层 complete_run）
# ======================================================================


class TestCompleteRunLifecycle:
    @pytest.mark.asyncio
    async def test_answer_success_marks_completed(
        self, fake_checkpoint: list[_FakeCheckpointManager]
    ) -> None:
        """answer 正常收尾 → complete_run(session_id, run_id, completed)。

        修复存量 bug：chat 路径 save_session(None) 跳过 checkpoint 且 engine
        从不写 completed → checkpoint 永远停留 running，每次新提问误报
        "上次未完成"。
        """
        engine = _make_engine(llm_response="generate")
        engine._query_rewriter = None

        async for _ in engine.answer(
            "问题",
            "u1",
            "session-1",
            permission_filter=_fake_permission_filter,
            db=object(),
        ):
            pass

        completes = [c for m in fake_checkpoint for c in m.complete_calls]
        assert len(completes) == 1
        assert completes[0]["session_id"] == "session-1"
        assert completes[0]["status"] == "completed"
        assert completes[0]["run_id"]  # uuid4 非空

    @pytest.mark.asyncio
    async def test_answer_exception_marks_failed(
        self, fake_checkpoint: list[_FakeCheckpointManager]
    ) -> None:
        """answer 异常 → complete_run 标 failed（run 未正常收尾）。"""

        class _BoomGenerator:
            async def generate(self, **kwargs: Any) -> AsyncIterator[str]:
                raise RuntimeError("generate exploded")
                yield ""  # pragma: no cover — 使其成为生成器

        engine = _make_engine(llm_response="generate")
        engine.generator = _BoomGenerator()
        engine._query_rewriter = None

        with pytest.raises(RuntimeError):
            async for _ in engine.answer(
                "问题",
                "u1",
                "session-1",
                permission_filter=_fake_permission_filter,
                db=object(),
            ):
                pass

        completes = [c for m in fake_checkpoint for c in m.complete_calls]
        assert len(completes) == 1
        assert completes[0]["status"] == "failed"

    @pytest.mark.asyncio
    async def test_no_db_skips_complete_run(
        self, fake_checkpoint: list[_FakeCheckpointManager]
    ) -> None:
        """db=None（离线路径）不调用 complete_run。"""
        engine = _make_engine(llm_response="generate")
        engine._query_rewriter = None

        async for _ in engine.answer(
            "问题", "u1", "session-1", permission_filter=_fake_permission_filter
        ):
            pass

        assert [c for m in fake_checkpoint for c in m.complete_calls] == []
