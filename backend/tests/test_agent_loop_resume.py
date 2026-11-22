"""Agent Loop 断点续跑（resume_state）语义测试。

覆盖（对照 agent-loop-checkpoint-hardening 计划）：
- resume overlay：持久字段（messages/iteration/检索结果/计数器）随
  resume_state 恢复，请求级字段（permission_filter 等）以本次请求为准
- 注入契约 fail-closed：permission_filter 缺失 → 丢弃 resume_state 按
  新 run 执行（yield "恢复校验未通过"），绝不带脏状态续跑
- _uncertain_tools 以 SSE WARNING 事件透出（副作用崩溃窗口 at-most-once）
- 计数器种子化：_empty_retrieval_count 恢复后连续空检索达到 Clarify 阈值
- 断点续跑 SSE 事件（"已从第 N 轮断点续跑"）
- memory_manager._heartbeat_fresh：心跳新鲜 / 过期 / 缺失的 stale 判定
- 同事务契约机械化：激活的 EventLogManager 绑定其他会话 → 自动模式抛
  RuntimeError（event_log_session_mismatch）

基座：纯桩（无 DB）；同 test_loop_checkpoint.py 的 Fake 家族。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from app.memory.memory_manager import MemoryManager
from app.rag.engine import AgenticRAGEngine


# ======================================================================
# Fakes（对齐 test_loop_checkpoint.py）
# ======================================================================


class _FakeLLM:
    def __init__(self, response: str = "generate") -> None:
        self.response = response
        self.seen_messages: list[list[dict[str, Any]]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[str | dict]:
        self.seen_messages.append(list(messages))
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


def _make_engine(
    llm_response: str = "generate",
    retriever: _FakeRetriever | None = None,
) -> AgenticRAGEngine:
    # 关闭走真实 LLM 的旁路组件（质量门禁/矛盾检测）— 保持单元测试离线
    try:
        from app.config import get_settings

        _s = get_settings()
        _s.RAG_QUALITY_GUARD_ENABLED = False
        _s.CONTRADICTION_DETECTION_ENABLED = False
    except Exception:  # pragma: no cover
        pass

    engine = AgenticRAGEngine(
        llm=_FakeLLM(llm_response),  # type: ignore[arg-type]
        mcp_client=_FakeMCPClient(),  # type: ignore[arg-type]
        retriever=retriever or _FakeRetriever(),  # type: ignore[arg-type]
        reranker=_FakeReranker(),  # type: ignore[arg-type]
        generator=_FakeGenerator(),  # type: ignore[arg-type]
        cache=None,
        max_iterations=3,
    )
    engine._faq_matcher = None
    engine._query_rewriter = None
    return engine


async def _fake_permission_filter(docs: list) -> list:
    return docs


def _make_resume_state(**overrides: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "query": "测试问题",
        "messages": [
            {"role": "system", "content": "stable"},
            {"role": "user", "content": "测试问题"},
            {"role": "user", "content": "[系统] 已检索到 1 篇文档"},
        ],
        "retrieved_docs": [{"doc_id": "d1", "content": "内容"}],
        "tool_results": [],
        "iteration": 2,
        "max_iterations": 3,
        "_same_decision_count": 0,
        "_empty_retrieval_count": 0,
    }
    state.update(overrides)
    return state


async def _drain(gen: AsyncIterator) -> list[Any]:
    out: list[Any] = []
    async for chunk in gen:
        out.append(chunk)
    return out


def _sse_contents(chunks: list[Any]) -> list[dict[str, Any]]:
    from app.utils.sse import SSEEvent

    return [c.data for c in chunks if isinstance(c, SSEEvent)]


# ======================================================================
# resume overlay / 注入契约
# ======================================================================


class TestResumeOverlay:
    @pytest.mark.asyncio
    async def test_resume_yields_resumed_event_and_restores_iteration(
        self,
    ) -> None:
        """断点续跑：yield "已从第 N 轮断点续跑"，iteration 从快照恢复。"""
        engine = _make_engine(llm_response="generate")
        resume = _make_resume_state()

        chunks = await _drain(
            engine.answer(
                "测试问题",
                "u1",
                "session-1",
                permission_filter=_fake_permission_filter,
                resume_state=resume,
            )
        )
        contents = _sse_contents(chunks)
        resumed_events = [
            c for c in contents if c.get("reason") == "resumed_run"
        ]
        assert resumed_events, "应 yield 断点续跑提示事件"
        assert resumed_events[0]["resumed_iteration"] == 2
        assert "断点续跑" in resumed_events[0]["content"]

    @pytest.mark.asyncio
    async def test_resume_restores_messages_and_docs(self) -> None:
        """持久字段恢复：messages 非空不被覆盖（执行现场保留）、
        retrieved_docs 随快照恢复并进入生成上下文。"""
        engine = _make_engine(llm_response="generate")
        fake_llm = engine.llm  # type: ignore[assignment]
        resume = _make_resume_state()

        chunks = await _drain(
            engine.answer(
                "测试问题",
                "u1",
                "session-1",
                permission_filter=_fake_permission_filter,
                resume_state=resume,
            )
        )
        # 生成阶段拿到的检索结果是恢复的 d1（而非重新检索的空结果）
        answer_tokens = [c for c in chunks if isinstance(c, str)]
        assert "".join(answer_tokens) == "答案"
        # messages 保留执行现场（含 "[系统] 已检索到" 增量摘要）—
        # think 决策调用应看到恢复的 messages（reflect 等后续调用不受限）
        assert fake_llm.seen_messages, "think 决策应调用 LLM"
        assert any(
            any("已检索到" in m.get("content", "") for m in msgs)
            for msgs in fake_llm.seen_messages
        ), "恢复的 messages 增量摘要不应被覆盖"

    @pytest.mark.asyncio
    async def test_request_level_fields_not_overwritten(self) -> None:
        """请求级字段以本次请求为准 — resume_state 不得覆盖 kb_ids /
        allowed_classifications / permission_filter。"""
        engine = _make_engine(llm_response="retrieve")
        resume = _make_resume_state(
            kb_ids=["stale-kb"],
            allowed_classifications=["top-secret"],
        )

        captured: dict[str, Any] = {}

        async def _spy_retrieve(state, kb_ids=None):
            captured["kb_ids"] = kb_ids
            captured["classifications"] = state.get("allowed_classifications")
            # 直接短路：不真正检索
            state["retrieved_docs"] = []

        engine._retrieve = _spy_retrieve  # type: ignore[method-assign]

        await _drain(
            engine.answer(
                "测试问题",
                "u1",
                "session-1",
                kb_ids=["fresh-kb"],
                permission_filter=_fake_permission_filter,
                resume_state=resume,
            )
        )
        assert captured["kb_ids"] == ["fresh-kb"]
        assert captured["classifications"] is None  # 请求参数未传 → None


class TestResumeContract:
    @pytest.mark.asyncio
    async def test_missing_permission_filter_drops_resume(self) -> None:
        """注入契约 fail-closed：permission_filter 缺失 → 丢弃 resume_state，
        yield "恢复校验未通过"，按新 run 执行。"""
        engine = _make_engine(llm_response="generate")
        resume = _make_resume_state()

        chunks = await _drain(
            engine.answer(
                "测试问题",
                "u1",
                "session-1",
                permission_filter=None,  # 契约缺口
                resume_state=resume,
            )
        )
        contents = _sse_contents(chunks)
        assert any(
            c.get("reason") == "resume_contract_failed" for c in contents
        )
        assert not any(c.get("reason") == "resumed_run" for c in contents)

    @pytest.mark.asyncio
    async def test_uncertain_tools_surfaced(self) -> None:
        """副作用崩溃窗口：_uncertain_tools 以 WARNING 事件透出。"""
        engine = _make_engine(llm_response="generate")
        resume = _make_resume_state(
            _uncertain_tools=[{"tool": "erp_write", "call_id": "c1"}]
        )

        chunks = await _drain(
            engine.answer(
                "测试问题",
                "u1",
                "session-1",
                permission_filter=_fake_permission_filter,
                resume_state=resume,
            )
        )
        contents = _sse_contents(chunks)
        uncertain = [c for c in contents if c.get("reason") == "uncertain_tools"]
        assert uncertain
        assert uncertain[0]["tools"] == ["erp_write"]


class TestCounterSeeding:
    @pytest.mark.asyncio
    async def test_empty_retrieval_count_seeded_clarify_exit(self) -> None:
        """计数器种子化：恢复 _empty_retrieval_count=1 + 本次空检索
        → 连续空检索达 Clarify 阈值（2）→ 规则级出口固定文案。"""
        from app.rag.engine import _CLARIFY_ANSWER

        engine = _make_engine(llm_response="retrieve", retriever=_FakeRetriever([]))
        resume = _make_resume_state(_empty_retrieval_count=1, retrieved_docs=[])

        chunks = await _drain(
            engine.answer(
                "测试问题",
                "u1",
                "session-1",
                permission_filter=_fake_permission_filter,
                resume_state=resume,
            )
        )
        tokens = [c for c in chunks if isinstance(c, str)]
        assert "".join(tokens) == _CLARIFY_ANSWER, (
            "恢复的空检索计数应触发 Clarify 出口（不再消耗 LLM 生成）"
        )


# ======================================================================
# stale 判定（memory_manager._heartbeat_fresh）
# ======================================================================


class TestHeartbeatFresh:
    def _mgr(self) -> MemoryManager:
        return MemoryManager.__new__(MemoryManager)  # 仅用纯函数方法

    def test_fresh_heartbeat(self) -> None:
        hb = datetime.now(timezone.utc) - timedelta(seconds=30)
        assert self._mgr()._heartbeat_fresh({"_run_heartbeat": hb.isoformat()})

    def test_stale_heartbeat(self) -> None:
        hb = datetime.now(timezone.utc) - timedelta(seconds=3600)
        assert not self._mgr()._heartbeat_fresh({"_run_heartbeat": hb.isoformat()})

    def test_missing_heartbeat_not_fresh(self) -> None:
        assert not self._mgr()._heartbeat_fresh({})
        assert not self._mgr()._heartbeat_fresh({"_run_heartbeat": None})

    def test_naive_timestamp_treated_as_utc(self) -> None:
        # 无时区时间戳按 UTC 解释（生产端 TIMESTAMPTZ 恒带时区，此为兜底）
        hb = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=10)
        assert self._mgr()._heartbeat_fresh({"_run_heartbeat": hb.isoformat()})


# ======================================================================
# 同事务契约机械化（event_log_session_mismatch）
# ======================================================================


class TestEventLogSessionContract:
    @pytest.mark.asyncio
    async def test_mismatched_active_event_log_raises(self) -> None:
        """激活的 EventLogManager 绑定其他会话 → 自动模式硬断言抛错。

        此前同事务契约仅靠 docstring + code review 守护，现机械化。
        """
        from app.memory.event_log import EventLogManager, event_log_scope
        from app.memory.checkpoint import CheckpointManager

        checkpoint_db = object()  # 哨兵会话 A
        event_db = object()  # 哨兵会话 B（不同对象）
        mgr = CheckpointManager.__new__(CheckpointManager)
        mgr.db = checkpoint_db
        mgr._tenant_id = None

        # 激活绑定会话 B 的 EventLogManager → base_seq 自动模式必须抛错
        with event_log_scope(EventLogManager(event_db)):
            with pytest.raises(RuntimeError, match="event_log_session_mismatch"):
                await mgr.save_checkpoint_with_event_log("s-1", {"iteration": 1})
