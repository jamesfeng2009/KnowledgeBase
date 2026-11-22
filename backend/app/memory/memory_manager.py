"""
四级记忆编排器 — 单一职责：协调四级记忆源的读写。

记忆层级（从快到慢）：
  L1 短期窗口    — 当前对话最近 N 条消息（Message 表）
  L2 Checkpoint  — Agent Loop 会话状态（Agent Loop 中间状态）
  L3 Mem0        — 跨会话长期偏好和事实
  L4 工作记忆    — 当前任务相关的实体和关系

遵循开闭原则：新增记忆源只需扩展 MemoryManager，不修改调用方。
遵循单一职责：编排器只做协调，具体存储委托给各管理器。
"""

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.llm.factory import get_llm_provider
from app.memory.checkpoint import (
    RUN_STATUS_FIELD,
    RUN_STATUS_RUNNING,
    CheckpointManager,
)
from app.memory.conflict_arbiter import (
    ACTION_DISCARD,
    MemoryConflictArbiter,
)
from app.memory.graphiti_manager import GraphitiManager
from app.memory.mem0_manager import Mem0Manager
from app.utils.logger import get_logger

logger = get_logger(__name__)

# P1-Opt5: L3 用户偏好注入 top-N（从全量 10 条缩减到 top-3，省 ~200 tok）
_L3_INJECT_TOP_N = 3

# P1-1: LLM 事实提取的最低重要性阈值（1-5），低于此值不入库
_MIN_IMPORTANCE = 3


def _fact_to_dict(fact) -> dict:
    """将 MemoryFact ORM 对象转换为 dict，供 prompt 渲染层以键值方式消费。

    消费端（to_system_prompt / chat_service 滚动摘要 / Agent 基类）统一使用
    f["fact_text"] / f.get("category") 的 dict 访问方式，直接传 ORM 对象会抛
    AttributeError/TypeError，导致有记忆的用户第二轮对话起必崩。
    """
    return {
        "id": str(fact.id),
        "category": fact.category,
        "fact_text": fact.fact_text,
        "fact_key": fact.fact_key,
        "fact_value": fact.fact_value,
    }


class MemoryContext:
    """聚合后的记忆上下文 — 传递给 Agent Loop 的完整记忆。

    B8: L1 短期窗口职责归 chat 的 Redis/PG 热层（short_term_cache +
    _build_engine_memory_context 历史注入）；原 short_term 字段从未被
    填充，属僵尸字段，已删除。
    """

    def __init__(self):
        self.checkpoint: dict | None = None  # L2: 会话状态
        self.user_facts: list[dict] = []  # L3: 用户偏好和事实
        self.working_memory: list[dict] = []  # L4: 工作记忆
        # P0-1: 上次 run 中断标记 — checkpoint 的 _run_status 为 running
        # 时置 True
        self.interrupted_run: bool = False
        # 断点续跑候选 — interrupted 且 run 心跳未过期（非死 run），
        # chat_service 据此决定是否走自动续跑（AGENT_LOOP_AUTO_RESUME）
        self.resume_candidate: bool = False

    def to_system_prompt(self) -> str:
        """将记忆上下文转换为 system prompt 片段（L2/L3/L4）。

        L3 用户偏好从全量 top-10 缩减到 top-3，省 ~200 tok（P1-Opt5）。
        L1 对话历史由 chat 热层单独注入，不在此渲染（B8）。

        Returns:
            拼接后的 system prompt 片段。
        """
        parts = []

        # P1-Opt5: L3 用户偏好 — top-3 而非 top-10
        if self.user_facts:
            prefs = [
                f["fact_text"]
                for f in self.user_facts
                if f.get("category") == "preference"
            ]
            if prefs:
                parts.append(
                    "用户偏好：\n"
                    + "\n".join(f"  - {p}" for p in prefs[:_L3_INJECT_TOP_N])
                )

            summaries = [
                f["fact_text"]
                for f in self.user_facts
                if f.get("category") == "summary"
            ]
            if summaries:
                parts.append(
                    "历史摘要：\n"
                    + "\n".join(f"  - {s}" for s in summaries[:_L3_INJECT_TOP_N])
                )

        # L4: 工作记忆
        if self.working_memory:
            working = [f["fact_text"] for f in self.working_memory]
            parts.append("当前任务上下文：\n" + "\n".join(f"  - {w}" for w in working))

        # L2: Checkpoint 进度参考 — chat 路径的加载只渲染这段文本，
        # 并不真正恢复 Agent Loop 状态，因此不得谎称「从上次中断处恢复」（B4）。
        # 存根 checkpoint（iteration=0 且无检索结果）不渲染。
        if self.checkpoint:
            iteration = self.checkpoint.get("iteration", 0)
            retrieved_count = len(self.checkpoint.get("retrieved_docs", []))
            if iteration > 0 or retrieved_count > 0:
                parts.append(
                    f"（历史进度参考：已迭代 {iteration} 次，已检索 {retrieved_count} 条文档；"
                    "仅供了解既往进度，不代表可从中断处继续执行）"
                )

        return "\n\n".join(parts) if parts else ""

    def to_dict(self) -> dict:
        return {
            "checkpoint": self.checkpoint,
            "user_facts": self.user_facts,
            "working_memory": self.working_memory,
        }


class MemoryManager:
    """四级记忆编排器 — 协调所有记忆源的读写。

    使用方式：
        memory = MemoryManager(db)
        ctx = await memory.build_context(user_id, session_id, query=query)
        system_prompt = ctx.to_system_prompt()

        # 对话结束后保存
        await memory.save_session(user_id, session_id, agent_state, summary)
    """

    def __init__(
        self,
        db: AsyncSession,
        sidecar: Any | None = None,
        tenant_id: uuid.UUID | None = None,
    ):
        self.db = db
        self.mem0 = Mem0Manager(db, tenant_id=tenant_id)
        self.graphiti = GraphitiManager(db, tenant_id=tenant_id)
        self.checkpoint = CheckpointManager(db, tenant_id=tenant_id)
        # 机制二：写入时增量冲突整合（仲裁器复用 mem0 的检索能力）
        self.arbiter = MemoryConflictArbiter(self.mem0)
        # P2-1: 副车道检索器（可注入以便测试；为 None 时按需惰性创建）
        self._sidecar = sidecar
        # P1a: 租户上下文 — checkpoint 独立会话需要传播 app.tenant_id（RLS）
        self._tenant_id = tenant_id

    async def _load_checkpoint_isolated(self, session_id: str) -> dict[str, Any] | None:
        """L2 Checkpoint 加载 — 独立短会话执行（P1a 并发安全修复）。

        SQLAlchemy AsyncSession 不允许并发使用：gather 各分支若共享请求
        会话，asyncpg 会在同一连接上并发派发查询并抛
        "another operation is in progress"。因此 checkpoint 分支改用
        独立短会话，与 mem0 分支（请求会话内串行 L3→L4）真正并行。
        新会话内传播租户 GUC，保持与请求会话一致的 RLS 边界。
        """
        from sqlalchemy import text

        from app.core.tenant_context import session_tenant_id, system_scope
        from app.database import async_session_factory

        async with async_session_factory() as session:
            tenant_id = self._tenant_id
            if tenant_id is None:
                # 构造参数未指定时传播请求会话 GUC，保持 RLS 边界一致
                tenant_id = await session_tenant_id(self.db)
            if tenant_id is not None:
                tenant_uuid = uuid.UUID(str(tenant_id))
                await session.execute(
                    text(f"SET LOCAL app.tenant_id = '{tenant_uuid}'")
                )
                return await CheckpointManager(session).load_checkpoint_with_event_log(
                    session_id
                )
            # B7: 单租户 NULL checkpoint 无 GUC 可读 — 显式审计 '*' 通道
            # （B3 同款契约）；混合恢复重放 base_seq 之后的事件增量
            async with system_scope(
                session, reason="memory_manager.single_tenant_checkpoint_load"
            ):
                return await CheckpointManager(session).load_checkpoint_with_event_log(
                    session_id
                )

    def _heartbeat_fresh(self, checkpoint: dict) -> bool:
        """run 心跳是否新鲜（未过期）— 过期视为死 run，不做断点续跑。

        心跳随每轮 checkpoint 刷新（run_heartbeat 真实列，load 时以
        ``_run_heartbeat`` 注入 state）。无心跳（旧行/被 complete_run
        清空）视为不新鲜，回退到"标记提示"旧行为。
        """
        raw = checkpoint.get("_run_heartbeat")
        if not raw:
            return False
        try:
            hb = datetime.fromisoformat(str(raw))
        except (TypeError, ValueError):
            return False
        if hb.tzinfo is None:
            hb = hb.replace(tzinfo=timezone.utc)
        try:
            from app.config import get_settings

            stale_seconds = int(get_settings().AGENT_LOOP_STALE_SECONDS)
        except Exception:
            stale_seconds = 600
        age = (datetime.now(timezone.utc) - hb).total_seconds()
        return 0 <= age < stale_seconds

    def _get_sidecar(self) -> Any | None:
        """返回副车道检索器；未注入且开关关闭时返回 None（走原逻辑）。

        P2-1: 仅当显式注入 sidecar，或配置 MEMORY_SIDECAR_ENABLED=True 时启用。
        默认关闭，保证零行为回归。
        """
        if self._sidecar is not None:
            return self._sidecar
        try:
            from app.config import get_settings

            if not get_settings().MEMORY_SIDECAR_ENABLED:
                return None
            from app.memory.sidecar import SidecarMemoryRetriever

            return SidecarMemoryRetriever(
                model_id=get_settings().MEMORY_SIDECAR_MODEL or None
            )
        except Exception as exc:
            logger.warning("sidecar.init_failed", error=str(exc))
            return None

    async def build_context(
        self,
        user_id: uuid.UUID,
        session_id: str | None = None,
        query: str | None = None,
    ) -> MemoryContext:
        """构建完整的记忆上下文（四级合并）。

        Args:
            user_id: 用户 ID
            session_id: 会话 ID（为 None 则跳过 Checkpoint）
            query: 当前用户查询（传入后 L3 长期记忆使用语义检索，
                而非简单的时间排序平铺）

        Returns:
            MemoryContext 对象，包含所有层级的记忆
        """
        ctx = MemoryContext()

        # L2/L3/L4 并行加载（P1a：对标竞品并行检索，延迟从串行叠加变最慢一路）
        # 各路独立降级：单路失败只记日志，不影响其余记忆源。
        # 并发安全：gather 各分支禁止共享请求 AsyncSession（asyncpg 会在同一
        # 连接上并发派发查询而报错）—— checkpoint 走独立短会话（见
        # _load_checkpoint_isolated），L3/L4 在请求会话内串行为一个分支。
        # 注意：gather 不接受 None，无 session_id 时用空协程占位保持下标稳定。
        async def _no_checkpoint() -> None:
            return None

        async def _search_l3_l4() -> tuple[Any, Any]:
            """L3 长期偏好 + L4 工作记忆。

            请求会话内串行（同一会话不可并发）；两路各自 try/except，
            保持"单路失败独立降级"语义。
            """
            try:
                user_facts: Any = await self.mem0.search_facts(
                    user_id=user_id, query=query, limit=10
                )
            except Exception as exc:
                logger.warning("mem0_search_failed", error=str(exc))
                user_facts = exc
            try:
                working: Any = await self.mem0.search_facts(
                    user_id=user_id, query=query, category="working", limit=5
                )
            except Exception as exc:
                logger.warning("working_memory_load_failed", error=str(exc))
                working = exc
            return user_facts, working

        if session_id:
            checkpoint_task: Any = self._load_checkpoint_isolated(session_id)
        else:
            checkpoint_task = _no_checkpoint()

        sidecar = self._get_sidecar()
        if sidecar is not None:
            # P2-1: 副车道检索 — L3/L4 走独立通道（轻量模型改写 + 召回），
            # 不污染主对话 Prompt Cache 前缀
            sidecar_task = sidecar.retrieve(
                user_id=user_id, query=query, mem0=self.mem0
            )
            tasks = [checkpoint_task, sidecar_task]
        else:
            tasks = [checkpoint_task, _search_l3_l4()]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # L2: Checkpoint — 恢复会话状态
        checkpoint_result = results[0]
        if isinstance(checkpoint_result, BaseException):
            if session_id:
                logger.warning(
                    "checkpoint_load_failed",
                    session_id=session_id,
                    error=str(checkpoint_result),
                )
        else:
            ctx.checkpoint = checkpoint_result
            # 上次 run 中断检测 — 逐轮 checkpoint 写 running、run 收尾按
            # run_id 定向标 completed/failed；恢复侧读到 running 说明上次
            # run 未正常收尾。心跳未过期（非死 run）→ 断点续跑候选。
            if (
                isinstance(checkpoint_result, dict)
                and checkpoint_result.get(RUN_STATUS_FIELD) == RUN_STATUS_RUNNING
            ):
                ctx.interrupted_run = True
                logger.warning(
                    "checkpoint_interrupted_run_detected",
                    alert=True,
                    session_id=session_id,
                )
                if self._heartbeat_fresh(checkpoint_result):
                    ctx.resume_candidate = True
                    logger.info(
                        "checkpoint_resume_candidate",
                        session_id=session_id,
                        run_id=checkpoint_result.get("_run_id"),
                    )

        if sidecar is not None:
            recall = results[1]
            if isinstance(recall, BaseException):
                logger.warning(
                    "sidecar_recall_failed", user_id=str(user_id), error=str(recall)
                )
            else:
                ctx.user_facts = recall.get("user_facts", [])
                ctx.working_memory = recall.get("working_memory", [])
        else:
            # L3/L4 分支结果为 (user_facts|exc, working|exc) 元组（分支内
            # 串行查询，两路各自降级为异常占位）
            l3_l4 = results[1]
            user_facts, working = (
                l3_l4 if not isinstance(l3_l4, BaseException) else (l3_l4, l3_l4)
            )
            # L3: Mem0 长期偏好 — 有 query 时语义检索，无 query 时按时间排序
            # ORM 对象统一转为 dict（消费端均为 dict 式访问，见 _fact_to_dict）
            if isinstance(user_facts, BaseException):
                logger.warning("mem0_search_failed", error=str(user_facts))
            else:
                ctx.user_facts = [_fact_to_dict(f) for f in user_facts]
            # L4: 工作记忆 — 当前任务相关事实
            if isinstance(working, BaseException):
                logger.warning("working_memory_load_failed", error=str(working))
            else:
                ctx.working_memory = [_fact_to_dict(f) for f in working]

        logger.info(
            "memory_context_built",
            user_id=str(user_id),
            has_checkpoint=ctx.checkpoint is not None,
            user_facts_count=len(ctx.user_facts),
            working_memory_count=len(ctx.working_memory),
            has_query=query is not None,
        )
        return ctx

    async def save_session(
        self,
        user_id: uuid.UUID,
        session_id: str,
        agent_state: dict | None = None,
        summary: str | None = None,
    ) -> None:
        """对话结束后保存记忆。

        Args:
            user_id: 用户 ID
            session_id: 会话 ID
            agent_state: Agent Loop 的最终状态。**None = 调用方没有真实状态
                （chat 路径），跳过 checkpoint 写入** —— 此前 chat 每轮传
                {"iteration": 0, ...} 存根，把 Agent Loop 落下的真实状态
                覆写掉，L2 恢复形同虚设（B4）。
            summary: 对话摘要（可选，保存到 Mem0）
        """
        # L2: 保存 Checkpoint — 只有拿到真实状态才写
        if agent_state is not None:
            try:
                from app.core.tenant_context import session_tenant_id, system_scope
                from app.memory.checkpoint import (
                    RUN_STATUS_COMPLETED,
                    RUN_STATUS_FIELD,
                )

                iteration = agent_state.get("iteration", 0)
                # P0-1: 会话边界覆写为"已完成" — 此前每轮逐轮 checkpoint
                # 写入 running；正常收尾后覆写 completed，恢复侧读到
                # running 即判定上次 run 中断。不改写调用方原 dict。
                final_state = {
                    **agent_state,
                    RUN_STATUS_FIELD: RUN_STATUS_COMPLETED,
                }
                # B7: 混合恢复接线 — 快照记录 base_seq，加载时重放其后增量
                if self._tenant_id is None and await session_tenant_id(self.db) is None:
                    # 单租户 NULL 会话无 GUC，fail-closed 拒写；调用方显式
                    # 声明审计 '*' 作用域（B3 同款契约，不自动 fail-open）
                    async with system_scope(
                        self.db,
                        reason="memory_manager.single_tenant_checkpoint_save",
                    ):
                        await self.checkpoint.save_checkpoint_with_event_log(
                            session_id, final_state, iteration
                        )
                else:
                    await self.checkpoint.save_checkpoint_with_event_log(
                        session_id, final_state, iteration
                    )
            except Exception as e:
                logger.error(
                    "checkpoint_save_failed", session_id=session_id, error=str(e)
                )

        # L3: 保存对话摘要到 Mem0（跨会话记忆）
        if summary:
            try:
                await self.mem0.add_fact(
                    user_id=user_id,
                    fact_text=summary,
                    category="summary",
                    ttl_hours=168,  # 7 天过期
                )
            except Exception as e:
                logger.error("summary_save_failed", error=str(e))

        logger.info("session_memory_saved", session_id=session_id, user_id=str(user_id))

    async def cleanup_conversation_memory(
        self,
        user_id: uuid.UUID,
        session_id: str,
        conversation_id: uuid.UUID,
    ) -> dict[str, int]:
        """P1b: 删除会话时清理该会话产生的记忆（对标竞品「删除会话」）。

        清理范围（利用 P0-1 溯源 source_ref_id 反查）：
          - working/summary 类事实：source_ref_id ∈ 会话消息 ID → 停用
            （preference 是用户长期偏好，不随会话删除）；
          - L2 Checkpoint + EventLog：按 session_id 物理删除；
          - L1 Redis 热层：invalidate。
        各路独立降级：单路失败只记日志，不阻断其余清理。
        """
        stats = {"facts": 0, "checkpoints": 0, "events": 0}

        # working/summary 事实 — 按来源消息反查停用
        try:
            from app.repositories.conversation_repository import MessageRepository

            msgs = await MessageRepository(self.db).get_by_conversation(conversation_id)
            stats["facts"] = await self.mem0.deactivate_facts_by_source_refs(
                user_id, [m.id for m in msgs], categories=["working", "summary"]
            )
        except Exception as exc:
            logger.warning("conversation_facts_cleanup_failed", error=str(exc))

        # L2 Checkpoint
        try:
            await self.checkpoint.delete_checkpoint(session_id)
            stats["checkpoints"] = 1
        except Exception as exc:
            logger.warning("conversation_checkpoint_cleanup_failed", error=str(exc))

        # EventLog（混合恢复的事件重放源，一并清理）
        try:
            from app.memory.event_log import EventLogManager

            stats["events"] = await EventLogManager(self.db).delete_all(session_id)
        except Exception as exc:
            logger.warning("conversation_eventlog_cleanup_failed", error=str(exc))

        # L1 Redis 热层
        try:
            from app.memory.short_term_cache import short_term_cache

            await short_term_cache.invalidate(str(conversation_id))
        except Exception as exc:
            logger.warning("conversation_cache_cleanup_failed", error=str(exc))

        logger.info("conversation_memory_cleaned", session_id=session_id, **stats)
        return stats

    async def set_preference(
        self,
        user_id: uuid.UUID,
        key: str,
        value: str,
        fact_text: str | None = None,
    ):
        """设置用户偏好，并将变更同步写入 Graphiti 时序图谱。

        编排逻辑：
            1. 读取旧值（Mem0 当前事实）
            2. 写入新值（Mem0，内置冲突检测自动停用旧偏好）
            3. 变更事件写入 Graphiti 时间线（"什么时候变成了什么"，
               供偏好漂移分析回溯；Graphiti 失败不影响主流程）

        Args:
            user_id: 用户 ID
            key: 偏好键（如 "answer_style"）
            value: 新偏好值
            fact_text: 可选的自然语言描述（默认 "{key}: {value}"）

        Returns:
            新创建的 MemoryFact。
        """
        old_value = await self.mem0.get_preference(user_id, key)
        fact = await self.mem0.set_preference(
            user_id=user_id, key=key, value=value, fact_text=fact_text
        )

        # 同步到 Graphiti 时序图谱（best-effort，失败不阻断主流程）
        try:
            await self.graphiti.record_preference_change(
                user_id=user_id,
                key=key,
                old_value=old_value,
                new_value=value,
            )
        except Exception as e:
            logger.error(
                "preference_graphiti_sync_failed",
                user_id=str(user_id),
                key=key,
                error=str(e),
            )

        return fact

    async def extract_and_save_key_decisions(
        self,
        user_id: uuid.UUID,
        query: str,
        answer: str,
    ) -> str | None:
        """从本轮对话中提取关键决策，持久化到 working memory。

        防中间遗忘（lost in the middle）：关键决策不依赖模型从聊天记录中
        "找回"，而是显式维护在 working memory 的状态对象中。下一轮对话
        开始时，build_context 会自动注入到 prompt 的"当前任务上下文"段落。

        触发条件（启发式）：
            - 答案中包含确认性关键词（"确认"/"已选择"/"已设定"/"金额"/"日期"）
            - 或用户查询中包含决策性关键词（"选择"/"决定"/"确认"/"设定"）

        Args:
            user_id: 用户 ID
            query: 用户查询
            answer: AI 回答

        Returns:
            保存的关键决策文本（未提取到则返回 None）
        """
        # 启发式判断是否包含关键决策
        decision_keywords = [
            "确认",
            "已选择",
            "已设定",
            "已配置",
            "金额",
            "日期",
            "选择",
            "决定",
            "设定",
            "审批通过",
            "已批准",
        ]
        has_decision = any(kw in query or kw in answer for kw in decision_keywords)
        if not has_decision:
            return None

        # 用 LLM 提取关键决策
        try:
            llm = get_llm_provider()
        except Exception:
            return None

        prompt = (
            "从以下对话中提取关键决策或已确认的参数。\n"
            "只提取明确确认的信息（如选择的方案、确认的金额、设定的日期），不要推测。\n"
            "输出格式：一行简洁的决策描述（不超过100字）。\n"
            "如果没有明确决策，输出 NONE。\n\n"
            f"用户：{query[:200]}\n"
            f"助手：{answer[:300]}\n\n"
            "关键决策："
        )

        try:
            chunks: list[str] = []
            async for chunk in llm.chat(
                [{"role": "user", "content": prompt}],
                stream=True,
                max_tokens=100,
            ):
                if isinstance(chunk, str):
                    chunks.append(chunk)
            decision = "".join(chunks).strip()

            if not decision or decision.upper() == "NONE":
                return None

            # 持久化到 working memory（24h 过期）
            await self.mem0.add_fact(
                user_id=user_id,
                fact_text=f"关键决策：{decision}",
                category="working",
                ttl_hours=24,
            )
            logger.info(
                "key_decision_saved",
                user_id=str(user_id),
                decision=decision[:80],
            )
            return decision
        except Exception as exc:
            logger.warning("key_decision_extraction_failed", error=str(exc))
            return None

    async def extract_and_save_facts(
        self,
        user_id: uuid.UUID,
        messages: list[dict],
        message_ids: list[uuid.UUID] | None = None,
    ) -> list[str]:
        """从对话中提取值得记住的事实。

        P3-F: 优先使用 LLM 提取（更准确），失败时降级为关键词启发式。
        LLM 提取通过配置项 LLM_FACT_EXTRACTION_ENABLED 控制。

        Args:
            message_ids: P0-1 与 messages 一一对应的消息 ID，用于事实溯源。
                长度不足或缺省时，无来源的事实 source_type 落 NULL（不阻断）。
        """
        # P3-F: 尝试 LLM 提取
        try:
            from app.config import get_settings

            _settings = get_settings()
            if _settings.LLM_FACT_EXTRACTION_ENABLED:
                return await self._llm_extract_facts(user_id, messages, message_ids)
        except Exception as exc:
            logger.warning("llm_fact_extraction_skipped", error=str(exc))

        # 降级：关键词启发式提取
        return await self._keyword_extract_facts(user_id, messages, message_ids)

    async def _llm_extract_facts(
        self,
        user_id: uuid.UUID,
        messages: list[dict],
        message_ids: list[uuid.UUID] | None = None,
    ) -> list[str]:
        """P3-F: LLM 驱动的事实提取。

        增加重要性评分：LLM 输出格式包含 importance (1-5)，
        仅保留 importance >= _MIN_IMPORTANCE 的事实，避免低价值噪声入库。
        增加去重：写入前检查是否已有语义相似的活跃事实。
        """
        # 构建对话文本（最近 10 条消息）
        conversation = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')[:200]}"
            for m in messages[-10:]
        )
        if len(conversation) < 50:
            return []  # 对话太短不提取

        prompt = (
            "分析以下对话，提取值得长期记住的用户偏好和事实。\n"
            "只提取用户本人明确表达的偏好和事实，不要推测。\n"
            "负规则（以下一律不提取）：\n"
            '1. 寒暄/问候/礼貌用语（如"你好""谢谢""辛苦了"）— 不是记忆；\n'
            "2. 知识库检索结果、文档内容、工具返回结果 — 那是系统知识，不是用户信息；\n"
            "3. AI 回复中陈述的内容 — 只认用户消息里的话；\n"
            '4. 一次性的临时任务指令（如"帮我查X""帮我总结Y"）— 不是持久偏好。\n'
            "输出格式：每行一个事实，格式为 category|importance|content\n"
            "category 可选：preference（用户偏好）/ fact（事实信息）\n"
            "importance 为 1-5 的整数（5=非常重要，1=可有可无）\n"
            "如果没有值得提取的内容，输出 NONE。\n\n"
            f"对话内容：\n{conversation}\n\n"
            "提取结果："
        )

        try:
            llm = get_llm_provider()
            messages_for_llm: list = [{"role": "user", "content": prompt}]
            chunks: list[str] = []
            async for chunk in llm.chat(messages_for_llm, stream=True, max_tokens=300):
                if isinstance(chunk, str):
                    chunks.append(chunk)
            result_text = "".join(chunks).strip()

            if not result_text or result_text.upper() == "NONE":
                return []

            extracted: list[str] = []
            for line in result_text.split("\n"):
                line = line.strip()
                if "|" not in line:
                    continue

                parts = line.split("|", 2)
                # 兼容旧格式 category|content（无 importance 字段）
                if len(parts) == 2:
                    category, content = parts
                    importance = 3  # 默认中等重要性
                elif len(parts) == 3:
                    category, importance_str, content = parts
                    try:
                        importance = int(importance_str.strip())
                    except ValueError:
                        importance = 3
                else:
                    continue

                category = category.strip().lower()
                content = content.strip()

                # 重要性过滤：低于阈值的不入库
                if importance < _MIN_IMPORTANCE:
                    logger.debug(
                        "fact_skipped_low_importance",
                        content=content[:50],
                        importance=importance,
                    )
                    continue

                if category in ("preference", "fact") and content:
                    # 机制二：写入时增量整合 — 等价丢弃 / 冲突旧退场
                    written = await self._consolidated_add(
                        user_id,
                        content,
                        category,
                        source_type="message",
                        source_ref_id=self._source_ref(message_ids, messages),
                        raw_excerpt=self._source_excerpt(messages),
                    )
                    if written is None:
                        logger.debug("fact_skipped_consolidation", content=content[:50])
                        continue
                    extracted.append(content)

            if extracted:
                logger.info(
                    "facts_extracted_llm",
                    user_id=str(user_id),
                    count=len(extracted),
                )

            return extracted

        except Exception as exc:
            logger.warning("fact_extraction_llm_failed", error=str(exc))
            # 降级为关键词启发式
            return await self._keyword_extract_facts(user_id, messages, message_ids)

    async def _consolidated_add(
        self,
        user_id: uuid.UUID,
        fact_text: str,
        category: str,
        source_type: str | None = None,
        source_ref_id: uuid.UUID | None = None,
        raw_excerpt: str | None = None,
    ):
        """机制二：写入时增量整合 — 先裁决，后落盘，败者回填退场。

        流程（整理和写入在同一个步骤里完成）：
            1. 仲裁器检索 Top-K 相似旧记忆并裁决：
               - 等价 → 新记忆丢弃（旧胜新弃，去重）
               - 冲突 → 新记忆落盘，旧记忆标记 superseded（新胜旧退场）
               - 无关 → 正常落盘
            2. 仲裁器异常时降级为规则判重（_check_duplicate），fail-open
               不阻塞写入主流程。

        Returns:
            新落盘的 MemoryFact；被裁决丢弃时返回 None。
        """
        try:
            verdict = await self.arbiter.consolidate(user_id, fact_text, category)
        except Exception as exc:
            logger.warning("consolidation_failed_fallback_dedup", error=str(exc))
            if await self._check_duplicate(user_id, fact_text, category):
                return None
            return await self.mem0.add_fact(
                user_id=user_id,
                fact_text=fact_text,
                category=category,
                source_type=source_type,
                source_ref_id=source_ref_id,
                raw_excerpt=raw_excerpt,
            )

        if verdict.action == ACTION_DISCARD:
            return None

        new_fact = await self.mem0.add_fact(
            user_id=user_id,
            fact_text=fact_text,
            category=category,
            source_type=source_type,
            source_ref_id=source_ref_id,
            raw_excerpt=raw_excerpt,
            verdict_reason=verdict.reason or None,
        )
        if verdict.superseded_ids:
            await self.mem0.mark_superseded(verdict.superseded_ids, new_fact.id)
        return new_fact

    async def _check_duplicate(
        self,
        user_id: uuid.UUID,
        content: str,
        category: str,
        similarity_threshold: float = 0.85,
    ) -> bool:
        """检查是否已有语义相似的活跃事实（去重）。

        使用 Mem0 语义检索：如果已有事实与新内容相似度 >= threshold，
        则视为重复。

        Args:
            user_id: 用户 ID
            content: 新事实内容
            category: 事实类别
            similarity_threshold: 语义相似度阈值（高于此值视为重复）

        Returns:
            True 表示存在重复，False 表示无重复。
        """
        try:
            # 判重只认真实相似命中：关闭"无命中返回最新 N 条"兜底，
            # 否则用户已有任意同类别事实后新事实会永远被判重复；
            # 判重是内部检索，不写回访问统计
            existing = await self.mem0.search_facts(
                user_id=user_id,
                query=content,
                category=category,
                limit=3,
                similarity_threshold=similarity_threshold,
                fallback_to_latest=False,
                update_access_stats=False,
            )
            return len(existing) > 0
        except Exception as exc:
            logger.warning("dedup_check_failed", error=str(exc))
            return False  # 检查失败时不过滤，避免漏记

    async def _keyword_extract_facts(
        self,
        user_id: uuid.UUID,
        messages: list[dict],
        message_ids: list[uuid.UUID] | None = None,
    ) -> list[str]:
        """关键词启发式事实提取（降级策略）。"""
        extracted: list[str] = []

        for idx, msg in enumerate(messages):
            content = msg.get("content", "").lower()

            # 偏好检测：包含"我喜欢"/"请用"/"偏好"等
            for keyword in ["我喜欢", "我偏好", "请用", "请使用", "我希望"]:
                if keyword in content:
                    fact = content[
                        content.index(keyword) : content.index(keyword) + 100
                    ]
                    written = await self._consolidated_add(
                        user_id,
                        fact,
                        "preference",
                        source_type="message",
                        source_ref_id=self._msg_id(message_ids, idx),
                        raw_excerpt=self._msg_excerpt(msg),
                    )
                    if written is not None:
                        extracted.append(fact)
                    break

        if extracted:
            logger.info("facts_extracted", user_id=str(user_id), count=len(extracted))

        return extracted

    # ------------------------------------------------------------------
    # P0-1 溯源辅助：取消息来源
    # ------------------------------------------------------------------

    @staticmethod
    def _msg_id(message_ids: list[uuid.UUID] | None, idx: int) -> uuid.UUID | None:
        """返回第 idx 条消息对应的来源 ID；越界或缺省时返回 None。"""
        if not message_ids or idx >= len(message_ids):
            return None
        return message_ids[idx]

    @staticmethod
    def _msg_excerpt(msg: dict) -> str | None:
        """从单条消息生成原始摘录文本（截断 500 字符）。"""
        excerpt = str(msg.get("content", ""))
        return excerpt[:500] or None

    @staticmethod
    def _source_ref(
        message_ids: list[uuid.UUID] | None, messages: list[dict]
    ) -> uuid.UUID | None:
        """LLM 路径：整段对话提取的事实统一绑定到最近一条消息。"""
        if not message_ids or not messages:
            return None
        return message_ids[-1]

    @staticmethod
    def _source_excerpt(messages: list[dict]) -> str | None:
        """LLM 路径：摘录取最近一条消息内容。"""
        if not messages:
            return None
        return MemoryManager._msg_excerpt(messages[-1])

    async def update_working_memory(
        self,
        user_id: uuid.UUID,
        key: str,
        value: str,
        description: str | None = None,
    ) -> None:
        """更新工作记忆（当前任务相关的事实）。

        例如：用户正在处理报销单 BG2024001，记录下来供后续对话使用。
        """
        await self.mem0.add_fact(
            user_id=user_id,
            fact_text=description or f"{key}: {value}",
            category="working",
            fact_key=key,
            fact_value=value,
            ttl_hours=24,  # 工作记忆 24h 过期
        )

    async def clear_working_memory(self, user_id: uuid.UUID) -> int:
        """清除用户的工作记忆（任务完成后调用）。"""
        facts = await self.mem0.search_facts(
            user_id=user_id,
            category="working",
            limit=100,
        )
        count = 0
        for fact in facts:
            await self.mem0.deactivate_fact(fact.id)
            count += 1
        logger.info("working_memory_cleared", user_id=str(user_id), count=count)
        return count
