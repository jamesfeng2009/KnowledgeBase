"""
Checkpoint 会话状态管理 — 单一职责：持久化 Agent Loop 状态。

定位：多轮对话中断恢复、Agent Loop 状态持久化。
特点：基于 PostgreSQL 的版本化 Checkpoint，支持会话恢复与历史回溯。

P2-13: 里程碑字段 — 长任务按阶段存检查点（milestones 列表存于 agent_state
JSONB 内），失败重试时从最近已完成里程碑恢复，跳过已做阶段。

遵循单一职责：只管状态存取，不管业务逻辑。
"""

import json
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from types import ModuleType
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.utils.logger import get_logger

logger = get_logger(__name__)

#: P2-13: 里程碑列表在 agent_state 中的字段名
MILESTONES_FIELD = "milestones"

# ---------------------------------------------------------------------------
# 配置读取（延迟导入避免循环依赖；读失败用保守默认值）
# ---------------------------------------------------------------------------


def _checkpoint_stale_seconds() -> int:
    """run 心跳过期阈值（秒）— 超过视为死 run，允许其他 run 接管。"""
    try:
        from app.config import get_settings

        return int(get_settings().AGENT_LOOP_STALE_SECONDS)
    except Exception:
        return 600


def _checkpoint_version_retention() -> int:
    """每 session 保留的版本历史条数。"""
    try:
        from app.config import get_settings

        return max(1, int(get_settings().AGENT_CHECKPOINT_VERSION_RETENTION))
    except Exception:
        return 20


# ---------------------------------------------------------------------------
# run 状态标记 — 区分"进行中"与"已完成/失败"的 checkpoint
#
# 逐轮 checkpoint（engine._save_loop_checkpoint）每轮写入 running 并刷新
# run 心跳；engine 收尾 complete_run 按 run_id 定向标记 completed/failed。
# 恢复侧读到 running 且心跳未过期即判定上次 run 可断点续跑。
# ---------------------------------------------------------------------------
RUN_STATUS_FIELD = "_run_status"
RUN_STATUS_RUNNING = "running"
RUN_STATUS_COMPLETED = "completed"
RUN_STATUS_FAILED = "failed"

# ---------------------------------------------------------------------------
# run 归属与防腐蚀元数据字段（嵌入 agent_state JSONB，随快照存取）
# ---------------------------------------------------------------------------
#: 写入方 run 归属 — 条件 upsert 的并发防御依据（真实列 run_id 同步写入）
RUN_ID_FIELD = "_run_id"
#: run 心跳 — 每轮 checkpoint 刷新（真实列 run_heartbeat 同步写入）
HEARTBEAT_FIELD = "_run_heartbeat"
#: 序列化防腐蚀被剔除/降级的字段路径 — 持久化进 state 供恢复侧感知
DROPPED_FIELD = "_dropped_fields"
#: 混合恢复快照对应的 EventLog seq（恢复时从其后重放）
BASE_SEQ_FIELD = "_base_seq"

# ---------------------------------------------------------------------------
# Checkpoint 状态序列化防腐蚀 — save_checkpoint 入口统一过滤
#
# 背景：agent_state 若含 callable（如请求级 permission_filter）或连接句柄，
# json.dumps(default=str) 会将其静默序列化成 "<function ...>" 垃圾字符串，
# 恢复时以字符串形态腐化状态。此处递归清洗：
#   - JSON 标量（str/int/float/bool/None）原样保留；
#   - datetime / UUID / Decimal 确定性地字符串化（与原 default=str 一致）；
#   - dict / list / tuple / set 递归处理（dict 键统一转 str）；
#   - callable / module 直接剔除（记录 dropped 路径并告警）；
#   - 其余未知对象保底 str()（兼容 default=str 历史行为，记录告警）。
# ---------------------------------------------------------------------------

_JSON_SCALARS = (str, int, float, bool)
_STR_TYPES = (datetime, uuid.UUID, Decimal)


class _Drop:
    """私有哨兵 — 标记被剔除的值（与合法的 None 值区分）。"""


_DROP = _Drop()


def _sanitize_state_for_json(
    value: Any,
    path: str = "state",
    dropped: list[str] | None = None,
) -> Any:
    """递归清洗 agent_state，产出可安全 CAST 为 jsonb 的值。

    Args:
        value: 待清洗的值（任意嵌套结构）。
        path: 当前值在 state 中的路径（用于告警定位）。
        dropped: 收集被剔除/降级字段路径的列表（可为 None 表示不收集）。

    Returns:
        清洗后的值；被剔除时返回 ``_DROP`` 哨兵（由父层从容器中移除，
        根层传入的 agent_state 恒为 dict，不会以哨兵形态外泄）。
    """
    if value is None or isinstance(value, _JSON_SCALARS):
        return value
    if isinstance(value, _STR_TYPES):
        return str(value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            sub = _sanitize_state_for_json(v, f"{path}.{k}", dropped)
            if sub is not _DROP:
                cleaned[k if isinstance(k, str) else str(k)] = sub
        return cleaned
    if isinstance(value, (list, tuple, set)):
        cleaned_list: list[Any] = []
        for i, item in enumerate(value):
            sub = _sanitize_state_for_json(item, f"{path}[{i}]", dropped)
            if sub is not _DROP:
                cleaned_list.append(sub)
        return cleaned_list
    # callable / module — 剔除（反序列化后只是垃圾字符串，还会占通道）
    if callable(value) or isinstance(value, ModuleType):
        if dropped is not None:
            dropped.append(f"{path}({type(value).__name__})")
        return _DROP
    # 其余未知对象 — 保底字符串化（兼容原 default=str 行为），记录告警
    if dropped is not None:
        dropped.append(f"{path}~str({type(value).__name__})")
    return str(value)


def append_milestone_to_state(
    state: dict,
    name: str,
    detail: dict | None = None,
) -> list[dict]:
    """向 agent_state 追加一条里程碑记录（纯函数，原地修改并返回列表）。

    里程碑结构::

        {"seq": 1, "name": "parse", "detail": {...}, "timestamp": "..."}

    Args:
        state: Agent 状态字典（被原地修改）
        name: 里程碑名称（如阶段名 parse/index/graph）
        detail: 附加明细（如 {"status": "done", "duration_ms": 123}）

    Returns:
        更新后的里程碑列表
    """
    milestones = state.setdefault(MILESTONES_FIELD, [])
    entry = {
        "seq": len(milestones) + 1,
        "name": name,
        "detail": detail or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    milestones.append(entry)
    return milestones


class CheckpointManager:
    """Agent Loop Checkpoint 管理器 — 会话状态持久化。

    使用 PostgreSQL 存储 Agent Loop 的中间状态，
    支持多轮对话中断恢复和 Agent 迭代状态追踪。
    """

    def __init__(self, db: AsyncSession, tenant_id: uuid.UUID | None = None):
        self.db = db
        self._tenant_id = tenant_id

    async def _resolve_tenant_id(self) -> uuid.UUID | None:
        """写入行的租户归属：构造参数优先，其次会话 GUC（与 RLS 同源）。

        两者都拿不到时返回 None —— fail-closed RLS 会拒绝写入，
        不在这里静默兜底（单租户 NULL 会话由调用方显式走 '*' 审计作用域）。
        """
        if self._tenant_id is not None:
            return uuid.UUID(str(self._tenant_id))
        from app.core.tenant_context import session_tenant_id

        return await session_tenant_id(self.db)

    async def save_checkpoint(
        self,
        session_id: str,
        agent_state: dict,
        iteration: int = 0,
        run_id: str | None = None,
        base_seq: int = 0,
    ) -> bool:
        """保存 Agent Loop 的当前状态（条件 upsert + 版本历史追加）。

        并发防御：``ON CONFLICT ... DO UPDATE ... WHERE`` — 已有 checkpoint
        属于另一个**存活** run（run_id 不同且心跳未过期且状态 running）时
        拒写，防止两个并发 run 交叉覆盖彼此快照。

        版本历史：指针写成功后同事务向 ``agent_checkpoint_versions`` 追加
        一行（session 内 version 递增），并按保留策略裁剪超龄版本 —
        崩溃恢复不再只有"最近一轮"，可回溯任意历史版本。

        Args:
            session_id: 会话 ID（对应 Conversation ID）
            agent_state: Agent 的完整状态（messages, retrieved_docs, tool_results 等）
            iteration: 当前迭代次数
            run_id: 写入方 run ID（uuid 字符串，None 时行内 run_id 置 NULL）
            base_seq: 对应 EventLog seq（写入版本表，供混合恢复）

        Returns:
            True = 写入成功（含版本追加）；False = 被并发防御拒写。
        """
        # 防腐蚀：递归剔除 callable / module，字符串化简单类型，
        # 防止 default=str 把 permission_filter 等 callable 静默序列化成
        # 垃圾字符串腐化 checkpoint（详见 _sanitize_state_for_json 注释块）。
        dropped: list[str] = []
        safe_state = _sanitize_state_for_json(agent_state, "agent_state", dropped)
        if dropped:
            # 防腐蚀元数据持久化进 state — 恢复侧可感知"恢复后的 state
            # 不等于崩溃前的 state"（请求级对象需调用方重新注入），
            # 不再只有日志（静默丢失问题修复）。
            safe_state[DROPPED_FIELD] = dropped
            logger.warning(
                "checkpoint_state_fields_dropped",
                session_id=session_id,
                dropped=dropped[:10],
                dropped_total=len(dropped),
            )

        state_json = json.dumps(safe_state, ensure_ascii=False)
        tenant_id = await self._resolve_tenant_id()
        stale_seconds = _checkpoint_stale_seconds()
        status = agent_state.get(RUN_STATUS_FIELD) or RUN_STATUS_RUNNING

        # 条件 upsert：run_id 不匹配且心跳未过期且 running → 拒写。
        # run_id/run_heartbeat 为真实列（可索引、可观测、心跳 UPDATE 轻量）。
        result = await self.db.execute(
            text("""
                INSERT INTO agent_checkpoints
                    (session_id, agent_state, iteration, updated_at, tenant_id,
                     run_id, run_heartbeat)
                VALUES (:session_id, CAST(:state AS jsonb), :iteration, NOW(),
                        CAST(:tenant_id AS uuid),
                        CAST(:run_id AS uuid), NOW())
                ON CONFLICT (session_id)
                DO UPDATE SET
                    agent_state = CAST(:state AS jsonb),
                    iteration = :iteration,
                    updated_at = NOW(),
                    run_id = EXCLUDED.run_id,
                    run_heartbeat = NOW(),
                    tenant_id = COALESCE(
                        agent_checkpoints.tenant_id, EXCLUDED.tenant_id
                    )
                WHERE agent_checkpoints.run_id IS NULL
                   OR agent_checkpoints.run_id = EXCLUDED.run_id
                   OR agent_checkpoints.run_heartbeat IS NULL
                   OR agent_checkpoints.run_heartbeat < NOW()
                        - make_interval(secs => CAST(:stale AS double precision))
                   OR agent_checkpoints.agent_state->>'_run_status'
                        IS DISTINCT FROM 'running'
                RETURNING session_id
            """),
            {
                "session_id": session_id,
                "state": state_json,
                "iteration": iteration,
                "tenant_id": str(tenant_id) if tenant_id is not None else None,
                "run_id": run_id,
                "stale": stale_seconds,
            },
        )
        if result.first() is None:
            logger.warning(
                "checkpoint_clobber_rejected",
                alert=True,
                session_id=session_id,
                iteration=iteration,
                run_id=run_id,
            )
            return False
        await self.db.flush()

        # 版本历史追加（同事务）— session 内 version 递增。
        # 两步执行（先取 MAX 再 INSERT），避免 INSERT..SELECT 中同一参数
        # 出现在投影与过滤两处的 asyncpg 类型歧义；同会话并发写已被
        # 上方条件 upsert 串行化，UNIQUE(session_id, version) 兜底。
        _max_row = await self.db.execute(
            text(
                "SELECT COALESCE(MAX(version), 0) FROM agent_checkpoint_versions "
                "WHERE session_id = :session_id"
            ),
            {"session_id": session_id},
        )
        _next_version = int(_max_row.scalar() or 0) + 1
        # 排查关联 ID（engine 塞进 state 的内部元数据，字符串安全）—
        # 仅落版本历史表：trace_id → span 记录器 / Langfuse trace 瀑布，
        # message_id → 触发本次 run 的用户消息 / Celery task
        _trace_id = safe_state.get("_trace_id")
        _message_id = safe_state.get("_message_id")
        await self.db.execute(
            text("""
                INSERT INTO agent_checkpoint_versions
                    (session_id, version, run_id, agent_state, iteration,
                     status, base_seq, trace_id, message_id, created_at, tenant_id)
                VALUES (:session_id, :version, CAST(:run_id AS uuid),
                        CAST(:state AS jsonb), :iteration, :status,
                        :base_seq, :trace_id, :message_id,
                        NOW(), CAST(:tenant_id AS uuid))
                ON CONFLICT (session_id, version) DO NOTHING
            """),
            {
                "session_id": session_id,
                "version": _next_version,
                "state": state_json,
                "iteration": iteration,
                "tenant_id": str(tenant_id) if tenant_id is not None else None,
                "run_id": run_id,
                "status": status,
                "base_seq": base_seq,
                "trace_id": _trace_id,
                "message_id": _message_id,
            },
        )
        # 保留策略裁剪 — 每 session 只保留最近 N 版
        retention = _checkpoint_version_retention()
        await self.db.execute(
            text("""
                DELETE FROM agent_checkpoint_versions
                WHERE session_id = :session_id
                  AND version <= (
                      SELECT COALESCE(MAX(version), 0)
                      FROM agent_checkpoint_versions
                      WHERE session_id = :session_id
                  ) - :retention
            """),
            {"session_id": session_id, "retention": retention},
        )
        await self.db.flush()
        # P2-2: 快照大小观测 — 接入日志/监控看 p95，TOAST 压缩可能已把
        # 写放大压住；确认超标后再做引用化瘦身（测了再动，不过度设计）。
        logger.info(
            "checkpoint_saved",
            session_id=session_id,
            iteration=iteration,
            run_id=run_id,
            state_bytes=len(state_json.encode("utf-8")),
        )
        return True

    async def load_checkpoint(self, session_id: str) -> dict | None:
        """加载 Agent Loop 的历史状态（含 run 归属元数据）。

        Returns:
            agent_state 字典（注入 ``_run_id`` / ``_run_heartbeat`` 元数据），
            或 None（无历史记录）
        """
        result = await self.db.execute(
            text("""
                SELECT agent_state, iteration, run_id, run_heartbeat
                FROM agent_checkpoints
                WHERE session_id = :session_id
            """),
            {"session_id": session_id},
        )
        row = result.first()
        if row is None:
            return None

        state = row[0] if isinstance(row[0], dict) else json.loads(row[0])
        # run 归属元数据注入（供恢复侧判断 stale / 定向标记 completed）—
        # 行宽度防御：测试 Fake / 旧调用方可能只取两列
        if len(row) > 2 and row[2] is not None:
            state.setdefault(RUN_ID_FIELD, str(row[2]))
        if len(row) > 3 and row[3] is not None:
            state.setdefault(HEARTBEAT_FIELD, row[3].isoformat())
        logger.info(
            "checkpoint_loaded",
            session_id=session_id,
            iteration=row[1],
        )
        return state

    async def delete_checkpoint(self, session_id: str) -> None:
        """删除会话状态（会话结束时调用）— 指针与版本历史级联删除。"""
        await self.db.execute(
            text(
                "DELETE FROM agent_checkpoints WHERE session_id = :session_id"
            ),
            {"session_id": session_id},
        )
        await self.db.execute(
            text(
                "DELETE FROM agent_checkpoint_versions "
                "WHERE session_id = :session_id"
            ),
            {"session_id": session_id},
        )
        await self.db.flush()
        logger.info("checkpoint_deleted", session_id=session_id)

    # ------------------------------------------------------------------
    # run 收尾 — 按 run_id 定向标记状态（并发安全：只改自己的 run）
    # ------------------------------------------------------------------

    async def complete_run(
        self,
        session_id: str,
        run_id: str,
        status: str = RUN_STATUS_COMPLETED,
    ) -> bool:
        """按 run_id 定向标记 run 收尾状态（completed / failed）。

        此前 chat 路径 ``save_session(agent_state=None)`` 跳过 checkpoint
        写入而 engine 从不写 completed，导致 checkpoint 永远停留 running、
        每次新提问误报"上次未完成"。本方法由 engine 在 run 收尾（正常
        done / 异常 finally）调用，WHERE 限定 run_id — 并发下只标记自己
        的 run，不误伤其他存活 run。

        Returns:
            True = 标记成功；False = 无匹配行（run 已被接管/清理）。
        """
        result = await self.db.execute(
            text("""
                UPDATE agent_checkpoints
                SET agent_state = jsonb_set(
                        COALESCE(agent_state, '{}'::jsonb),
                        '{_run_status}',
                        to_jsonb(CAST(:status AS text)),
                        true
                    ),
                    run_heartbeat = NULL,
                    updated_at = NOW()
                WHERE session_id = :session_id
                  AND run_id = CAST(:run_id AS uuid)
                RETURNING session_id
            """),
            {"session_id": session_id, "run_id": run_id, "status": status},
        )
        marked = result.first() is not None
        if marked:
            # 版本历史中该 run 的行同步收尾
            await self.db.execute(
                text("""
                    UPDATE agent_checkpoint_versions
                    SET status = :status
                    WHERE session_id = :session_id
                      AND run_id = CAST(:run_id AS uuid)
                      AND status = :running
                """),
                {
                    "session_id": session_id,
                    "run_id": run_id,
                    "status": status,
                    "running": RUN_STATUS_RUNNING,
                },
            )
            await self.db.flush()
            logger.info(
                "checkpoint_run_completed",
                session_id=session_id,
                run_id=run_id,
                status=status,
            )
        return marked

    # ------------------------------------------------------------------
    # P2-7: 混合恢复 — Checkpoint + EventLog 对齐
    # ------------------------------------------------------------------

    async def save_checkpoint_with_event_log(
        self,
        session_id: str,
        agent_state: dict,
        iteration: int = 0,
        base_seq: int | None = None,
        run_id: str | None = None,
    ) -> bool:
        """保存 Checkpoint 并记录对应的 EventLog base_seq。

        混合恢复的核心契约：Checkpoint 保存状态快照，同时记录此快照对应的
        EventLog seq。恢复时加载 Checkpoint 后从 base_seq 之后重放事件，
        得到最新状态。

        **同事务契约（P1-1 固化 + 机械化断言）**：事件写入与快照写入必须
        共享同一 AsyncSession / 事务 —— 生产主路径（chat_service）的
        EventLogManager 与 engine 用的就是同一个 ``self.db``，同生共死，
        崩溃窗口内不存在"快照超前于事件"的错位。自动模式（base_seq=None）
        下本方法会**断言** EventLog 绑定的会话与 ``self.db`` 为同一对象，
        不一致抛 ``RuntimeError("event_log_session_mismatch")`` —— 把此前
        仅靠 docstring 约束的人为约定机械化。跨会话调用方（如 Celery 任务
        使用独立会话）必须**先提交事件、再取 seq、最后存快照**并显式传
        ``base_seq``。

        Args:
            session_id: 会话 ID。
            agent_state: Agent 完整状态。
            iteration: 当前迭代次数。
            base_seq: 对应的 EventLog seq（None 时自动取最新）。
            run_id: 写入方 run ID（透传给 save_checkpoint 做并发防御）。

        Returns:
            save_checkpoint 的写入结果（True 写入 / False 被并发拒写）。
        """
        # 取 base_seq（自动模式：读取 EventLog 最新 seq）
        if base_seq is None:
            from app.memory.event_log import (
                EventLogManager,
                get_current_event_log,
            )

            # 同事务契约机械化：自动取值只在"事件与快照同会话"时安全。
            # 检查两条线索：(a) contextvar 激活的请求级 manager（trace_node
            # 实际写事件的对象）若绑定其他会话 → 抛错；(b) 兜底构造的
            # manager 恒为 self.db（自洽）。此前仅 docstring 约束靠 review
            # 守护，现升级为硬断言，倒逼跨会话调用方显式传 base_seq。
            _active = get_current_event_log()
            if (
                _active is not None
                and getattr(_active, "db", None) is not self.db
            ):
                raise RuntimeError(
                    "event_log_session_mismatch: active EventLogManager is "
                    "bound to a DIFFERENT AsyncSession; save_checkpoint_with_"
                    "event_log auto mode requires the same session — "
                    "cross-session callers must pass base_seq explicitly."
                )
            event_log = EventLogManager(self.db)
            try:
                base_seq = await event_log.get_last_seq(session_id)
            except Exception as exc:
                logger.warning(
                    "checkpoint.event_log_base_seq_error",
                    session_id=session_id,
                    error=str(exc),
                )
                base_seq = 0

        # 在 agent_state 中嵌入 _base_seq 元数据（恢复时读取）
        # 不污染业务字段，用下划线前缀标记内部元数据
        state_with_meta = dict(agent_state)
        state_with_meta[BASE_SEQ_FIELD] = base_seq

        saved = await self.save_checkpoint(
            session_id, state_with_meta, iteration, run_id=run_id, base_seq=base_seq
        )
        logger.info(
            "checkpoint_saved_with_event_log",
            session_id=session_id,
            iteration=iteration,
            base_seq=base_seq,
            run_id=run_id,
            saved=saved,
        )
        return saved

    async def load_checkpoint_with_event_log(
        self,
        session_id: str,
        replay_events: bool = True,
    ) -> dict | None:
        """加载 Checkpoint 并可选重放后续 EventLog 事件，得到最新状态。

        混合恢复入口：先加载 Checkpoint（含 _base_seq 元数据），若
        ``replay_events=True`` 则从 _base_seq 之后重放事件流，得到
        Checkpoint 之后的所有增量变化。

        Args:
            session_id: 会话 ID。
            replay_events: 是否重放 _base_seq 之后的事件（默认 True）。
                False 时仅返回 Checkpoint 快照状态（含 _base_seq）。

        Returns:
            重放后的最新状态；无 Checkpoint 时返回 None。
        """
        state = await self.load_checkpoint(session_id)
        if state is None:
            return None

        if not replay_events:
            return state

        base_seq = state.pop(BASE_SEQ_FIELD, 0)
        if not isinstance(base_seq, int) or base_seq < 0:
            base_seq = 0

        # 无 EventLog 可重放时直接返回 Checkpoint 状态
        try:
            from app.memory.event_log import EventLogManager

            event_log = EventLogManager(self.db)
            last_seq = await event_log.get_last_seq(session_id)
            if last_seq < base_seq:
                # P1-1: 方向性防御 — 快照声称包含到 base_seq，但事件流实际
                # 只到 last_seq（快照超前）。正常情况下不可能（同事务契约）；
                # 出现即说明跨会话错序或数据损坏。降级为从 last_seq 重放
                # （宁多重放不可漏事件），并告警暴露给运维。
                logger.warning(
                    "checkpoint.base_seq_ahead_of_event_log",
                    alert=True,
                    session_id=session_id,
                    base_seq=base_seq,
                    last_seq=last_seq,
                )
                base_seq = last_seq
            # P1-2: 副作用崩溃窗口检测 — "有 intent 无 result"的工具标记为
            # 结果不确定（at-most-once 语义），写入恢复状态供上层策略消费。
            uncertain = await event_log.detect_uncertain_tools(
                session_id, after_seq=base_seq
            )
            if uncertain:
                state["_uncertain_tools"] = uncertain
                logger.warning(
                    "checkpoint.uncertain_tools_detected",
                    alert=True,
                    session_id=session_id,
                    count=len(uncertain),
                    tools=[u.get("tool") for u in uncertain],
                )
            if last_seq <= base_seq:
                # 无新增事件，直接返回 Checkpoint 状态
                return state
            return await event_log.replay(session_id, state, after_seq=base_seq)
        except Exception as exc:
            logger.warning(
                "checkpoint.event_log_replay_error",
                session_id=session_id,
                base_seq=base_seq,
                error=str(exc),
            )
            return state

    # ------------------------------------------------------------------
    # P2-13: 长任务里程碑 checkpoint
    # ------------------------------------------------------------------

    async def save_milestone(
        self,
        session_id: str,
        name: str,
        detail: dict | None = None,
        state_extra: dict | None = None,
    ) -> None:
        """记录一个里程碑 — 加载现有状态 → 追加里程碑 → 保存。

        Args:
            session_id: 会话/任务 ID（Celery 任务建议用 "task:{task_id}" 前缀）
            name: 里程碑名称（阶段名）
            detail: 里程碑明细（status/duration_ms 等）
            state_extra: 需要一并合并进 agent_state 的顶层字段（可选）
        """
        state = await self.load_checkpoint(session_id) or {}
        append_milestone_to_state(state, name, detail)
        if state_extra:
            state.update(state_extra)
        await self.save_checkpoint(
            session_id, state, iteration=int(state.get("iteration", 0))
        )
        logger.info(
            "milestone_saved",
            session_id=session_id,
            milestone=name,
        )

    async def get_milestones(self, session_id: str) -> list[dict]:
        """获取全部里程碑列表（按追加顺序）。"""
        state = await self.load_checkpoint(session_id)
        if not state:
            return []
        milestones = state.get(MILESTONES_FIELD, [])
        return list(milestones) if isinstance(milestones, list) else []

    async def get_completed_milestone_names(self, session_id: str) -> set[str]:
        """获取状态为 done 的里程碑名集合 — 断点恢复时跳过这些阶段。"""
        return {
            m.get("name", "")
            for m in await self.get_milestones(session_id)
            if m.get("detail", {}).get("status") == "done"
        }

    async def get_latest_milestone(self, session_id: str) -> dict | None:
        """获取最近一条里程碑（无则 None）。"""
        milestones = await self.get_milestones(session_id)
        return milestones[-1] if milestones else None

    async def list_active_sessions(
        self, user_id: uuid.UUID, limit: int = 20
    ) -> list[dict]:
        """列出用户的活动会话（有 Checkpoint 的）。"""
        result = await self.db.execute(
            text("""
                SELECT ac.session_id, ac.iteration, ac.updated_at,
                       c.title, c.agent_type
                FROM agent_checkpoints ac
                JOIN conversations c ON CAST(c.id AS TEXT) = ac.session_id
                WHERE c.user_id = CAST(:user_id AS UUID)
                  AND c.deleted_at IS NULL
                ORDER BY ac.updated_at DESC
                LIMIT :limit
            """),
            {"user_id": str(user_id), "limit": limit},
        )
        return [
            {
                "session_id": row[0],
                "iteration": row[1],
                "updated_at": row[2],
                "title": row[3],
                "agent_type": row[4],
            }
            for row in result
        ]
