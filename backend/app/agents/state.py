"""Agent Loop 共享状态 — AgentState 的唯一权威定义。

此前 agents/base.py 与 rag/engine.py 各定义一份 AgentState 且字段漂移：
Agent 类型层（QA/Action/Workflow）拿不到 scratchpad / plan_steps 等富字段。
本模块收敛为单一定义，两处均从此导入（原位置保留再导出，既有引用零改动）。

设计约定：
- AgentState 是扁平 TypedDict（total=False），作为循环各阶段间的通信总线：
  think / action / reflect 不直接互相调用，全部通过读写同一个 state 协作；
- 模块保持零业务依赖（仅 app.llm.base 的 Message，其为纯类型叶子模块），
  避免引擎层与 Agent 层的循环导入。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from app.llm.base import Message

# 权限过滤器类型 — 接收候选文档列表，返回过滤后的列表。
# 由调用方注入（通常封装 PermissionService.filter_documents 对 dict 的适配）。
PermissionFilter = Callable[[list[dict[str, Any]]], Awaitable[list[dict[str, Any]]]]


class AgentState(TypedDict, total=False):
    """Agent Loop 状态 — 在循环各节点间传递。

    Attributes:
        query: 用户原始问题。
        user_id: 当前用户 ID。
        session_id: 会话 ID（用于记忆与缓存隔离，兼作 checkpoint session key）。
        messages: 累积的消息列表（system / user / assistant / tool）。
        retrieved_docs: 检索并重排后的文档列表。
        tool_results: MCP 工具调用结果列表。
        answer: 生成的最终答案。
        iteration: 当前迭代轮次。
        max_iterations: 最大迭代次数（防无限循环）。
        kb_ids: 可选，限定检索的知识库范围。
        memory_context: 记忆引擎提供的上下文。
    """

    query: str
    # P2-B: 查询重写后的查询文本（用于检索），None 表示未重写
    rewritten_query: str | None
    user_id: str
    session_id: str
    messages: list[Message]
    retrieved_docs: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    answer: str
    iteration: int
    max_iterations: int
    # 检索质量守卫重试计数 — 单次 run 的执行现场，随 state 生命周期存亡；
    # 不入用户级存储（否则新任务会继承旧任务的失败次数）
    retrieval_retry_count: int
    kb_ids: list[str] | None
    memory_context: str
    # 多租户预留 — 当前不实施隔离逻辑，仅预留字段供未来扩展。
    tenant_id: str | None
    # P3-E: Scratchpad 草稿本 — 累积每轮推理笔记，压缩时优先保留
    scratchpad: str
    # P4-E: 对话焦点传入引擎（来自 TopicTracker / DriftDetector）
    conversation_focus: dict[str, Any] | None
    # P4-E: 漂移检测结果（来自 DriftDetector）
    drift_info: dict[str, Any] | None
    # 请求级 ABAC 权限过滤器（callable，携带当前用户上下文）— 优先于
    # 引擎构造级 permission_filter；仅纯 Python answer() 路径使用。
    permission_filter: PermissionFilter | None
    # P0 wiki 层级：检索层级过滤 — series_id/path_prefix/parent_id/depth/
    # version_of。透传到 retriever.search，由 filter_builder 转为后端 filter。
    # None 表示不做层级过滤（向后兼容旧调用）。
    filters: dict[str, Any] | None
    # P0 密级下推：用户可见密级白名单（PermissionService.allowed_classifications
    # 产出）。透传到 _retrieve → retriever.search 做召回层过滤；
    # None 表示不下推（Final Gate DB 复检兜底）。
    allowed_classifications: list[str] | None
    # --- 循环出口/计数器字段 ---
    # P0: 规则级出口标记 — 决策循环触发 Clarify / Interrupt 时置位，
    # answer 据此跳过 LLM 生成直接产出固定文案。
    _clarify_exit: bool
    _interrupt_exit: bool
    # P1-3: 出口计数器（决策循环读写的执行现场，断点续跑时随 state 恢复）。
    _same_decision_count: int
    _empty_retrieval_count: int
    # P0-1: run 状态标记 — 逐轮 checkpoint 写 running，会话边界覆写 completed
    _run_status: str
    # P1-2: 副作用崩溃窗口检测结果 — 恢复时"有 intent 无 result"的工具列表
    _uncertain_tools: list[dict[str, Any]]
    # P1-9: 显式计划状态清单 — [{step_id, action, description, status}]
    # status: pending / done / skipped（app.agents.planner 常量）
    plan_steps: list[dict[str, Any]]
    # P1-9: 本会话已发生的重规划次数（上限由 PlanManager.max_replans 控制）
    replan_count: int
    # P1: 成功标准显式化 — 循环开始前由 PlanManager 产出（Goal State），
    # _reflect 对照其判定 Finish（而非仅看答案长度）。
    success_criteria: list[str]
    # P1: 成功标准满足度判定结果 — _reflect 对照 success_criteria 判定后写入。
    criteria_satisfied: bool
    # P1: 未满足的成功标准列表（LLM 判定后写入，供日志 / 评测观测）。
    unmet_criteria: list[str]
    # P2: 结构化观察记录 — 每轮 success/failure/anomaly/progress，
    # 由 _retrieve / _tool_call 写入，think 动态上下文与评测 span 复用。
    observations: list[dict[str, Any]]
    # P1: 约束注入通道输出（ConstraintChannel.fetch）— 确定性红线条款，
    # 由 _retrieve 与检索并行获取，generate 透传给 generator 红线段。
    constraint_context: list[dict[str, Any]]
    # P1: 注入约束的机器可执行定义（rule_id/severity/normalized/triggers），
    # 供 L2 post_verify / L3 tool_gate 消费（Phase 3 接入）。
    injected_constraints: list[dict[str, Any]]
