"""Agent Loop 规则级出口判定 — 决策循环的唯一权威。

历史背景：此前出口判定只写在外置 while 循环（_run_decision_loop_streaming）
里，LangGraph 图路径（_graph_think）曾另行覆盖 max_iterations，等价性靠
人肉维护。图路径已随单轨化移除，本模块现为纯循环唯一判定权威；
收敛为纯函数的约定保留：只读参数、返回布尔值，不直接修改 state ——
是否置位 ``_clarify_exit`` / ``_interrupt_exit``、是否 yield SSE 事件
由调用方决定。
"""

from __future__ import annotations

# P0: Clarify 出口 — 连续空检索 ≥ 阈值 → 关键信息缺失，请求澄清
CLARIFY_EMPTY_RETRIEVAL_THRESHOLD: int = 2
# P0: Interrupt 出口 — 同一决策连续重复 ≥ 阈值 → 无可行路径，中断
INTERRUPT_REPEATED_DECISION_THRESHOLD: int = 3
# P0: Interrupt 出口 — 重复工具结果指针命中 ≥ 阈值 → 原地兜圈，中断
INTERRUPT_DEDUP_HITS_THRESHOLD: int = 3


def clarify_exit_reached(empty_retrieval_count: int) -> bool:
    """连续空检索 ≥ 阈值 → 请求澄清（零 LLM 成本出口）。"""
    return empty_retrieval_count >= CLARIFY_EMPTY_RETRIEVAL_THRESHOLD


def repeated_decision_interrupt_reached(same_decision_count: int) -> bool:
    """同一决策连续重复 ≥ 阈值 → Agent 原地决策无进展，中断。"""
    return same_decision_count >= INTERRUPT_REPEATED_DECISION_THRESHOLD


def repeated_result_interrupt_reached(dedup_hits: int) -> bool:
    """重复工具结果指针连续命中 ≥ 阈值 → 原地兜圈，中断。"""
    return dedup_hits >= INTERRUPT_DEDUP_HITS_THRESHOLD


def max_iterations_exceeded(iteration: int, max_iterations: int) -> bool:
    """迭代数超过上限 → 软终止（走兜底生成，用户仍能拿到回答）。"""
    return iteration > max_iterations
