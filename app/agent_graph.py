"""agent 的状态图实现（最小版）。

与 run_agent 的差别不是"更简洁"，而是流程从 while 循环变成 节点 + 条件边：
状态可持久化 → 可中断、可恢复、可回放（F4 人工确认的前提）。
"""

import json
import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, StateGraph

from .llm import chat_round
from .schemas import AgentStep
from .tools import run_tool, tool_specs

MAX_STEPS = 6


class AgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    steps: Annotated[list[AgentStep], operator.add]
    rounds: Annotated[list[dict], operator.add]
    step_index: int


def llm_node(state: AgentState) -> dict:
    result = chat_round(state["messages"], tools=tool_specs())
    appended: list[dict] = []
    if result["tool_calls"]:
        appended.append(
            {
                "role": "assistant",
                "content": result["content"],
                "tool_calls": result["tool_calls"],
            }
        )
    return {
        "messages": appended,
        "rounds": [result],
        "step_index": state["step_index"] + 1,
    }


def tools_node(state: AgentState) -> dict:
    last = state["messages"][-1]
    new_messages: list[dict] = []
    steps: list[AgentStep] = []

    for call in last.get("tool_calls") or []:
        fn = call["function"]
        try:
            args = json.loads(fn["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}

        started = time.perf_counter()
        result = run_tool(fn["name"], args)
        tool_ms = int((time.perf_counter() - started) * 1000)

        new_messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
        steps.append(
            AgentStep(
                step=state["step_index"],
                type="tool",
                content="",
                tool=fn["name"],
                arguments=args,
                result=result,
                tool_ms=tool_ms,
            )
        )

    return {"messages": new_messages, "steps": steps}


def route(state: AgentState) -> str:
    if not state["rounds"][-1]["tool_calls"]:
        return "finish"
    if state["step_index"] >= MAX_STEPS:
        return "finish"
    return "tools"


def finish_node(state: AgentState) -> dict:
    last = state["rounds"][-1]
    return {
        "steps": [
            AgentStep(
                step=state["step_index"],
                type="answer",
                content=last["content"],
                llm_ms=last["latency_ms"],
            )
        ]
    }


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tools_node)
    graph.add_node("finish", finish_node)
    graph.set_entry_point("llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", "finish": "finish"})
    graph.add_edge("tools", "llm")
    graph.add_edge("finish", END)
    return graph.compile()


_APP = None


def run_agent_graph(messages: list[dict]) -> dict:
    global _APP
    if _APP is None:
        _APP = build_graph()

    started = time.perf_counter()
    final_state = _APP.invoke(
        {"messages": list(messages), "steps": [], "rounds": [], "step_index": 0}
    )

    rounds = final_state["rounds"]
    prompt_tokens = sum(r["prompt_tokens"] for r in rounds)
    completion_tokens = sum(r["completion_tokens"] for r in rounds)
    steps = final_state["steps"]

    return {
        "content": steps[-1].content if steps else "",
        "steps": steps,
        "stop_reason": "answer" if not rounds[-1]["tool_calls"] else "max_steps",
        "model": rounds[-1]["model"] if rounds else "",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_yuan": round(sum(r["cost_yuan"] for r in rounds), 6),
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "rounds": len(rounds),
    }