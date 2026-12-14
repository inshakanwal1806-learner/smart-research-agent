"""LangGraph workflow for the Career Compass agent (no prebuilt agents)."""
import os
import sqlite3
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (AIMessage, AIMessageChunk, HumanMessage,
                                     RemoveMessage, SystemMessage, ToolMessage)
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from tools import ALL_TOOLS, DB_PATH, SENSITIVE_TOOLS, TOOLS_BY_NAME

load_dotenv()

MAX_FAILURES = 3        # consecutive failed tool rounds before giving up
MAX_STEPS = 12          # max LLM calls per user message (prevents infinite loops)
SUMMARY_TRIGGER = 16    # summarize when history is longer than this
KEEP_LAST = 6           # recent messages kept verbatim after summarizing

SYSTEM_PROMPT = """You are Career Compass, a friendly and precise career research assistant \
for a computer science graduate. You help with job-market research, learning paths and task tracking.

Rules:
- Never guess the date or time: always call get_current_datetime.
- For news or anything recent, use tavily_search and always list the source URLs.
- For explaining a concept, use wikipedia_search.
- For any arithmetic, use calculator. Never calculate in your head.
- Use notes tools to save, list, search or delete notes. Save and delete need the user's approval, \
so just call the tool; the system will ask the user.
- If a tool says the user declined, accept it and do not retry.
- If a tool returns an error, fix your input and retry at most once, then explain the problem honestly.
- For multi-part requests, do the steps in order, calling several tools one after another.
- Be concise, honest about uncertainty, and never invent sources."""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    summary: str          # running summary of old messages
    declined: list        # tool_call ids the user rejected this round
    failures: int         # consecutive tool rounds with an error
    steps: int            # LLM calls used for the current user message


_model = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0)
plain_llm = _model                           # for summaries (no tools)
llm = _model.bind_tools(ALL_TOOLS)           # for the agent


# ------------------------------------------------------------------ nodes
def summarize_node(state: AgentState):
    """Bonus: compress long conversations into a summary."""
    msgs = state["messages"]
    if len(msgs) <= SUMMARY_TRIGGER:
        return {}
    cut = len(msgs) - KEEP_LAST
    while cut < len(msgs) and not isinstance(msgs[cut], HumanMessage):
        cut += 1                              # never split a tool-call/tool-result pair
    if cut == 0 or cut >= len(msgs):
        return {}
    old = msgs[:cut]
    transcript = "\n".join(f"{m.type}: {m.content}" for m in old if m.content)
    prompt = (f"Existing summary: {state.get('summary') or 'none'}\n\nNew conversation:\n"
              f"{transcript}\n\nWrite an updated summary in under 150 words. Keep facts, "
              "decisions and saved notes.")
    summary = plain_llm.invoke(prompt).content
    return {"summary": summary, "messages": [RemoveMessage(id=m.id) for m in old]}


def agent_node(state: AgentState):
    system = SYSTEM_PROMPT
    if state.get("summary"):
        system += f"\n\nSummary of the earlier conversation:\n{state['summary']}"
    response = None
    for _ in range(2):                         # retry once on a model/API error
        try:
            response = llm.invoke([SystemMessage(content=system)] + state["messages"])
            break
        except Exception as e:                 # noqa: BLE001
            err = e
    if response is None:
        response = AIMessage(content=f"Sorry, the language model failed: {err}")
    return {"messages": [response], "steps": state.get("steps", 0) + 1}


def approval_node(state: AgentState):
    """Human-in-the-loop: pause the graph until the user approves save/delete."""
    declined = []
    for call in state["messages"][-1].tool_calls:
        if call["name"] in SENSITIVE_TOOLS:
            approved = interrupt({"tool": call["name"], "args": call["args"]})
            if not approved:
                declined.append(call["id"])
    return {"declined": declined}


def tools_node(state: AgentState):
    """Run tool calls one by one; errors become messages the LLM can react to."""
    out, failed = [], 0
    for call in state["messages"][-1].tool_calls:
        if call["id"] in state.get("declined", []):
            out.append(ToolMessage(content="The user declined this action. Do not retry.",
                                   tool_call_id=call["id"], name=call["name"]))
            continue
        tool = TOOLS_BY_NAME.get(call["name"])
        try:
            if tool is None:
                raise ValueError(f"Unknown tool '{call['name']}'")
            out.append(tool.invoke(call))
        except Exception as e:                 # noqa: BLE001
            failed += 1
            out.append(ToolMessage(content=f"ERROR: {e}", status="error",
                                   tool_call_id=call["id"], name=call["name"]))
    failures = state.get("failures", 0) + 1 if failed else 0
    return {"messages": out, "failures": failures, "declined": []}


def give_up_node(state: AgentState):
    """Stop safely when retries/steps run out; keep history valid for next turn."""
    last = state["messages"][-1]
    new = [ToolMessage(content="Not executed: step limit reached.", tool_call_id=c["id"],
                       name=c["name"]) for c in (getattr(last, "tool_calls", None) or [])]
    new.append(AIMessage(content="I couldn't finish this because the tools kept failing or "
                                 "took too many steps. Please rephrase or try a smaller request."))
    return {"messages": new}


# ---------------------------------------------------------------- routing
def route_after_agent(state: AgentState):
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        return END
    if state.get("steps", 0) > MAX_STEPS:
        return "give_up"
    if any(c["name"] in SENSITIVE_TOOLS for c in last.tool_calls):
        return "approval"
    return "tools"


def route_after_tools(state: AgentState):
    if state.get("failures", 0) >= MAX_FAILURES or state.get("steps", 0) >= MAX_STEPS:
        return "give_up"
    return "agent"


# ------------------------------------------------------------------ graph
def get_checkpointer():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return SqliteSaver(conn)                   # memory survives restarts


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("summarize", summarize_node)
    g.add_node("agent", agent_node)
    g.add_node("approval", approval_node)
    g.add_node("tools", tools_node)
    g.add_node("give_up", give_up_node)

    g.add_edge(START, "summarize")
    g.add_edge("summarize", "agent")
    g.add_conditional_edges("agent", route_after_agent,
                            {"tools": "tools", "approval": "approval",
                             "give_up": "give_up", END: END})
    g.add_edge("approval", "tools")
    g.add_conditional_edges("tools", route_after_tools,
                            {"agent": "agent", "give_up": "give_up"})
    g.add_edge("give_up", END)
    return g.compile(checkpointer=checkpointer or get_checkpointer())


def new_turn(text: str) -> dict:
    """Input for one user message (resets the per-turn counters)."""
    return {"messages": [HumanMessage(content=text)], "steps": 0, "failures": 0, "declined": []}


def stream_events(graph, payload, config):
    """Yield token / tool / interrupt events so any UI can show progress."""
    for mode, chunk in graph.stream(payload, config, stream_mode=["messages", "updates"]):
        if mode == "messages":
            msg, meta = chunk
            if (meta.get("langgraph_node") == "agent" and isinstance(msg, AIMessageChunk)
                    and isinstance(msg.content, str) and msg.content):
                yield {"type": "token", "text": msg.content}
        else:
            if "__interrupt__" in chunk:
                for it in chunk["__interrupt__"]:
                    yield {"type": "interrupt", "value": it.value}
                continue
            for node, update in chunk.items():
                if node == "agent" and update:
                    for call in getattr(update["messages"][-1], "tool_calls", None) or []:
                        yield {"type": "tool", "name": call["name"], "args": call["args"]}
