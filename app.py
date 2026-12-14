"""Streamlit UI (bonus). Run: streamlit run app.py"""
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agent import build_graph, new_turn, stream_events

st.set_page_config(page_title="Career Compass", page_icon="🧭")
st.title("🧭 Career Compass – Smart Research & Task Agent")


@st.cache_resource
def get_graph():
    return build_graph()


graph = get_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit-default"
with st.sidebar:
    st.header("Conversations")
    st.session_state.thread_id = st.text_input("Thread ID", st.session_state.thread_id)
    if st.button("➕ New conversation"):
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.rerun()
    st.caption("Same thread ID = same memory, even after restart.")

config = {"configurable": {"thread_id": st.session_state.thread_id}}


def stream_run(payload):
    box, text = st.empty(), ""
    with st.status("Thinking...", expanded=True) as status:
        for ev in stream_events(graph, payload, config):
            if ev["type"] == "token":
                text += ev["text"]
                box.markdown(text)
            elif ev["type"] == "tool":
                status.update(label=f"Running tool: {ev['name']}")
                st.write(f"🔧 `{ev['name']}` {ev['args']}")
        status.update(label="Done", state="complete")
    st.rerun()


# show saved history
state = graph.get_state(config)
for m in state.values.get("messages", []):
    if isinstance(m, HumanMessage):
        st.chat_message("user").write(m.content)
    elif isinstance(m, AIMessage):
        with st.chat_message("assistant"):
            for c in m.tool_calls or []:
                st.caption(f"🔧 used tool: {c['name']}")
            if m.content:
                st.write(m.content)

# pending approval?
pending = [i for t in state.tasks for i in t.interrupts]
if pending:
    req = pending[0].value
    st.warning(f"Approval needed: **{req['tool']}**  \n`{req['args']}`")
    c1, c2 = st.columns(2)
    if c1.button("✅ Approve"):
        stream_run(Command(resume=True))
    if c2.button("❌ Reject"):
        stream_run(Command(resume=False))
elif prompt := st.chat_input("Ask me anything about your career..."):
    st.chat_message("user").write(prompt)
    with st.chat_message("assistant"):
        stream_run(new_turn(prompt))
