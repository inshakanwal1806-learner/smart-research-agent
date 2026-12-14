# 🧭 Career Compass – Smart Research and Task Agent (LangGraph)

A LangGraph agent for the **Career** domain. It researches job-market news, explains concepts,
does calculations, tells the date/time, manages notes, and analyses skill gaps for a target role.

## Features (mapped to the assignment)

| Requirement | Where |
|---|---|
| StateGraph (no prebuilt agents) | `agent.py` → `build_graph()` |
| Custom state + conditional edges | `AgentState`, `route_after_agent`, `route_after_tools` |
| Multi-tool sequences | agent ⇄ tools loop |
| Persistent memory (SQLite) | `SqliteSaver` in `get_checkpointer()` → `agent_memory.db` |
| Separate conversations | thread IDs (`--thread`, sidebar in Streamlit) |
| Approval before save/delete note | `approval_node` uses `interrupt()` |
| Tool failure handling + retry limits | `tools_node` (errors → messages), `MAX_FAILURES`, `MAX_STEPS`, `give_up_node` |
| Streaming + running tool shown | `stream_events()` |
| System message (personality + rules) | `SYSTEM_PROMPT` |
| **Bonus** summarise long chats | `summarize_node` |
| **Bonus** Streamlit UI | `app.py` |

### Tools
1. **Tavily Search** – latest news with source links
2. **Wikipedia** – background knowledge
3. **Calculator** – safe `ast` evaluator, no `eval()`
4. **Date & Time** – any time zone, also days left in month
5. **Notes Manager** – `save_note`, `list_notes`, `search_notes`, `delete_note` (SQLite)
6. **Custom: `skill_gap_analyzer`** – compares your skills with a target role

### Graph flow
```
START → summarize → agent ─┬─ no tool call ───────────► END
                           ├─ save/delete note → approval → tools ─┐
                           ├─ other tools ───────────► tools ──────┤
                           └─ too many steps ─► give_up ► END      │
                                      agent ◄── (ok) ──────────────┘
                                      give_up ◄─ (3 failures in a row)
```

## Setup
```bash
git clone <your-repo-url> && cd smart-research-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then add your GROQ_API_KEY and TAVILY_API_KEY
```
Free keys: https://console.groq.com and https://app.tavily.com

## Usage
**Terminal**
```bash
python main.py --thread insha
```
Commands: `/new` (new conversation), `/thread <id>` (switch), `/quit`.
Restart with the same `--thread` and the agent remembers everything.

**Streamlit**
```bash
streamlit run app.py
```

## Challenge scenario (single message)
> Search for the latest news in the field of artificial intelligence, explain the main concept using Wikipedia, calculate how many days are left until the end of this month, and save a summary to my notes.

Expected: `tavily_search` → `wikipedia_search` → `get_current_datetime` → `calculator` → (approval prompt) → `save_note`.

## Project structure
```
agent.py   graph, state, nodes, routing, streaming helper
tools.py   all 6 tools
main.py    CLI chat
app.py     Streamlit UI (bonus)
```
## Notes on behavior
- Chat memory is stored per thread ID. Notes are shared across all threads.
- After about 16 messages, older messages are replaced by a short summary
  (bonus feature), so the agent may recall very old details only approximately.
- Save and delete note actions always ask for approval (y/n) first.
