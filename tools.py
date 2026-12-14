"""All tools for the Career Compass research & task agent."""
import ast
import calendar
import math
import operator
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import wikipedia
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_tavily import TavilySearch

load_dotenv()
DB_PATH = os.getenv("AGENT_DB", "agent_memory.db")

# ---------------------------------------------------------------- 1. Tavily
# Real-time web search; every result includes its source URL.
tavily_search = TavilySearch(max_results=3)

# ------------------------------------------------------------- 2. Wikipedia


@tool
def wikipedia_search(topic: str) -> str:
    """Get background knowledge about a concept, person or technology from Wikipedia.
    Use it to explain a main concept. Input: the topic name, e.g. 'Large language model'."""
    try:
        summary = wikipedia.summary(topic, sentences=5, auto_suggest=False)
        return f"Wikipedia summary for '{topic}':\n{summary}"
    except wikipedia.DisambiguationError as e:
        return f"'{topic}' is ambiguous. Retry with one of: {', '.join(e.options[:6])}"
    except wikipedia.PageError:
        hits = wikipedia.search(topic, results=3)
        raise ValueError(f"No exact page for '{topic}'. Similar titles: {hits}")


# ------------------------------------------------------------ 3. Calculator
# Safe evaluator built on the ast module: NO eval().
_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max,
    "log": math.log, "log10": math.log10, "sin": math.sin, "cos": math.cos,
    "tan": math.tan,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and not node.keywords):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("Unsupported expression. Use numbers, + - * / ** % //, "
                     "parentheses, and functions like sqrt(), round().")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression safely, e.g. '(31 - 14) * 2 + sqrt(16)'.
    For multi-step problems call it once per step or write the full expression."""
    tree = ast.parse(expression.strip(), mode="eval")
    return f"{expression} = {_eval(tree)}"


# ---------------------------------------------------------- 4. Date and time


@tool
def get_current_datetime(timezone: str = "Asia/Karachi") -> str:
    """Get the current date, time and weekday for any IANA time zone
    (e.g. 'Asia/Karachi', 'America/New_York', 'Europe/London').
    Also returns how many days remain until the end of the current month."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"Unknown time zone '{timezone}'. Use an IANA name like 'Asia/Karachi'.")
    last_day = calendar.monthrange(now.year, now.month)[1]
    return (f"Time zone: {timezone}\nDate: {now:%Y-%m-%d}\nDay: {now:%A}\n"
            f"Time: {now:%H:%M:%S}\nDays left until end of month: {last_day - now.day} "
            f"(month ends on {now.year}-{now.month:02d}-{last_day})")


# --------------------------------------------------------- 5. Notes manager
SENSITIVE_TOOLS = {"save_note", "delete_note"}  # need user approval


def _db():
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "title TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL)")
    return con


@tool
def save_note(title: str, content: str) -> str:
    """Save a note with a short title and the content. Requires user approval."""
    with closing(_db()) as con, con:
        cur = con.execute("INSERT INTO notes (title, content, created_at) VALUES (?, ?, ?)",
                          (title, content, datetime.now().isoformat(timespec="seconds")))
        return f"Note saved with id {cur.lastrowid}."


@tool
def list_notes() -> str:
    """List all saved notes (id, title, date)."""
    with closing(_db()) as con:
        rows = con.execute("SELECT id, title, created_at FROM notes ORDER BY id").fetchall()
    if not rows:
        return "No notes saved yet."
    return "\n".join(f"[{i}] {t} ({d})" for i, t, d in rows)


@tool
def search_notes(keyword: str) -> str:
    """Search saved notes by keyword in title or content and show full text."""
    like = f"%{keyword}%"
    with closing(_db()) as con:
        rows = con.execute("SELECT id, title, content FROM notes WHERE title LIKE ? "
                           "OR content LIKE ? ORDER BY id", (like, like)).fetchall()
    if not rows:
        return f"No notes match '{keyword}'."
    return "\n\n".join(f"[{i}] {t}\n{c}" for i, t, c in rows)


@tool
def delete_note(note_id: int) -> str:
    """Delete a note by its numeric id (use list_notes first to find it). Requires user approval."""
    with closing(_db()) as con, con:
        cur = con.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        if cur.rowcount == 0:
            raise ValueError(f"No note with id {note_id}. Call list_notes to see valid ids.")
        return f"Note {note_id} deleted."


# ------------------------------------------- 6. Custom tool (Career domain)
ROLE_SKILLS = {
    "data entry": ["typing speed and accuracy", "excel", "google sheets", "data cleaning",
                   "attention to detail", "time management", "english communication"],
    "data analyst": ["excel", "sql", "python", "pandas", "data visualization", "power bi",
                     "statistics", "communication"],
    "python developer": ["python", "oop", "git", "apis", "sql", "testing", "problem solving"],
    "ai engineer": ["python", "machine learning", "deep learning", "langchain", "langgraph",
                    "prompt engineering", "apis", "git", "sql"],
    "web developer": ["html", "css", "javascript", "react", "git", "responsive design", "apis"],
    "customer support": ["communication", "empathy", "crm tools", "problem solving",
                         "typing", "patience", "english communication"],
    "freelancer": ["a marketable skill", "portfolio", "client communication",
                   "time management", "fiverr or upwork profile", "pricing"],
}


@tool
def skill_gap_analyzer(target_role: str, current_skills: str) -> str:
    """Compare the user's skills with a target career role and report matched skills,
    missing skills and next steps. Roles: data entry, data analyst, python developer,
    ai engineer, web developer, customer support, freelancer.
    current_skills is a comma separated string, e.g. 'python, excel, sql'."""
    role = target_role.lower().strip()
    key = next((k for k in ROLE_SKILLS if k in role or role in k), None)
    if key is None:
        raise ValueError(f"Unknown role '{target_role}'. Available: {', '.join(ROLE_SKILLS)}")
    have = {s.strip().lower() for s in current_skills.split(",") if s.strip()}
    needed = ROLE_SKILLS[key]
    matched = [s for s in needed if any(h in s or s in h for h in have)]
    missing = [s for s in needed if s not in matched]
    score = round(100 * len(matched) / len(needed))
    steps = ", ".join(missing[:3]) if missing else "apply for jobs and polish your portfolio"
    return (f"Role: {key}\nReadiness: {score}%\nMatched: {', '.join(matched) or 'none'}\n"
            f"Missing: {', '.join(missing) or 'none'}\nNext steps: learn/practice {steps}.")


ALL_TOOLS = [tavily_search, wikipedia_search, calculator, get_current_datetime,
             save_note, list_notes, search_notes, delete_note, skill_gap_analyzer]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
