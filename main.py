"""Command-line chat. Usage: python main.py --thread insha"""
import argparse
import uuid

from langgraph.types import Command

from agent import build_graph, new_turn, stream_events


def run(graph, payload, config):
    """Stream one run; return pending approval requests (if any)."""
    pending = []
    for ev in stream_events(graph, payload, config):
        if ev["type"] == "token":
            print(ev["text"], end="", flush=True)
        elif ev["type"] == "tool":
            print(f"\n🔧 Running tool: {ev['name']}  {ev['args']}\n", flush=True)
        else:
            pending.append(ev["value"])
    print()
    return pending


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thread", default="default", help="conversation / thread id")
    thread = ap.parse_args().thread
    graph = build_graph()
    print("Career Compass ready. Commands: /thread <id>, /new, /quit")
    while True:
        print(f"\n[thread: {thread}]")
        text = input("You: ").strip()
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/new":
            thread = str(uuid.uuid4())[:8]
            continue
        if text.startswith("/thread "):
            thread = text.split(maxsplit=1)[1]
            continue
        config = {"configurable": {"thread_id": thread}}
        payload = new_turn(text)
        print("Agent: ", end="")
        while True:
            pending = run(graph, payload, config)
            if not pending:
                break
            req = pending[0]
            print(f"⚠️  Approval needed -> {req['tool']}  {req['args']}")
            ok = input("Allow this? (y/n): ").strip().lower() in ("y", "yes")
            payload = Command(resume=ok)


if __name__ == "__main__":
    main()
