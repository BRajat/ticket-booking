"""
Interactive command-line runner for the ticket booking agent.

Each "session" (one search -> clarify -> results -> pick -> book cycle) runs
on its own LangGraph thread so state doesn't leak between separate bookings.
Within a session, `interrupt()`/`Command(resume=...)` drives the multi-turn
back-and-forth (clarifying questions, "which option do you want?").

Across sessions, a short SESSION MEMORY note (built from whatever got
booked) is threaded into the next session's initial state, so a follow-up
like "book 1 more ticket on the same route" can be resolved without the
user having to repeat the origin/destination/mode.
"""

from __future__ import annotations

import uuid
from typing import List, Optional, Tuple

from langgraph.types import Command

from graph import build_graph

EXIT_WORDS = {"exit", "quit", "bye", "close", "end session"}
HELP_TEXT = (
    "I can help you search and book bus, train, or flight tickets.\n"
    "Just tell me things like: 'Flight from Delhi to Mumbai tomorrow, 2 passengers, budget 5000'.\n"
    "Commands: 'help', 'exit'/'quit'/'bye' to leave."
)

MAX_MEMORY_NOTES = 3  # keep the last few completed bookings, most recent last


def _new_config() -> dict:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def _build_memory_note(result: dict) -> Optional[str]:
    """
    Summarize whatever got booked in this session (from the graph's final
    state) into a short, LLM-readable note. Returns None if nothing was
    actually booked (e.g. the session ended off-topic or was abandoned).
    """
    bookings = result.get("leg_bookings") or []
    if not bookings and result.get("booking"):
        bookings = [result["booking"]]
    if not bookings:
        return None

    lines = []
    for i, b in enumerate(bookings, start=1):
        o = b["option"]
        lines.append(
            f"  leg {i}: {o['from_city']} -> {o['to_city']} by {o['mode'].upper()} "
            f"({o['operator']}) on {o['date']}, {b['passengers']} passenger(s), "
            f"PNR {b['pnr']}"
        )
    return "Booked trip:\n" + "\n".join(lines)


def run_session(
    app, first_message: str, history: list, session_memory: str
) -> Tuple[list, Optional[str]]:
    """Runs one full booking cycle (possibly multi-turn) until it ends."""
    config = _new_config()
    graph_input = {
        "raw_input": first_message,
        "history": history,
        "session_memory": session_memory,
    }

    while True:
        result = app.invoke(graph_input, config=config)

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            prompt_text = payload.get("question") or payload.get("message")
            print(f"\nAgent: {prompt_text}\n")
            user_reply = input("You: ").strip()
            if user_reply.lower() in EXIT_WORDS:
                print("Agent: Okay, ending this session. Bye!")
                return history, None
            graph_input = Command(resume=user_reply)
            continue

        # graph reached END
        final_reply = result.get("final_reply") or result.get("off_topic_reply")
        print(f"\nAgent: {final_reply}\n")
        return result.get("history", history), _build_memory_note(result)


def _remember(notes: List[str], new_note: Optional[str]) -> List[str]:
    if not new_note:
        return notes
    updated = notes + [new_note]
    return updated[-MAX_MEMORY_NOTES:]


def main():
    print("=" * 70)
    print("Welcome to the Multi-Modal Ticket Booking Agent (bus / train / flight)")
    print(HELP_TEXT)
    print("=" * 70)

    app = build_graph()
    history: list = []
    memory_notes: List[str] = []

    while True:
        user_msg = input("\nYou: ").strip()
        if not user_msg:
            continue
        if user_msg.lower() in EXIT_WORDS:
            print("Agent: Thanks for using the ticket booking agent. Safe travels!")
            break
        if user_msg.lower() in {"help", "?"}:
            print(f"Agent: {HELP_TEXT}")
            continue

        session_memory = "\n\n".join(memory_notes) if memory_notes else "(none yet)"
        history, new_note = run_session(app, user_msg, history, session_memory)
        memory_notes = _remember(memory_notes, new_note)


if __name__ == "__main__":
    from graph import get_llm
    get_llm()
    main()