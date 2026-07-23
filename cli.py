"""
Interactive command-line runner for the ticket booking agent.

Each "session" (one search -> clarify -> results -> pick -> book cycle) runs
on its own LangGraph thread so state doesn't leak between separate bookings.
Within a session, `interrupt()`/`Command(resume=...)` drives the multi-turn
back-and-forth (clarifying questions, "which option do you want?").
"""

from __future__ import annotations

import uuid

from langgraph.types import Command

from graph import build_graph

EXIT_WORDS = {"exit", "quit", "bye", "close", "end session"}
HELP_TEXT = (
    "I can help you search and book bus, train, or flight tickets.\n"
    "Just tell me things like: 'Flight from Delhi to Mumbai tomorrow, 2 passengers, budget 5000'.\n"
    "Commands: 'help', 'exit'/'quit'/'bye' to leave."
)


def _new_config() -> dict:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def run_session(app, first_message: str, history: list) -> list:
    """Runs one full booking cycle (possibly multi-turn) until it ends."""
    config = _new_config()
    graph_input = {"raw_input": first_message, "history": history}

    while True:
        result = app.invoke(graph_input, config=config)

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            prompt_text = payload.get("question") or payload.get("message")
            print(f"\nAgent: {prompt_text}\n")
            user_reply = input("You: ").strip()
            if user_reply.lower() in EXIT_WORDS:
                print("Agent: Okay, ending this session. Bye!")
                return history
            graph_input = Command(resume=user_reply)
            continue

        # graph reached END
        final_reply = result.get("final_reply") or result.get("off_topic_reply")
        print(f"\nAgent: {final_reply}\n")
        return result.get("history", history)


def main():
    print("=" * 70)
    print("Welcome to the Multi-Modal Ticket Booking Agent (bus / train / flight)")
    print(HELP_TEXT)
    print("=" * 70)

    app = build_graph()
    history: list = []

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

        history = run_session(app, user_msg, history)


if __name__ == "__main__":
    main()
