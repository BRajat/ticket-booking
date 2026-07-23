"""
LangGraph definition for the multi-modal (bus/train/flight) ticket booking
agent.

Two-phase design
-----------------
Phase 1 - INFER INTENT (runs once, up front):
  guardrail_node -> entity_extraction_node -> missing_fields_node
    -> (loop via clarification_node until complete)
    -> infer_leg_count_node

  `entity_extraction_node` turns the user's message(s) into a `BookingQuery`
  whose `legs` field is a list of one-way segments - a plain one-way ask
  produces 1 leg, "...and come back" produces 2, an explicit multi-city or
  open-jaw itinerary produces N. `infer_leg_count_node` is the explicit
  "how many booking tool calls do we need" step: it reads `len(query.legs)`
  and initializes `total_legs` / `leg_index` / `leg_bookings` - i.e. intent
  (including ticket count) is fully resolved BEFORE any search/booking
  happens.

Phase 2 - EXECUTE, once per inferred leg:
  planner_node -> search_node -> rank_node -> present_node -> selection_node
    -> booking_node -> after_booking_node
       -> more legs left?  -> loop back to planner_node
       -> otherwise        -> confirmation_node -> END

So a 2-leg round trip (flight there, train back with an arrival-time
constraint) runs Phase 2 exactly twice - once per leg - while Phase 1 (the
LLM calls that figure out intent/clarify/count legs) only runs once.

Human-in-the-loop pauses (clarification questions, "which option do you
want?") are implemented with LangGraph's `interrupt()` + a checkpointer, so
the same compiled graph naturally supports multi-turn conversations: each
user reply resumes exactly where the graph paused.
"""

from __future__ import annotations

import datetime
import json
import os
from dotenv import load_dotenv
load_dotenv()
import re
from typing import Dict, List, Optional, TypedDict

from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from prompts import (
    CLARIFICATION_PROMPT,
    ENTITY_EXTRACTION_PROMPT,
    GUARDRAIL_PROMPT,
    PLANNER_PROMPT,
    RECOMMENDATION_PROMPT,
)
from schemas import BookingQuery, Preference, SearchResult, TravelMode
from tools import aggregate_results, book_ticket, filter_by_arrival_before, parse_selection, recommend


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------
def get_llm(temperature: float = 0.0) -> ChatGroq:
    api_key = os.environ.get("GROQ_API_KEY")
    model = os.environ.get("MODEL_NAME", "llama-3.3-70b-versatile")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Export it before running the agent, "
            "e.g.: export GROQ_API_KEY=sk-..."
        )
    return ChatGroq(model=model, groq_api_key=api_key, temperature=temperature)


def _safe_json_parse(text: str) -> dict:
    """
    Strip markdown code fences (```json ... ```) if present and parse JSON.
    Returns {} on any failure so callers can fall back gracefully instead of
    crashing the whole graph on a malformed LLM response.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {}


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    history: List[Dict[str, str]]           # [{"role": "user"/"assistant", "content": ...}]
    raw_input: str                           # latest raw user message being processed
    is_travel: bool
    off_topic_reply: Optional[str]
    session_memory: str                      # note about trips already booked earlier in
                                              # this CLI run (see cli.py's _build_memory_note),
                                              # injected so "same route" / "one more ticket"
                                              # can be resolved without re-asking

    query: Dict                              # serialized BookingQuery: passengers/budget/preference/legs[]
    missing_fields: List[str]
    clarification_question: Optional[str]

    # --- Phase-1 output: the inferred plan ---
    total_legs: int
    itinerary_summary: Optional[str]

    # --- Phase-2 per-leg working state ---
    leg_index: int
    planned_modes: List[str]
    search_results: Dict[str, List[Dict]]
    ranked_results: List[Dict]
    arrival_constraint_note: Optional[str]
    recommendation_text: Optional[str]
    selected_option: Optional[Dict]
    booking: Optional[Dict]
    leg_bookings: List[Dict]

    final_reply: Optional[str]


def _context_str(history: List[Dict[str, str]], last_n: int = 6) -> str:
    if not history:
        return "(none yet)"
    snippet = history[-last_n:]
    return "\n".join(f"{h['role']}: {h['content']}" for h in snippet)


# ---------------------------------------------------------------------------
# NODE: Guardrail
# ---------------------------------------------------------------------------
_TRAVEL_KEYWORDS = re.compile(
    r"\b(flight|train|bus|book|ticket|travel|pnr|fare|price|from|to|depart|"
    r"arriv|passenger|seat|route|cancel|refund|reschedule|journey|trip)\b",
    re.IGNORECASE,
)


def guardrail_node(state: AgentState) -> AgentState:
    message = state["raw_input"]

    if _TRAVEL_KEYWORDS.search(message):
        return {**state, "is_travel": True}

    control_words = {"help", "?", "exit", "quit", "bye", "cancel", "close",
                      "end session", "history", "my bookings", "show my searches"}
    if message.strip().lower() in control_words:
        return {**state, "is_travel": True}

    llm = get_llm()
    chain = GUARDRAIL_PROMPT | llm
    result = chain.invoke(
        {"context": _context_str(state.get("history", [])), "message": message}
    )
    verdict = result.content.strip().upper()
    is_travel = "TRAVEL" in verdict and "OFF" not in verdict
    out = {**state, "is_travel": is_travel}
    if not is_travel:
        out["off_topic_reply"] = (
            "I can only help with searching and booking bus, train, or flight "
            "tickets. Could you tell me where you'd like to travel?"
        )
    return out


def route_after_guardrail(state: AgentState) -> str:
    return "entity_extraction_node" if state.get("is_travel") else "off_topic_node"


def off_topic_node(state: AgentState) -> AgentState:
    return {**state, "final_reply": state.get("off_topic_reply")}


# ---------------------------------------------------------------------------
# NODE: Entity extraction (produces the `legs` list -> trip intent)
# ---------------------------------------------------------------------------
def entity_extraction_node(state: AgentState) -> AgentState:
    llm = get_llm()
    chain = ENTITY_EXTRACTION_PROMPT | llm

    known = state.get("query", {})
    today = datetime.date.today().isoformat()

    raw = chain.invoke(
        {
            "today": today,
            "context": _context_str(state.get("history", [])),
            "session_memory": state.get("session_memory") or "(none yet)",
            "message": state["raw_input"],
            "known_fields": known or "(none yet)",
        }
    ).content

    data = _safe_json_parse(raw)
    try:
        extracted = BookingQuery(**data)
    except Exception:
        # malformed/partial JSON from the LLM -> treat as "nothing new
        # extracted" rather than crashing; missing_fields_node will just
        # re-ask for whatever is still missing.
        extracted = BookingQuery()

    existing = BookingQuery(**known) if known else BookingQuery()
    merged = existing.merge(extracted)
    return {**state, "query": merged.model_dump(mode="json")}


# ---------------------------------------------------------------------------
# NODE: Missing-field check (hard-coded against the pydantic schema)
# ---------------------------------------------------------------------------
def missing_fields_node(state: AgentState) -> AgentState:
    query = BookingQuery(**state["query"])
    return {**state, "missing_fields": query.missing_fields()}


def route_after_missing_check(state: AgentState) -> str:
    if state.get("missing_fields"):
        return "clarification_node"
    if "total_legs" not in state:
        # intent not inferred yet -> do that first, exactly once
        return "infer_leg_count_node"
    return "planner_node"


# ---------------------------------------------------------------------------
# NODE: Clarification (generate question, then pause for user input)
# ---------------------------------------------------------------------------
_LEG_FIELD_NAMES = {
    "from_city": "origin city",
    "to_city": "destination city",
    "date": "travel date",
}


def _friendly_missing_field(code: str) -> str:
    if code == "passengers":
        return "number of passengers"
    if code == "legs":
        return "where you'd like to travel (route and date)"
    m = re.match(r"leg(\d+)_(from_city|to_city|date)", code)
    if m:
        idx, field = m.groups()
        return f"{_LEG_FIELD_NAMES[field]} for leg {idx}"
    return code


def clarification_node(state: AgentState) -> AgentState:
    llm = get_llm(temperature=0.3)
    chain = CLARIFICATION_PROMPT | llm

    missing_readable = [_friendly_missing_field(f) for f in state["missing_fields"]]
    question = chain.invoke(
        {
            "known_fields": state.get("query", {}),
            "missing_fields": ", ".join(missing_readable),
        }
    ).content.strip()

    # Pause the graph here. Resuming with Command(resume=<user_text>) will
    # make `interrupt()` return that text, which we feed back in as the next
    # raw_input and loop back to entity extraction.
    user_reply = interrupt({"type": "clarification", "question": question})

    new_history = state.get("history", []) + [
        {"role": "assistant", "content": question},
        {"role": "user", "content": user_reply},
    ]
    return {
        **state,
        "clarification_question": question,
        "raw_input": user_reply,
        "history": new_history,
    }


# ---------------------------------------------------------------------------
# NODE: Infer leg/ticket count - the explicit "resolve intent" step.
# Runs exactly once, after the query is complete and BEFORE any search or
# booking tool call happens. Pure python: the count is just len(legs),
# since the LLM already resolved *what* those legs are during extraction.
# ---------------------------------------------------------------------------
def infer_leg_count_node(state: AgentState) -> AgentState:
    legs = state["query"].get("legs", [])
    total = len(legs)

    summary = None
    if total > 1:
        lines = []
        for i, leg in enumerate(legs, start=1):
            mode_txt = f" by {leg['mode']}" if leg.get("mode") else ""
            arrival_txt = f", arrive by {leg['arrival_by']} if possible" if leg.get("arrival_by") else ""
            lines.append(
                f"{i}. {leg['from_city']} -> {leg['to_city']} on {leg['date']}{mode_txt}{arrival_txt}"
            )
        summary = (
            f"Got it — this trip needs {total} separate bookings:\n" + "\n".join(lines)
        )

    return {
        **state,
        "total_legs": total,
        "leg_index": 0,
        "leg_bookings": [],
        "itinerary_summary": summary,
    }


# ---------------------------------------------------------------------------
# NODE: Planner - decide which mode(s) to search for the CURRENT leg
# ---------------------------------------------------------------------------
def planner_node(state: AgentState) -> AgentState:
    leg_index = state.get("leg_index", 0)
    leg = state["query"]["legs"][leg_index]

    if leg.get("mode"):
        modes = [leg["mode"]]
    else:
        llm = get_llm()
        chain = PLANNER_PROMPT | llm
        raw = chain.invoke({"query": leg}).content.strip().lower()
        modes = [m.strip() for m in raw.split(",") if m.strip() in ("flight", "train", "bus")]
        if not modes:
            modes = ["flight", "train", "bus"]

    return {**state, "planned_modes": modes}


# ---------------------------------------------------------------------------
# NODE: Search (python - mock API calls, aggregated) for the CURRENT leg
# ---------------------------------------------------------------------------
def search_node(state: AgentState) -> AgentState:
    leg = state["query"]["legs"][state.get("leg_index", 0)]
    modes = [TravelMode(m) for m in state["planned_modes"]]

    results = aggregate_results(
        modes=modes,
        from_city=leg["from_city"],
        to_city=leg["to_city"],
        date=leg["date"],
    )
    serialized = {
        mode: [r.model_dump(mode="json") for r in options]
        for mode, options in results.items()
    }
    return {**state, "search_results": serialized}


# ---------------------------------------------------------------------------
# NODE: Rank / filter / recommend (python) for the CURRENT leg
# ---------------------------------------------------------------------------
def rank_node(state: AgentState) -> AgentState:
    query = state["query"]
    leg = query["legs"][state.get("leg_index", 0)]
    preference = query.get("preference")
    preference_enum = Preference(preference) if preference and preference != "none" else None
    budget = query.get("budget")
    arrival_by = leg.get("arrival_by")

    all_results: List[SearchResult] = []
    for mode_results in state["search_results"].values():
        all_results.extend(SearchResult(**r) for r in mode_results)

    note = None
    candidates = all_results
    if arrival_by:
        constrained = filter_by_arrival_before(all_results, arrival_by)
        if constrained:
            candidates = constrained
        else:
            note = (
                f"No option arrives by {arrival_by}, so I'm showing all "
                f"available options instead."
            )

    top = recommend(candidates, preference_enum, budget, top_n=5)
    ranked = [r.model_dump(mode="json") for r in top]
    return {**state, "ranked_results": ranked, "arrival_constraint_note": note}


# ---------------------------------------------------------------------------
# NODE: Present recommendations for the CURRENT leg, then pause for the
# user's pick
# ---------------------------------------------------------------------------
def _format_options(options: List[Dict]) -> str:
    lines = []
    for i, o in enumerate(options, start=1):
        lines.append(
            f"{i}. [{o['mode'].upper()}] {o['operator']} | {o['from_city']} -> "
            f"{o['to_city']} on {o['date']} | Dep {o['departure_time']} - "
            f"Arr {o['arrival_time']} ({o['duration_minutes']} min) | "
            f"{o['class_type']} | Rs.{o['price']:.0f} | Rating {o['rating']}/5 | "
            f"{o['seats_available']} seats left"
        )
    return "\n".join(lines)


def present_node(state: AgentState) -> AgentState:
    options = state["ranked_results"]
    leg_index = state.get("leg_index", 0)
    total_legs = state.get("total_legs", 1)
    leg_label = f" for leg {leg_index + 1} of {total_legs}" if total_legs > 1 else ""

    if not options:
        summary = (
            f"I couldn't find any matching options{leg_label}. "
            "Would you like to try a different date or budget?"
        )
        user_reply = interrupt({"type": "no_results", "message": summary})
        new_history = state.get("history", []) + [
            {"role": "assistant", "content": summary},
            {"role": "user", "content": user_reply},
        ]
        return {**state, "raw_input": user_reply, "history": new_history, "final_reply": None}

    llm = get_llm(temperature=0.3)
    chain = RECOMMENDATION_PROMPT | llm
    blurb = chain.invoke(
        {
            "preference": state["query"].get("preference") or "cheapest (default)",
            "budget": state["query"].get("budget") or "no limit specified",
            "options": _format_options(options),
        }
    ).content.strip()

    itinerary_note = ""
    if leg_index == 0 and state.get("itinerary_summary"):
        itinerary_note = f"{state['itinerary_summary']}\n\n"

    constraint_note = f"{state['arrival_constraint_note']}\n\n" if state.get("arrival_constraint_note") else ""
    header = f"Options{leg_label}:\n\n" if leg_label else ""

    full_message = (
        f"{itinerary_note}{header}{constraint_note}{blurb}\n\n{_format_options(options)}\n\n"
        "Which option would you like to book? (reply with the number)"
    )

    user_reply = interrupt({"type": "selection", "message": full_message})
    new_history = state.get("history", []) + [
        {"role": "assistant", "content": full_message},
        {"role": "user", "content": user_reply},
    ]
    return {
        **state,
        "recommendation_text": full_message,
        "raw_input": user_reply,
        "history": new_history,
    }


# ---------------------------------------------------------------------------
# NODE: Selection parsing (regex - no LLM)
# ---------------------------------------------------------------------------
def selection_node(state: AgentState) -> AgentState:
    options = state["ranked_results"]
    idx = parse_selection(state["raw_input"], len(options))
    if idx is None:
        return {**state, "selected_option": None}
    return {**state, "selected_option": options[idx - 1]}


def route_after_selection(state: AgentState) -> str:
    return "booking_node" if state.get("selected_option") else "present_node"


# ---------------------------------------------------------------------------
# NODE: Booking (mock external API) for the CURRENT leg
# ---------------------------------------------------------------------------
def booking_node(state: AgentState) -> AgentState:
    option = SearchResult(**state["selected_option"])
    passengers = state["query"].get("passengers", 1) or 1
    confirmation = book_ticket(option, passengers)
    return {**state, "booking": confirmation.model_dump(mode="json")}


# ---------------------------------------------------------------------------
# NODE: Record the leg's booking, then decide: another leg, or done?
# ---------------------------------------------------------------------------
def after_booking_node(state: AgentState) -> AgentState:
    bookings = state.get("leg_bookings", []) + [state["booking"]]
    return {
        **state,
        "leg_bookings": bookings,
        "leg_index": state.get("leg_index", 0) + 1,
        # reset per-leg working state before the next leg (if any) reuses it
        "selected_option": None,
        "booking": None,
        "ranked_results": [],
        "arrival_constraint_note": None,
    }


def route_after_booking(state: AgentState) -> str:
    if state.get("leg_index", 0) < state.get("total_legs", 1):
        return "planner_node"
    return "confirmation_node"


# ---------------------------------------------------------------------------
# NODE: Confirmation (final formatted output - combines every leg's booking)
# ---------------------------------------------------------------------------
def _format_leg_confirmation(label: str, b: Dict) -> str:
    o = b["option"]
    prefix = f"{label}\n" if label else ""
    return (
        f"{prefix}"
        f"PNR: {b['pnr']}\n"
        f"Booking Number: {b['booking_number']}\n"
        f"Booking Date: {b['booking_date']}\n"
        f"{o['mode'].upper()} - {o['operator']} | {o['from_city']} -> {o['to_city']} "
        f"on {o['date']} | Dep {o['departure_time']} - Arr {o['arrival_time']}\n"
        f"Class: {o['class_type']} | Passengers: {b['passengers']} | "
        f"Total Price: Rs.{b['total_price']:.0f}\n"
        f"Status: {b['status']}"
    )


def confirmation_node(state: AgentState) -> AgentState:
    bookings = state.get("leg_bookings", [])

    if len(bookings) <= 1:
        b = bookings[0] if bookings else state.get("booking")
        msg = f"Booking confirmed!\n{_format_leg_confirmation('', b)}"
    else:
        parts = [_format_leg_confirmation(f"LEG {i + 1}", b) for i, b in enumerate(bookings)]
        msg = (
            f"All {len(bookings)} bookings for your trip are confirmed!\n\n"
            + "\n\n".join(parts)
        )

    return {**state, "final_reply": msg}


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("guardrail_node", guardrail_node)
    graph.add_node("off_topic_node", off_topic_node)
    graph.add_node("entity_extraction_node", entity_extraction_node)
    graph.add_node("missing_fields_node", missing_fields_node)
    graph.add_node("clarification_node", clarification_node)
    graph.add_node("infer_leg_count_node", infer_leg_count_node)
    graph.add_node("planner_node", planner_node)
    graph.add_node("search_node", search_node)
    graph.add_node("rank_node", rank_node)
    graph.add_node("present_node", present_node)
    graph.add_node("selection_node", selection_node)
    graph.add_node("booking_node", booking_node)
    graph.add_node("after_booking_node", after_booking_node)
    graph.add_node("confirmation_node", confirmation_node)

    graph.add_edge(START, "guardrail_node")
    graph.add_conditional_edges(
        "guardrail_node",
        route_after_guardrail,
        {"entity_extraction_node": "entity_extraction_node", "off_topic_node": "off_topic_node"},
    )
    graph.add_edge("off_topic_node", END)

    graph.add_edge("entity_extraction_node", "missing_fields_node")
    graph.add_conditional_edges(
        "missing_fields_node",
        route_after_missing_check,
        {
            "clarification_node": "clarification_node",
            "infer_leg_count_node": "infer_leg_count_node",
            "planner_node": "planner_node",
        },
    )
    # after the user answers a clarification question, re-extract entities
    graph.add_edge("clarification_node", "entity_extraction_node")

    # Phase 1 -> Phase 2 handoff: intent (incl. leg/ticket count) is fully
    # resolved by the time we reach planner_node.
    graph.add_edge("infer_leg_count_node", "planner_node")

    graph.add_edge("planner_node", "search_node")
    graph.add_edge("search_node", "rank_node")
    graph.add_edge("rank_node", "present_node")

    graph.add_conditional_edges(
        "present_node",
        lambda s: "selection_node" if s.get("ranked_results") else "entity_extraction_node",
        {"selection_node": "selection_node", "entity_extraction_node": "entity_extraction_node"},
    )
    graph.add_conditional_edges(
        "selection_node",
        route_after_selection,
        {"booking_node": "booking_node", "present_node": "present_node"},
    )
    graph.add_edge("booking_node", "after_booking_node")
    graph.add_conditional_edges(
        "after_booking_node",
        route_after_booking,
        {"planner_node": "planner_node", "confirmation_node": "confirmation_node"},
    )
    graph.add_edge("confirmation_node", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


if __name__=="__main__":
    graph = build_graph()
    print("Graph compiled successfully.")
    png_bytes = graph.get_graph().draw_mermaid_png()

    with open("graph_diagram.png", "wb") as f:
        f.write(png_bytes)