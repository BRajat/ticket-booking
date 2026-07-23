"""
Tools used by the graph after intent has been resolved.

Real LangChain tools (bound to the LLM and invoked by the planner node):
  - search_flights / search_trains / search_buses  -> mock per-mode "API" call

Plain-python helpers (no LLM involved):
  - search_mode(mode, from_city, to_city, date)  -> list[SearchResult]
  - aggregate_results(...)        -> merge multiple modes' results (helper)
  - filter_by_budget(...) / filter_by_arrival_before(...)
  - sort_results(...)             -> min_price/min_duration/earliest/latest/comfort
  - recommend(...)                -> top-N after filter/sort
  - book_ticket(...)              -> mock external booking API -> PNR + confirmation
  - parse_selection(...)          -> regex-based "which option did they pick"
"""

from __future__ import annotations

import random
import string
import uuid
from datetime import date as date_cls
from typing import Dict, List

from langchain_core.tools import tool

from mock_data import get_mock_options
from schemas import BookingConfirmation, Preference, SearchResult, TravelMode


# ---------------------------------------------------------------------------
# SEARCH (mock "API" calls)
# ---------------------------------------------------------------------------
def search_mode(mode: TravelMode, from_city: str, to_city: str, date: str) -> List[SearchResult]:
    """Simulates hitting a per-mode search API. Backed by static mock data."""
    return get_mock_options(mode, from_city, to_city, date)


# --- Real LangChain tools -----------------------------------------------
# These are what the planner node actually binds to the LLM
# (`llm.bind_tools(SEARCH_TOOLS)`) so tool SELECTION is a genuine LLM
# tool-calling decision, per the spec ("planner: tool call - API search for
# one or more mode - tool call will LLM decision"). Each tool wraps
# `search_mode` for one transport mode.
@tool
def search_flights(from_city: str, to_city: str, date: str) -> List[dict]:
    """Search mock flight inventory for a given route and date. Returns a
    list of flight options (operator, times, price, class, rating, seats)."""
    return [r.model_dump(mode="json") for r in search_mode(TravelMode.FLIGHT, from_city, to_city, date)]


@tool
def search_trains(from_city: str, to_city: str, date: str) -> List[dict]:
    """Search mock train inventory for a given route and date. Returns a
    list of train options (operator, times, price, class, rating, seats)."""
    return [r.model_dump(mode="json") for r in search_mode(TravelMode.TRAIN, from_city, to_city, date)]


@tool
def search_buses(from_city: str, to_city: str, date: str) -> List[dict]:
    """Search mock bus inventory for a given route and date. Returns a
    list of bus options (operator, times, price, class, rating, seats)."""
    return [r.model_dump(mode="json") for r in search_mode(TravelMode.BUS, from_city, to_city, date)]


SEARCH_TOOLS = [search_flights, search_trains, search_buses]
SEARCH_TOOLS_BY_NAME = {t.name: t for t in SEARCH_TOOLS}
TOOL_NAME_TO_MODE = {
    "search_flights": TravelMode.FLIGHT.value,
    "search_trains": TravelMode.TRAIN.value,
    "search_buses": TravelMode.BUS.value,
}
MODE_TO_TOOL_NAME = {v: k for k, v in TOOL_NAME_TO_MODE.items()}


def aggregate_results(modes: List[TravelMode], from_city: str, to_city: str, date: str) -> Dict[str, List[SearchResult]]:
    """Call search_mode for each requested mode and aggregate into a dict.
    (Kept as a plain-python convenience helper; the planner node itself now
    goes through the SEARCH_TOOLS above so tool selection is a real
    LLM tool-calling decision rather than a hard-coded call to this.)"""
    results: Dict[str, List[SearchResult]] = {}
    for mode in modes:
        results[mode.value] = search_mode(mode, from_city, to_city, date)
    return results


# ---------------------------------------------------------------------------
# FILTER
# ---------------------------------------------------------------------------
def filter_by_budget(results: List[SearchResult], budget: float | None) -> List[SearchResult]:
    if not budget:
        return results
    filtered = [r for r in results if r.price <= budget]
    return filtered  # caller decides what to do if this is empty


def _time_to_minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def filter_by_arrival_before(results: List[SearchResult], arrival_by: str | None) -> List[SearchResult]:
    """
    Keep only options that arrive at or before `arrival_by` ('HH:MM', 24hr).
    Caller decides what to do if this comes back empty (e.g. fall back to
    the unfiltered list, per the user's own "book anything if none match"
    instruction).
    """
    if not arrival_by:
        return results
    try:
        limit = _time_to_minutes(arrival_by)
    except (ValueError, AttributeError):
        return results  # malformed constraint - don't filter anything out
    return [r for r in results if _time_to_minutes(r.arrival_time) <= limit]


# ---------------------------------------------------------------------------
# SORT / RANK  (the "python tools": min_price, min_duration, earliest, latest)
# ---------------------------------------------------------------------------
def sort_min_price(results: List[SearchResult]) -> List[SearchResult]:
    return sorted(results, key=lambda r: r.price)


def sort_min_duration(results: List[SearchResult]) -> List[SearchResult]:
    return sorted(results, key=lambda r: r.duration_minutes)


def sort_earliest(results: List[SearchResult]) -> List[SearchResult]:
    return sorted(results, key=lambda r: r.departure_time)


def sort_latest(results: List[SearchResult]) -> List[SearchResult]:
    return sorted(results, key=lambda r: r.departure_time, reverse=True)


def sort_comfort(results: List[SearchResult]) -> List[SearchResult]:
    return sorted(results, key=lambda r: r.rating, reverse=True)


_SORTERS = {
    Preference.CHEAPEST: sort_min_price,
    Preference.FASTEST: sort_min_duration,
    Preference.EARLIEST: sort_earliest,
    Preference.LATEST: sort_latest,
    Preference.COMFORT: sort_comfort,
}


def recommend(
    results: List[SearchResult],
    preference: Preference | None,
    budget: float | None,
    top_n: int = 5,
) -> List[SearchResult]:
    """
    Full pipeline: filter by budget (if given), sort by preference
    (default = cheapest if unspecified), return top_n.
    """
    working = filter_by_budget(results, budget)
    if not working:
        # No results within budget - fall back to full (unfiltered) list so
        # the caller can tell the user "nothing in budget, here's the cheapest"
        working = results

    sorter = _SORTERS.get(preference or Preference.CHEAPEST, sort_min_price)
    ranked = sorter(working)
    return ranked[:top_n]


# ---------------------------------------------------------------------------
# BOOKING (mock external API)
# ---------------------------------------------------------------------------
def _generate_pnr() -> str:
    letters = "".join(random.choices(string.ascii_uppercase, k=4))
    digits = "".join(random.choices(string.digits, k=4))
    return f"{letters}{digits}"


def book_ticket(option: SearchResult, passengers: int) -> BookingConfirmation:
    """Simulates calling an external booking API to confirm a ticket."""
    pnr = _generate_pnr()
    booking_number = f"BK-{uuid.uuid4().hex[:10].upper()}"
    booking_date = date_cls.today().isoformat()
    total_price = option.price * passengers

    return BookingConfirmation(
        pnr=pnr,
        booking_number=booking_number,
        booking_date=booking_date,
        option=option,
        passengers=passengers,
        total_price=total_price,
        status="CONFIRMED",
    )


# ---------------------------------------------------------------------------
# SELECTION PARSER (no LLM - regex/index based, per spec)
# ---------------------------------------------------------------------------
import re

_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5,
}


def parse_selection(user_text: str, num_options: int) -> int | None:
    """
    Parse which option (1-indexed) the user picked from a presented list.
    Returns None if no confident selection could be parsed.
    """
    text = user_text.strip().lower()

    # "option 2", "#2", "number 2"
    m = re.search(r"(?:option|number|#)\s*(\d+)", text)
    if m:
        idx = int(m.group(1))
        if 1 <= idx <= num_options:
            return idx

    # bare number: "2", "book 2", "2nd one"
    m = re.search(r"\b(\d+)\b", text)
    if m:
        idx = int(m.group(1))
        if 1 <= idx <= num_options:
            return idx

    # ordinal words: "first one", "book the third option"
    for word, idx in _ORDINAL_WORDS.items():
        if word in text and idx <= num_options:
            return idx

    return None