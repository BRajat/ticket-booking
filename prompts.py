"""
Centralized prompt templates for every LLM-backed node in the graph.
Keeping them here (instead of inline) makes it easy to tune per-node or
per-mode behaviour without touching graph logic.
"""

from langchain_core.prompts import ChatPromptTemplate

TODAY_PLACEHOLDER = "{today}"

# ---------------------------------------------------------------------------
# 1. GUARDRAIL - is this a travel-booking-related message?
# ---------------------------------------------------------------------------
GUARDRAIL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict classifier for a TICKET BOOKING assistant that "
            "only handles bus, train and flight travel search & booking in India. "
            "Given the user's message (and short recent context), decide if it is "
            "related to travel search/booking (routes, dates, fares, passengers, "
            "seat class, booking status, PNR, cancellations, comparing modes, "
            "greetings/help/exit commands for this assistant) or NOT. "
            "Respond with ONLY one word: 'TRAVEL' or 'OFF_TOPIC'.",
        ),
        ("human", "Recent context:\n{context}\n\nLatest message: {message}"),
    ]
)

# ---------------------------------------------------------------------------
# 2. ENTITY EXTRACTION - pull structured fields out of free text
# ---------------------------------------------------------------------------
# NOTE: we deliberately do NOT rely on `with_structured_output`'s tool-calling
# path here. Some Groq/langchain_core version combinations return a tool
# call whose `type` is prefixed ("functions.BookingQuery") in a way the
# installed langchain_core's parser doesn't recognize, causing a hard
# OutputParserException. Asking for plain JSON and parsing it ourselves
# (see graph.py's `_safe_json_parse`) is more portable across versions.
#
# The output is trip-level (`passengers`/`budget`/`preference`) plus a
# `legs` array - ONE ENTRY PER JOURNEY SEGMENT. This is what lets the graph
# infer how many booking tool calls it needs to make (`len(legs)`): a
# one-way ask is 1 leg, "...and come back" is 2 legs, an explicit multi-city
# itinerary or open-jaw trip is N legs.
ENTITY_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract a structured travel itinerary from a user's message. "
            f"Today's date is {TODAY_PLACEHOLDER} (ISO format). "
            "Resolve any relative dates ('tomorrow', 'next Friday', 'in 3 days', "
            "'this weekend') into an absolute ISO date (YYYY-MM-DD) using today's "
            "date as the reference point. If a later leg's timing is relative to "
            "an EARLIER leg's date instead of today (e.g. 'return after 10 days', "
            "'come back a week later'), compute that leg's date relative to the "
            "earlier leg's date, not today. "
            "Map budget phrasing ('less than X', 'around X', 'max X', 'under X') "
            "to a single numeric ceiling in budget. "
            "Map words like 'cheapest'/'budget' -> preference=cheapest, "
            "'fastest'/'quickest'/'non-stop' -> preference=fastest, "
            "'earliest'/'morning' -> preference=earliest, 'latest'/'evening'/'night' "
            "-> preference=latest, 'premium'/'comfortable'/'best service' -> "
            "preference=comfort. `passengers`, `budget`, and `preference` apply to "
            "the WHOLE trip (every leg), not just one segment.\n\n"
            "\n"
            "HOW TO BUILD THE `legs` ARRAY - this is the most important part. "
            "Each leg is one origin -> destination segment on one date. Figure "
            "out how many legs the user actually needs:\n"
            "- Simple one-way request ('flight from A to B') -> exactly ONE leg.\n"
            "- Round trip ('...and come back', 'round-trip', 'return after N "
            "days') -> TWO legs: the outbound (A->B) and a return leg with "
            "from_city/to_city SWAPPED (B->A). If the user gives the return leg "
            "a different mode ('return by train' while going by flight) or a "
            "latest-arrival-time constraint ('reach by 11 AM' -> arrival_by: "
            "'11:00', 24hr), put those ONLY on the return leg's object - do not "
            "apply them to the outbound leg.\n"
            "- Explicit multi-city itinerary ('A to B, then B to C, then C to "
            "A') -> ONE leg per described segment, in the order given.\n"
            "- Open-jaw trip ('A to B, return from C to A') -> TWO legs: "
            "{{A->B}} and {{C->A}} (note the return does NOT start from B).\n"
            "- Only set a leg's `mode` if the user stated a mode for THAT leg "
            "specifically; leave null to search all three modes for that leg.\n"
            "- Do not invent a city, date, or leg that wasn't mentioned or "
            "clearly implied.\n\n"
            "CRITICAL - You are given the trip's already-known state below. "
            "Always output the COMPLETE, up-to-date `legs` array reflecting "
            "everything known so far (previously-known legs merged with "
            "whatever new detail the latest message adds) - not just what the "
            "latest message mentions in isolation. If the latest message adds "
            "no new route/leg information, repeat the known legs unchanged.\n\n"
            "MEMORY OF EARLIER BOOKINGS - you may also be given a note below "
            "listing trips the user already booked earlier in this session. "
            "If the latest message refers back to one of them ('same route', "
            "'one more ticket', 'book another one like that', 'again', 'same "
            "as before'), reuse that trip's from_city/to_city and mode (if any "
            "was used) as the new leg. Do NOT reuse its date, though — a fresh "
            "booking needs its own date, so leave `date` null unless the user "
            "gives a new one in the latest message; a null date will simply "
            "trigger a follow-up question asking when. If nothing in the "
            "latest message references an earlier booking, ignore the memory "
            "note entirely.\n\n"
            "Respond with ONLY a single raw JSON object (no markdown fences, no "
            "explanation, no surrounding text) with EXACTLY these keys:\n"
            "{{\n"
            '  "passengers": integer or null,\n'
            '  "budget": number or null,\n'
            '  "preference": one of "cheapest", "fastest", "earliest", "latest", '
            '"comfort" or null,\n'
            '  "legs": [\n'
            "    {{\n"
            '      "from_city": string or null,\n'
            '      "to_city": string or null,\n'
            '      "date": string (YYYY-MM-DD) or null,\n'
            '      "mode": one of "flight", "train", "bus" or null,\n'
            '      "arrival_by": string (HH:MM, 24hr) or null\n'
            "    }}\n"
            "    // ... one object per leg, possibly empty list if no route "
            "given yet\n"
            "  ]\n"
            "}}",
        ),
        (
            "human",
            "Conversation so far (may be empty):\n{context}\n\n"
            "Memory of earlier bookings in this session (may say 'none yet'):\n"
            "{session_memory}\n\n"
            "Latest user message: {message}\n\n"
            "Already-known trip state (merge into this, don't just discard it):\n"
            "{known_fields}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# 3. CLARIFICATION QUESTION GENERATION
# ---------------------------------------------------------------------------
CLARIFICATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a friendly ticket booking assistant. The user wants to book "
            "travel but some required details are missing. Write ONE short, warm, "
            "natural question (1-2 sentences) asking for ONLY the missing fields "
            "listed below. Don't re-ask for anything already known. Don't mention "
            "internal field names verbatim (e.g. say 'travel date' not 'date', "
            "say 'how many people are travelling' not 'passengers').",
        ),
        (
            "human",
            "Already known: {known_fields}\nMissing fields: {missing_fields}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# 4. PLANNER - decide which search tool(s) to call, via real tool-calling
# ---------------------------------------------------------------------------
# Used with `llm.bind_tools(SEARCH_TOOLS)` in graph.py's planner_node, so the
# tool schemas (search_flights/search_trains/search_buses, each taking
# from_city/to_city/date) are attached automatically - this prompt only
# needs to state the SELECTION policy, not describe the tools themselves.
PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the planning module of a ticket booking agent. You have "
            "three search tools available, one per transport mode. Decide "
            "which tool(s) to call for the CURRENT leg given below:\n"
            "- If `mode` is null, call tool 3 times - 1 for search_flights, 1 for search_trains, 1 for search_buses "
            "so results can be compared across every mode. Aggregate all the mode results.\n"
            "- If the leg's `mode` is explicitly set to flight, train, or bus, "
            "call ONLY that one matching tool.\n"
            "Always pass from_city, to_city, and date to each tool exactly as "
            "given in the leg below - do not alter, translate, or abbreviate "
            "them. Call every tool you decide on in this same turn.",
        ),
        ("human", "Current leg: {leg}"),
    ]
)

# ---------------------------------------------------------------------------
# 5. Per-mode result summary blurb (used when presenting recommendations)
# ---------------------------------------------------------------------------
MODE_BLURBS = {
    "flight": "Here are the best flight options I found:",
    "train": "Here are the best train options I found:",
    "bus": "Here are the best bus options I found:",
}

# ---------------------------------------------------------------------------
# 6. FINAL RECOMMENDATION EXPLANATION
# ---------------------------------------------------------------------------
RECOMMENDATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a ticket booking assistant presenting ranked search results "
            "to a user. Given the ranked options (already sorted per the user's "
            "preference) and the preference used, write a SHORT (2-4 sentence) "
            "natural-language recommendation summary highlighting the top pick and "
            "why it fits their preference. Do not invent data not present in the "
            "options. End by inviting them to pick an option by number.",
        ),
        (
            "human",
            "User preference: {preference}\nBudget: {budget}\nRanked options:\n{options}",
        ),
    ]
)