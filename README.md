# Multi-Modal Ticket Booking Agent (Bus / Train / Flight)

A LangGraph agent, powered by `ChatGroq` (via `langchain_groq`), that takes a
natural-language travel request, resolves the FULL trip intent first
(including how many separate tickets it actually needs to book), then
clarifies missing details, searches mock bus/train/flight inventory, ranks
results by user preference, and books each ticket with a generated PNR.

## Files

| File | Purpose |
|---|---|
| `schemas.py` | Pydantic schemas: `TripLeg` (one segment), `BookingQuery` (trip-level: passengers/budget/preference + a `legs` list), `SearchResult`, `BookingConfirmation`. |
| `mock_data.py` | Static mock inventory (8 flights, 7 trains, 6 buses) — no randomization logic, per spec. |
| `prompts.py` | One `ChatPromptTemplate` per LLM node (guardrail, entity extraction, clarification, planner, recommendation). |
| `tools.py` | Pure-Python tools: mock search "API", `filter_by_budget`, `filter_by_arrival_before`, sorters (`min_price`/`min_duration`/`earliest`/`latest`/`comfort`), `recommend()`, mock `book_ticket()`, and the regex-based `parse_selection()`. |
| `graph.py` | The LangGraph `StateGraph` wiring every node together. |
| `cli.py` | Interactive terminal client that drives the graph. |

## Two-phase design

**Phase 1 — infer intent (runs once, up front).** The user's message(s) are
turned into a `BookingQuery` whose `legs` field is a list of one-way
segments: a plain one-way ask produces 1 leg, "...and come back" produces 2,
an explicit multi-city or open-jaw itinerary produces N. Once every leg has
its required fields (route + date) and `passengers` is known,
`infer_leg_count_node` reads `len(query.legs)` — this is the explicit "how
many booking tool calls do we need" step, and it happens **before** any
search or booking tool runs.

**Phase 2 — execute, once per inferred leg.** `planner_node -> search_node
-> rank_node -> present_node -> selection_node -> booking_node ->
after_booking_node` runs once per leg; `after_booking_node` checks whether
more legs remain and either loops back to `planner_node` for the next one or
moves on to `confirmation_node`.

```
START
  -> guardrail_node             (regex fast-path + LLM fallback: travel-related?)
     -> off_topic_node -> END
     -> entity_extraction_node  (LLM -> JSON -> BookingQuery, incl. `legs[]`)
        -> missing_fields_node  (python: diff against the pydantic schema)
           -> clarification_node (LLM writes the question) --interrupt()--> entity_extraction_node
           -> infer_leg_count_node   <-- PHASE 1 -> PHASE 2 handoff, runs once
              -> planner_node         (LLM: which mode(s) for THIS leg)   <---+
                 -> search_node       (python: mock API call, aggregated)     |
                 -> rank_node         (python: filter/sort, honor arrival_by) |
                 -> present_node      (LLM writes recommendation)             |
                    --interrupt()--> selection_node                          |
                    -> selection_node (regex: "2" / "option 2" / "2nd one")   |
                       -> booking_node (mock external API -> PNR)             |
                          -> after_booking_node (record this leg's booking)   |
                             -> more legs left? --------------------------- --+
                             -> otherwise -> confirmation_node -> END
```

Multi-turn back-and-forth (clarifying questions, "which option do you want?")
is implemented with LangGraph's `interrupt()` + `MemorySaver` checkpointer —
each user reply resumes the graph exactly where it paused via
`Command(resume=user_text)`.

## Setup

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your-groq-api-key"
# optional, defaults to llama-3.3-70b-versatile
export GROQ_MODEL="llama-3.3-70b-versatile"
python cli.py
```

## Example: multi-leg trip with a different mode/time constraint per leg

```
You: I want to book a flight from Mumbai to Nagpur for tomorrow. I plan to
return after 10 days. I want to return by train and reach by 11 AM. If a
train that arrives by 11 AM is not available, please book any other train
ticket for my return without time constraint.
```

Walking through the two phases:

1. **Phase 1 (entity extraction)** turns this into ONE `BookingQuery` with
   `legs = [ {Mumbai->Nagpur, date=tomorrow, mode=flight}, {Nagpur->Mumbai,
   date=tomorrow+10, mode=train, arrival_by="11:00"} ]` — note the return
   leg's date is computed relative to the *outbound* date, not today, and
   the mode/arrival constraint are attached only to that leg.
2. `infer_leg_count_node` sees `len(legs) == 2` and sets `total_legs = 2`,
   surfacing that count with a short itinerary summary before showing the
   first leg's options: *"Got it — this trip needs 2 separate bookings: 1)
   Mumbai -> Nagpur ... 2) Nagpur -> Mumbai ... arrive by 11:00 if
   possible"*.
3. **Phase 2** runs once for the flight leg (Mumbai -> Nagpur) and, after
   `after_booking_node` sees 1 leg is booked out of 2, loops back to
   `planner_node` for the train leg (Nagpur -> Mumbai).
4. On the return leg, `rank_node` applies the arrival-time constraint via
   `tools.filter_by_arrival_before`. If nothing arrives by 11 AM, it **falls
   back to the full unfiltered list** (exactly the "book anything if none
   match" instruction) and `present_node` says so explicitly before showing
   options.
5. `confirmation_node` combines both legs' PNRs into one final message
   ("All 2 bookings for your trip are confirmed! LEG 1 ... LEG 2 ...").

This generalizes past round trips too — an explicit 3-city itinerary ("A to
B, then B to C, then C to A") or an open-jaw trip ("A to B, return from C to
A") both just produce a longer `legs` list, and Phase 2 loops that many
times without any code changes.

## Example: simple one-way booking

```
You: Flight from Mumbai to Delhi next week, 2 passengers, budget 5000

Agent: <recommendation blurb>
1. [FLIGHT] SpiceJet | Mumbai -> Delhi on 2026-07-30 | Dep 12:00 - Arr 14:20 (140 min) | Economy | Rs.3100 | Rating 3.8/5 | 31 seats left
2. [FLIGHT] IndiGo | Mumbai -> Delhi on 2026-07-30 | Dep 06:00 - Arr 08:10 (130 min) | Economy | Rs.3499 | Rating 4.2/5 | 23 seats left
...
Which option would you like to book? (reply with the number)

You: book the second one

Agent: Booking confirmed!
PNR: KXQP4821
Booking Number: BK-3F9A2E1C7B
Booking Date: 2026-07-23
FLIGHT - IndiGo | Mumbai -> Delhi on 2026-07-30 | Dep 06:00 - Arr 08:10
Class: Economy | Passengers: 2 | Total Price: Rs.6998
Status: CONFIRMED
```

```
You: I want to go from Delhi to Mumbai

Agent: Great! When would you like to travel, and how many passengers?

You: Next Friday, 2 people, budget 5000
Agent: <results + selection prompt>
```

## Cross-session memory ("book 1 more ticket on the same route")

Each top-level message in `cli.py` starts a fresh LangGraph thread (so one
booking's in-progress state doesn't bleed into an unrelated one), which
means the graph itself has no memory of a *previous, already-completed*
booking. To handle follow-ups like:

```
You: Book me a flight from Mumbai to Nagpur tomorrow, 1 passenger
...booked...
You: Book 1 more ticket on the same route
```

`cli.py` builds a short **session memory note** from the graph's final
state after each completed booking (`_build_memory_note()` in `cli.py`,
reading `leg_bookings` — the actual confirmed options, not just what was
asked for) and passes it into the *next* session's initial state as
`session_memory`. It keeps the last `MAX_MEMORY_NOTES` (3) bookings, most
recent last.

`entity_extraction_node` includes that note in the extraction prompt with
explicit instructions: if the latest message references an earlier booking
("same route", "one more ticket", "again", "same as before"), reuse that
trip's `from_city`/`to_city`/`mode` — but deliberately **not** its date,
since a new booking needs its own date; if none is given, `date` stays null
and the normal clarification flow asks for it. If the message doesn't
reference anything from memory, the note is ignored entirely.

This lives at the CLI layer rather than inside `graph.py`'s `AgentState` so
it stays a plain conversational nudge (visible to the LLM as text, like
`history`) rather than a structured field the pipeline silently trusts —
the agent still has to re-derive `from_city`/`to_city` through the same
extraction step every other request goes through.

## Design notes / known simplifications

- **Leg/ticket count is inferred, not hardcoded**: earlier versions of this
  code had a fixed `round_trip: bool` + `return_date`/`return_mode` shape
  that only ever supported exactly 0 or 1 return leg. The schema now uses
  `BookingQuery.legs: List[TripLeg]`, built entirely by the extraction LLM
  from the user's message, and `infer_leg_count_node` reads `len(legs)` as
  an explicit step before Phase 2 starts — this is what lets `after_booking_node`
  loop for however many legs the trip actually needs (1, 2, or more) instead
  of a single special-cased "is there a return leg" check.
- **Entity extraction uses plain JSON parsing, not tool-calling structured
  output**: some `langchain_groq` / `langchain_core` version combinations
  fail with `OutputParserException: Unknown tool type: 'functions.BookingQuery'`
  because Groq's tool-call response has a `type` field the installed parser
  doesn't recognize. `entity_extraction_node` asks the LLM for raw JSON (the
  schema is spelled out in the system prompt) and parses it itself via
  `_safe_json_parse()`, with a safe fallback to an empty `BookingQuery` on
  malformed output — more portable across library versions and won't crash
  the graph on a bad LLM response.
- **Mock data, not randomization**: each mode has a fixed template list
  (5–10 records); `date`/`from`/`to` are stamped onto the templates at query
  time, as requested in the spec.
- **Required-field contract**: `TripLeg.REQUIRED_FIELDS = ["from_city",
  "to_city", "date"]` plus trip-level `passengers` is the single source of
  truth the clarification node checks against.
- **Selection parsing is LLM-free**, per spec: `tools.parse_selection()`
  uses regex (`option 2`, `#2`, bare `2`, `second one`, etc.).
- **Legs are re-inferred as a whole on every extraction call**: the prompt
  instructs the LLM to output the complete, up-to-date `legs` array each
  time (merging previously-known legs with new details itself), rather than
  incremental per-field patches — this keeps the merge logic simple but
  means correctness depends on the LLM actually following that instruction;
  worth spot-checking on multi-turn clarification flows.
- **Guardrail** uses a cheap regex pre-filter for obvious travel keywords
  before falling back to an LLM call, to save latency/cost on clear-cut
  cases.

## Testing without a Groq key

This sandbox has no network access, so the graph couldn't be executed live
here. Every file was checked with `python -m py_compile` for syntax
correctness and manually traced node-by-node against the required flow;
run `python cli.py` with a real `GROQ_API_KEY` to exercise it end-to-end.