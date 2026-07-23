"""
Pydantic schemas used across the ticket booking agent.

These define:
- TripLeg: one origin->destination segment (the unit of "one booking tool call")
- BookingQuery: the canonical trip-level schema (passengers/budget/preference
  shared across the trip, plus a `legs` list - one-way = 1 leg, round-trip =
  2 legs, multi-city = N legs)
- SearchResult / BookingConfirmation: search & booking output shapes
"""

from __future__ import annotations

from enum import Enum
from typing import ClassVar, List, Optional

from pydantic import BaseModel, Field


class TravelMode(str, Enum):
    FLIGHT = "flight"
    TRAIN = "train"
    BUS = "bus"


class Preference(str, Enum):
    CHEAPEST = "cheapest"
    FASTEST = "fastest"          # shortest duration
    EARLIEST = "earliest"        # earliest departure
    LATEST = "latest"            # latest departure
    COMFORT = "comfort"          # highest rating / premium
    NONE = "none"


class TripLeg(BaseModel):
    """
    One origin -> destination segment. This is the unit of work the graph
    loops over: exactly one search->rank->present->select->book cycle (i.e.
    one booking tool call) happens per TripLeg.
    """

    from_city: Optional[str] = Field(None, description="Origin city for this leg")
    to_city: Optional[str] = Field(None, description="Destination city for this leg")
    date: Optional[str] = Field(None, description="Travel date for this leg, ISO YYYY-MM-DD")
    mode: Optional[TravelMode] = Field(
        None, description="flight / train / bus for this leg. None = search all modes."
    )
    arrival_by: Optional[str] = Field(
        None, description="Optional latest-arrival-time constraint for this leg, 24hr 'HH:MM'."
    )

    REQUIRED_FIELDS: ClassVar[List[str]] = ["from_city", "to_city", "date"]

    def missing_fields(self) -> List[str]:
        return [f for f in self.REQUIRED_FIELDS if not getattr(self, f)]


class BookingQuery(BaseModel):
    """
    The canonical schema of everything we need before we can search/book.
    `passengers` is required; `budget`/`preference` are optional and apply
    to every leg. `legs` holds one entry per journey segment - the graph
    infers how many booking tool calls it needs to make from `len(legs)`:
      - a simple one-way request -> 1 leg
      - "...and come back" / round trip -> 2 legs
      - an explicit multi-city itinerary ("A to B, then B to C, then C to A")
        or an open-jaw trip ("A to B, return from C to A") -> N legs
    """

    passengers: Optional[int] = Field(None, description="Number of passengers (whole trip)")
    budget: Optional[float] = Field(None, description="Max budget in INR per ticket (whole trip)")
    preference: Optional[Preference] = Field(
        None, description="cheapest / fastest / earliest / latest / comfort (whole trip)"
    )
    legs: List[TripLeg] = Field(default_factory=list, description="Ordered list of journey segments")

    def missing_fields(self) -> List[str]:
        missing: List[str] = []
        if not self.passengers:
            missing.append("passengers")
        if not self.legs:
            missing.append("legs")  # no route captured at all yet
        else:
            for i, leg in enumerate(self.legs):
                for f in leg.missing_fields():
                    missing.append(f"leg{i + 1}_{f}")
        return missing

    def is_complete(self) -> bool:
        return len(self.missing_fields()) == 0

    def merge(self, other: "BookingQuery") -> "BookingQuery":
        """
        Merge newly-extracted fields from `other` on top of self.
        - `passengers`/`budget`/`preference`: only overwrite with a non-blank
          value, so a later message that doesn't repeat them doesn't wipe
          what we already captured.
        - `legs`: the extraction prompt is instructed to return the FULL,
          up-to-date list of legs (merging in previously-known legs itself,
          using the `known_fields` context it's given), so we simply take
          `other.legs` whenever it's non-empty; otherwise keep what we had.
        """
        data = self.model_dump()
        other_data = other.model_dump()
        for k in ("passengers", "budget", "preference"):
            v = other_data.get(k)
            if v not in (None, "", 0):
                data[k] = v
        if other.legs:
            data["legs"] = other_data["legs"]
        return BookingQuery(**data)


class SearchResult(BaseModel):
    """A single bookable option returned by a mock search API."""

    option_id: str
    mode: TravelMode
    operator: str
    from_city: str
    to_city: str
    date: str
    departure_time: str
    arrival_time: str
    duration_minutes: int
    price: float
    class_type: str
    rating: float
    seats_available: int


class BookingConfirmation(BaseModel):
    """Final output schema returned to the user after booking one leg."""

    pnr: str
    booking_number: str
    booking_date: str
    option: SearchResult
    passengers: int
    total_price: float
    status: str = "CONFIRMED"
