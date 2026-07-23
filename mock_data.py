"""
Hard-coded mock inventory for flights, trains and buses.

Per the spec: "Mock few records 5 to 10, instead of writing concrete
randomization logic." So instead of a random generator, we keep static
template records per mode and stamp the user's from/to/date onto them at
query time. This keeps results deterministic and easy to reason about /
demo, while still feeling like "real" search results.
"""

from __future__ import annotations

from typing import List

from schemas import SearchResult, TravelMode

# ---------------------------------------------------------------------------
# FLIGHTS - 8 mock records
# ---------------------------------------------------------------------------
_FLIGHT_TEMPLATES = [
    dict(operator="IndiGo", departure_time="06:00", arrival_time="08:10",
         duration_minutes=130, price=3499, class_type="Economy", rating=4.2,
         seats_available=23),
    dict(operator="Air India", departure_time="07:30", arrival_time="09:55",
         duration_minutes=145, price=4200, class_type="Economy", rating=4.0,
         seats_available=12),
    dict(operator="Vistara", departure_time="09:15", arrival_time="11:20",
         duration_minutes=125, price=5800, class_type="Premium Economy", rating=4.6,
         seats_available=8),
    dict(operator="SpiceJet", departure_time="12:00", arrival_time="14:20",
         duration_minutes=140, price=3100, class_type="Economy", rating=3.8,
         seats_available=31),
    dict(operator="IndiGo", departure_time="15:45", arrival_time="17:55",
         duration_minutes=130, price=3899, class_type="Economy", rating=4.2,
         seats_available=17),
    dict(operator="Air India", departure_time="18:30", arrival_time="20:50",
         duration_minutes=140, price=4600, class_type="Business", rating=4.5,
         seats_available=6),
    dict(operator="Akasa Air", departure_time="20:00", arrival_time="22:15",
         duration_minutes=135, price=3299, class_type="Economy", rating=4.1,
         seats_available=28),
    dict(operator="Vistara", departure_time="22:30", arrival_time="00:45",
         duration_minutes=135, price=6500, class_type="Business", rating=4.7,
         seats_available=4),
]

# ---------------------------------------------------------------------------
# TRAINS - 7 mock records
# ---------------------------------------------------------------------------
_TRAIN_TEMPLATES = [
    dict(operator="Rajdhani Express", departure_time="05:50", arrival_time="14:00",
         duration_minutes=490, price=1850, class_type="3AC", rating=4.3,
         seats_available=45),
    dict(operator="Shatabdi Express", departure_time="06:15", arrival_time="12:30",
         duration_minutes=375, price=1450, class_type="Chair Car", rating=4.4,
         seats_available=60),
    dict(operator="Duronto Express", departure_time="08:00", arrival_time="17:10",
         duration_minutes=550, price=1100, class_type="Sleeper", rating=3.9,
         seats_available=80),
    dict(operator="Garib Rath", departure_time="11:20", arrival_time="21:40",
         duration_minutes=620, price=750, class_type="3AC", rating=3.6,
         seats_available=95),
    dict(operator="Vande Bharat Express", departure_time="14:00", arrival_time="20:15",
         duration_minutes=375, price=2200, class_type="Chair Car", rating=4.8,
         seats_available=38),
    dict(operator="Humsafar Express", departure_time="19:45", arrival_time="06:00",
         duration_minutes=615, price=1300, class_type="3AC", rating=4.0,
         seats_available=52),
    dict(operator="Superfast Express", departure_time="22:10", arrival_time="09:30",
         duration_minutes=680, price=900, class_type="Sleeper", rating=3.7,
         seats_available=110),
]

# ---------------------------------------------------------------------------
# BUSES - 6 mock records
# ---------------------------------------------------------------------------
_BUS_TEMPLATES = [
    dict(operator="RedBus Volvo AC", departure_time="21:00", arrival_time="05:30",
         duration_minutes=510, price=650, class_type="AC Sleeper", rating=4.1,
         seats_available=18),
    dict(operator="Zing Bus", departure_time="22:00", arrival_time="06:15",
         duration_minutes=495, price=550, class_type="AC Seater", rating=3.9,
         seats_available=22),
    dict(operator="SRS Travels", departure_time="20:30", arrival_time="04:45",
         duration_minutes=495, price=480, class_type="Non-AC Sleeper", rating=3.5,
         seats_available=30),
    dict(operator="Orange Tours", departure_time="23:15", arrival_time="07:30",
         duration_minutes=495, price=720, class_type="AC Sleeper", rating=4.3,
         seats_available=14),
    dict(operator="VRL Travels", departure_time="18:00", arrival_time="02:20",
         duration_minutes=500, price=590, class_type="AC Seater", rating=4.0,
         seats_available=25),
    dict(operator="Neeta Volvo", departure_time="21:45", arrival_time="06:00",
         duration_minutes=495, price=850, class_type="AC Sleeper (Premium)", rating=4.5,
         seats_available=10),
]

_TEMPLATES_BY_MODE = {
    TravelMode.FLIGHT: _FLIGHT_TEMPLATES,
    TravelMode.TRAIN: _TRAIN_TEMPLATES,
    TravelMode.BUS: _BUS_TEMPLATES,
}


def get_mock_options(
    mode: TravelMode, from_city: str, to_city: str, date: str
) -> List[SearchResult]:
    """Stamp the query's from/to/date onto the static templates for `mode`."""
    templates = _TEMPLATES_BY_MODE[mode]
    results = []
    for i, tpl in enumerate(templates):
        results.append(
            SearchResult(
                option_id=f"{mode.value.upper()}{i+1:03d}",
                mode=mode,
                from_city=from_city,
                to_city=to_city,
                date=date,
                **tpl,
            )
        )
    return results
