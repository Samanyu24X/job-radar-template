"""Turning messy board payloads into clean `Job` fields.

HTML stripping, compensation parsing, location/remote parsing and date parsing. Every
function here is pure so it can be tested on recorded fixtures with no network.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone

# ---------------------------------------------------------------- HTML -> text

_BLOCK_END = re.compile(r"</(p|div|li|ul|ol|h[1-6]|tr|table|section|article)\s*>", re.I)
_BR = re.compile(r"<br\s*/?>", re.I)
_LI = re.compile(r"<li[^>]*>", re.I)
_SCRIPT_STYLE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.I | re.S)
_TAG = re.compile(r"<[^>]+>")
_BLANKS = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t]{2,}")


def html_to_text(raw: str | None) -> str:
    """Strip HTML to readable plain text, preserving paragraph and bullet structure.

    Board descriptions are HTML, and the LLM reads the result, so line structure matters:
    a wall of text makes requirements lists much harder to screen correctly.
    """
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _SCRIPT_STYLE.sub(" ", text)
    text = _BR.sub("\n", text)
    text = _LI.sub("\n• ", text)
    text = _BLOCK_END.sub("\n", text)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)  # entities can survive one pass (&amp;lt;)
    text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    text = _BLANKS.sub("\n\n", text)
    return text.strip()


# ---------------------------------------------------------------- dates

def parse_iso_datetime(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp, tolerating 'Z' and missing timezones."""
    if not value or not isinstance(value, str):
        return None
    v = value.strip()
    if not v:
        return None
    if v.endswith("Z"):
        v = v[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(v)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%m/%d/%Y"):
            try:
                dt = datetime.strptime(v, fmt)
                break
            except ValueError:
                continue
        else:
            return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def parse_epoch(value: int | float | None, *, unit: str = "s") -> datetime | None:
    """Parse an epoch timestamp. Lever uses milliseconds, SimplifyJobs uses seconds.

    Auto-corrects an obviously-wrong unit rather than silently producing a date in 1970
    or the year 57000 — a wrong date here would corrupt every freshness decision.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None
    if unit == "ms":
        n /= 1000.0
    # A plausible posting is between 1990 and ~2100. If we're far above, it was ms-in-s.
    if n > 4_000_000_000:
        n /= 1000.0
    if n < 600_000_000:
        return None
    try:
        return datetime.fromtimestamp(n, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


# ---------------------------------------------------------------- compensation

_MONEY = re.compile(
    r"\$\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*([kK])?",
)
# NOTE the alternatives beginning with "/" carry no leading \b: a word boundary cannot match
# between the start of the string and "/", so a single leading \b silently disabled the
# "/hour" and "/hr" forms. "$120/hr" was read as $120,000 and cleared comp_floor_usd.
_HOURLY = re.compile(
    r"(?:\bper\s+hours?\b|\ban\s+hour\b|\bhourly\b|\bper\s+hr\b"
    r"|/\s*hours?\b|/\s*hr\b)",
    re.I,
)
_RANGE_HINT = re.compile(r"\b(salary|compensation|base pay|pay range|base salary)\b", re.I)


def _money_to_float(num: str, k_suffix: str | None) -> float:
    value = float(num.replace(",", ""))
    if k_suffix:
        return value * 1000
    # A bare figure under 1000 is k-shorthand -- "$150 - $200k" writes the low end plain.
    # But only when it is a whole number: nobody writes $61,000 as "$61.00". A figure with
    # cents is an hourly rate or a literal amount, and scaling it invented a salary that
    # looked real -- "$61.00/hour" became comp_max $61,000, and at $120/hour it would have
    # cleared comp_floor_usd and reached the screener as a plausible full-time salary.
    if value < 1000 and "." not in num:
        return value * 1000
    return value


def parse_comp(text: str | None) -> tuple[float | None, float | None, str | None]:
    """Pull an annual base-salary range out of free text.

    Returns `(min, max, matched_text)`. Conservative by design: hourly rates and
    equity/bonus figures are not salaries, and reporting nothing is better than reporting
    a wrong floor, because `comp_floor_usd` drops jobs on this number.
    """
    if not text:
        return None, None, None

    amounts: list[float] = []
    matched: list[str] = []
    for m in _MONEY.finditer(text):
        # Skip hourly figures: look at a small window after the match.
        tail = text[m.end(): m.end() + 24]
        if _HOURLY.search(tail):
            continue
        value = _money_to_float(m.group(1), m.group(2))
        if 30_000 <= value <= 1_500_000:
            amounts.append(value)
            matched.append(m.group(0).strip())

    if not amounts:
        return None, None, None

    lo, hi = min(amounts), max(amounts)
    label = f"${lo:,.0f} – ${hi:,.0f}" if hi > lo else f"${lo:,.0f}"
    return lo, hi, label


def comp_from_structured(
    comp: dict | list | None,
) -> tuple[float | None, float | None, str | None]:
    """Parse the structured compensation objects Ashby and Lever return.

    Ashby: `compensation.compensationTiers[].components[]` with `minValue`/`maxValue`.
    Lever: `salaryRange` with `min`/`max`/`currency`/`interval`.
    Falls back to scanning any summary text these objects carry.
    """
    if not comp:
        return None, None, None

    # Lever shape
    if isinstance(comp, dict) and ("min" in comp or "max" in comp):
        interval = str(comp.get("interval") or "").lower()
        if "hour" in interval:
            return None, None, None
        lo = comp.get("min")
        hi = comp.get("max")
        try:
            lo = float(lo) if lo is not None else None
            hi = float(hi) if hi is not None else None
        except (TypeError, ValueError):
            return None, None, None
        if lo is None and hi is None:
            return None, None, None
        lo = lo if lo is not None else hi
        hi = hi if hi is not None else lo
        if hi < 30_000:  # not an annual salary
            return None, None, None
        return lo, hi, f"${lo:,.0f} – ${hi:,.0f}" if hi > lo else f"${lo:,.0f}"

    # Ashby shape
    if isinstance(comp, dict):
        values: list[float] = []
        summaries: list[str] = []
        tiers = comp.get("compensationTiers") or []
        for tier in tiers if isinstance(tiers, list) else []:
            if not isinstance(tier, dict):
                continue
            if tier.get("tierSummary"):
                summaries.append(str(tier["tierSummary"]))
            for comp_part in tier.get("components") or []:
                if not isinstance(comp_part, dict):
                    continue
                if str(comp_part.get("compensationType") or "").lower() not in {
                    "salary", "", "basesalary",
                }:
                    continue
                interval = str(comp_part.get("interval") or "").lower()
                if "hour" in interval:
                    continue
                for key in ("minValue", "maxValue", "value"):
                    v = comp_part.get(key)
                    if v is None:
                        continue
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if 30_000 <= fv <= 1_500_000:
                        values.append(fv)
        if values:
            lo, hi = min(values), max(values)
            label = f"${lo:,.0f} – ${hi:,.0f}" if hi > lo else f"${lo:,.0f}"
            return lo, hi, label
        if summaries:
            return parse_comp(" ".join(summaries))

    return None, None, None


# ---------------------------------------------------------------- locations

_REMOTE = re.compile(r"\bremote\b|\bwork from home\b|\bdistributed\b|\banywhere\b", re.I)
_HYBRID = re.compile(r"\bhybrid\b", re.I)

#: US state names and abbreviations, for the non-US drop in.
_US_STATES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut",
    "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa",
    "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts", "michigan",
    "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada",
    "new hampshire", "new jersey", "new mexico", "new york", "north carolina",
    "north dakota", "ohio", "oklahoma", "oregon", "pennsylvania", "rhode island",
    "south carolina", "south dakota", "tennessee", "texas", "utah", "vermont", "virginia",
    "washington", "west virginia", "wisconsin", "wyoming", "district of columbia",
}
_US_ABBR = {
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id", "il", "in",
    "ia", "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms", "mo", "mt", "ne", "nv",
    "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok", "or", "pa", "ri", "sc", "sd", "tn",
    "tx", "ut", "vt", "va", "wa", "wv", "wi", "wy", "dc",
}
_US_WORDS = re.compile(
    r"\b(usa|u\.s\.a\.|united states|us only|u\.s\.|\bus\b|america|nationwide)\b", re.I
)
#: Well-known non-US cities and countries that appear on these boards. Used only to say
#: "definitely not US"; anything unrecognized stays `None` and is decided by the filter.
_NON_US = re.compile(
    r"\b(london|uk|united kingdom|england|scotland|ireland|dublin|germany|berlin|munich|"
    r"france|paris|spain|madrid|barcelona|portugal|lisbon|netherlands|amsterdam|belgium|"
    r"switzerland|zurich|zürich|geneva|sweden|stockholm|norway|oslo|denmark|copenhagen|"
    r"finland|helsinki|poland|warsaw|krakow|kraków|czech|prague|austria|vienna|italy|"
    r"rome|milan|greece|athens|romania|bucharest|hungary|budapest|canada|toronto|"
    r"vancouver|montreal|ottawa|mexico|india|bangalore|bengaluru|hyderabad|mumbai|delhi|"
    r"pune|chennai|gurgaon|noida|japan|tokyo|osaka|china|beijing|shanghai|shenzhen|"
    r"singapore|korea|seoul|taiwan|taipei|hong kong|australia|sydney|melbourne|brisbane|"
    r"new zealand|auckland|brazil|sao paulo|são paulo|argentina|buenos aires|chile|"
    r"santiago|colombia|bogota|bogotá|israel|tel aviv|turkey|istanbul|uae|dubai|"
    r"abu dhabi|south africa|cape town|nigeria|lagos|kenya|nairobi|egypt|cairo|"
    r"emea|apac|latam)\b",
    re.I,
)


def split_locations(raw: str | None) -> list[str]:
    """Split a board's location string into individual locations.

    Boards use every separator: "San Francisco, CA | Seattle, WA", "SF; NYC",
    "Mountain View, CA or Remote". Commas are kept inside "City, ST" pairs.
    """
    if not raw:
        return []
    text = raw.strip()
    parts = re.split(r"\s*(?:\||;|/|\bor\b|\band\b|\+)\s*", text, flags=re.I)
    out: list[str] = []
    for part in parts:
        p = " ".join(part.split()).strip(" ,-·")
        if p and p.lower() not in {"", "-"}:
            out.append(p)
    return out or ([" ".join(text.split())] if text else [])


def is_remote(raw: str | None, *, workplace_type: str | None = None,
              explicit: bool | None = None) -> bool:
    """Whether the role is remote. Explicit API flags win over text sniffing."""
    if explicit is True:
        return True
    if workplace_type and workplace_type.strip().lower() == "remote":
        return True
    if explicit is False and not workplace_type:
        return bool(raw and _REMOTE.search(raw) and not _HYBRID.search(raw))
    return bool(raw and _REMOTE.search(raw))


def is_us_location(raw: str | None) -> bool | None:
    """True = in the US, False = definitely not, None = can't tell.

    `None` matters: be conservative, so an unrecognized location is not
    dropped as non-US — it goes to the LLM instead of being thrown away silently.
    """
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None

    if _NON_US.search(text):
        # "Remote - US or London" mentions both; a US signal alongside is good enough.
        if _US_WORDS.search(text):
            return True
        for piece in split_locations(text):
            tail = piece.rsplit(",", 1)[-1].strip().lower().rstrip(".")
            if tail in _US_ABBR or tail in _US_STATES:
                return True
        return False

    if _US_WORDS.search(text):
        return True

    for piece in split_locations(text):
        tail = piece.rsplit(",", 1)[-1].strip().lower().rstrip(".")
        if tail in _US_ABBR or tail in _US_STATES:
            return True
        if piece.strip().lower() in _US_STATES:
            return True

    return None


#: Shorthands the boards actually use for Bay Area locations, which the configured
#: city list misses. "SF | NYC" has to count as Bay Area, and it would not match
#: "San Francisco" by substring.
_BAY_ALIASES = re.compile(
    r"(?<!\w)(sf|sfo|s\.f\.|south sf|bay area|silicon valley|the peninsula|"
    r"peninsula|south bay|east bay|north bay|san francisco bay)(?!\w)",
    re.I,
)


def matches_preferred_location(raw: str | None, preferred: list[str]) -> bool:
    """Whether a preferred location appears anywhere in the location string.

    Kept for the screening sort, which only needs a coarse hint off `location_raw`.
    """
    if not raw:
        return False
    text = raw.lower()
    if any(p.lower() in text for p in preferred):
        return True
    return bool(_BAY_ALIASES.search(text))


def is_bay_area(location: str | None, preferred: list[str]) -> bool:
    """Whether ONE location string is in the Bay Area."""
    if not location:
        return False
    text = location.lower()
    if any(p.lower() in text for p in preferred):
        return True
    return bool(_BAY_ALIASES.search(text))


def any_location_matches(
    locations: list[str], raw: str | None, preferred: list[str]
) -> bool:
    """Whether **any** of a job's locations is in the Bay Area.

    A role posted "SF | NYC" is a Bay Area option — you would take the SF seat. Checking
    the joined string would work by accident here, but checking each location separately
    is what makes "Needham, MA | Boston, MA" correctly fail while "Austin, TX | San Jose,
    CA" correctly passes.
    """
    for location in locations or []:
        if is_bay_area(location, preferred):
            return True
    # Fall back to the raw string when a source gave no split locations.
    return is_bay_area(raw, preferred) if not locations else False
