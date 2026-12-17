"""One place that turns written text into text a voice can read aloud.

A low-latency voice model reads exactly what it is given, and written forms come out
clipped or guessed: "November 2, 1975" has been heard as "November tenth", and
"415-555-0158" with digits missing. normalize() rewrites those forms into plain words
before any text reaches a voice.

It is a preprocessing step: one pass of precompiled patterns over a string, no I/O and no
model, a few tens of microseconds for a typical sentence, and a near-free early exit for
the many sentences that have nothing to rewrite.

What it does
  numbers        spoken in full up to the trillions ("1,250,000" -> "one million two hundred
                 fifty thousand"); decimals digit by digit after "point"
  dates          month, ordinal day, year in pairs: "11/2/1975", "1975-11-02" and
                 "Nov 2, 1975" all become "November second, nineteen seventy-five"
  times          "2:30 PM" -> "two thirty PM", "17:00" -> "five PM"
  phone numbers  digit by digit, in groups: "four one five, five five five, zero one five eight"
  emails, URLs   said the way people say them: "front dot desk at example dot com"
  unit symbols   said as the word, after the number: "$129" -> "one hundred twenty-nine dollars",
                 "40%" -> "forty percent", "72\u00b0F" -> "seventy-two degrees Fahrenheit",
                 "500mg" -> "five hundred milligrams". The symbol itself is never voiced.
  markup         formatting marks, emoji, bracketed stage directions and hidden blocks are removed
"""

from __future__ import annotations

import re

__all__ = ["normalize", "number_words", "ordinal_words", "digit_words"]

# ---------------------------------------------------------------------------
# Numbers as words
# ---------------------------------------------------------------------------

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]  # fmt: skip
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (10**3, "thousand")]
_ORDINALS = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}  # fmt: skip


def digit_words(value: str) -> str:
    """Each digit on its own: "0158" -> "zero one five eight"."""
    return " ".join(_ONES[int(d)] for d in value if d.isdigit())


def number_words(n: int) -> str:
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {number_words(rest)}" if rest else "")
    if n >= 10**15:
        return digit_words(str(n))  # past the trillions nobody says it as one number
    for size, name in _SCALES:
        if n >= size:
            count, rest = divmod(n, size)
            return f"{number_words(count)} {name}" + (f" {number_words(rest)}" if rest else "")
    raise AssertionError("unreachable")


def ordinal_words(n: int) -> str:
    words = number_words(n)
    head, sep, last = words.rpartition("-")
    if not sep:
        head, sep, last = words.rpartition(" ")
    if last in _ORDINALS:
        last = _ORDINALS[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last = last + "th"
    return f"{head}{sep}{last}"


def _pair_words(value: str) -> str:
    """A 4-digit number read as two pairs: 2180 -> twenty-one eighty, 1988 -> nineteen eighty-eight."""
    first, second = int(value[:2]), int(value[2:])
    if second == 0:
        return f"{number_words(first)} hundred"
    if second < 10:
        return f"{number_words(first)} oh {number_words(second)}"
    return f"{number_words(first)} {number_words(second)}"


def _year_words(value: str) -> str:
    year = int(value)
    if year % 1000 == 0:
        return f"{number_words(year // 1000)} thousand"
    if 2000 < year <= 2009:
        return f"two thousand {number_words(year - 2000)}"
    return _pair_words(f"{year:04d}")


def _time_words(hour: int, minute: int, suffix: str) -> str:
    if not suffix and (hour > 12 or hour == 0):  # 24-hour clock
        suffix = "PM" if hour >= 12 else "AM"
        hour = hour % 12 or 12
    hour_words = number_words(hour)
    if minute == 0:
        return f"{hour_words} {suffix}".strip() if suffix else f"{hour_words} o'clock"
    minute_words = f"oh {number_words(minute)}" if minute < 10 else number_words(minute)
    return f"{hour_words} {minute_words} {suffix}".strip()


def _quantity(digits: str, decimals: str | None = None) -> str:
    whole = digits.replace(",", "")
    if len(whole) > 1 and whole.startswith("0"):
        spoken = digit_words(whole)  # a code, not an amount
    else:
        spoken = number_words(int(whole))
    return spoken + (f" point {digit_words(decimals)}" if decimals else "")


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

_MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
_MONTH_LOOKUP = {name[:3].lower(): name for name in _MONTH_NAMES} | {"sept": "September"}
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_YEAR = r"(?:19|20)\d{2}"
_WEEKDAYS = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday", "sat": "Saturday", "sun": "Sunday"}


def _month_name(token: str) -> str:
    return _MONTH_LOOKUP[token[:4].lower() if token[:4].lower() == "sept" else token[:3].lower()]


def _spoken_date(month: int | str, day: int | None, year: str | None) -> str | None:
    name = _MONTH_NAMES[month - 1] if isinstance(month, int) else _month_name(month)
    if day is not None and not 1 <= day <= 31:
        return None
    parts = name + (f" {ordinal_words(day)}" if day is not None else "")
    if year:
        if len(year) == 2:  # appointments fall in this decade, birthdays in the last century
            year = ("20" if int(year) < 30 else "19") + year
        parts += ("," if day is not None else "") + f" {_year_words(year)}"
    return parts


# ---------------------------------------------------------------------------
# Patterns, compiled once
# ---------------------------------------------------------------------------

# Anything that could need rewriting. Most sentences have none of it and leave early.
_NEEDS_WORK = re.compile(
    r"[\d@#$%&*_`~|<>\[\]/\\^=+\u00B0\u20AC\u00A3\u00A5\u20B9\u00A2\u2122\u00AE\u00A9\u00A7\u2013\u2014\u2022]"
    r"|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]|\bDr\.|\b[ap]\.m\b|\b(?:e\.g|i\.e|etc|approx|www)\.",
    re.I,
)

_HIDDEN_BLOCK = re.compile(r"<(thinking|reasoning|system|scratchpad)\b[^>]*>.*?(</\1>|$)", re.S | re.I)
_TAG = re.compile(r"</?[A-Za-z_][^<>]{0,80}>")
_BRACKETED = re.compile(r"\[[^\[\]]{0,80}\]")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")
_BULLET = re.compile(r"(?m)^\s*[-\u2022]\s+")

_EMAIL = re.compile(r"(?<![\w.+\-])([A-Za-z0-9][A-Za-z0-9._%+\-]*)@([A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+)")
_TLD = r"(?:com|org|net|edu|gov|io|co|us|uk|ca|health|dental|dev|ai|app|info|biz|me)"
_URL = re.compile(
    rf"(?<![\w@])(?:(?:https?://|www\.)[^\s<>\"']+|(?:[A-Za-z0-9\-]+\.)+{_TLD}\b(?:/[^\s<>\"']*)?)",
    re.I,
)
_URL_SYMBOL = {".": "dot", "/": "slash", "-": "dash", "_": "underscore", "@": "at", "+": "plus", ":": "colon", "~": "tilde"}

_CODE = re.compile(r"\b([A-Za-z]{1,6})((?:-\d{3,})+)\b")  # A-5001, LIN-20261217-1330
_ISO_DATE = re.compile(rf"(?<![\w/\-])({_YEAR})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?![\w\-])")
_PHONE = re.compile(r"(?<![\w/.\-])(?:\+?(1)[\s.\-])?\(?(\d{3})\)?[\s.\-]?(\d{3})[\s.\-](\d{4})(?![\w\-])")
_PHONE_PLAIN = re.compile(r"(?<![\w/.\-])(1?)(\d{3})(\d{3})(\d{4})(?![\w\-])")
_PHONE_LOCAL = re.compile(r"(?<![\w/.\-])(\d{3})[.\-](\d{4})(?![\w\-])")
_SHORT_CODE = re.compile(r"\b(911|988|411|311|211|511|711|811)\b")
_ZIP = re.compile(r"(?<=\b[A-Z]{2}\s)(\d{5})(?:-(\d{4}))?\b")

_FRACTIONS = {"1/2": "one half", "1/3": "one third", "2/3": "two thirds", "1/4": "one quarter", "3/4": "three quarters", "24/7": "twenty-four seven"}
_FRACTION = re.compile(r"(?<![\w/])(1/2|1/3|2/3|1/4|3/4|24/7)(?![\w/])")
_US_DATE = re.compile(r"(?<![\w/])(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])(?:/((?:19|20)?\d{2}))?(?![\w/])")
_MONTH_DAY = re.compile(rf"\b({_MONTH})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:(?:,\s*|\s+)({_YEAR})\b)?")
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH})\b\.?(?:,?\s+({_YEAR})\b)?")
_MONTH_YEAR = re.compile(rf"\b({_MONTH})\b\.?\s+({_YEAR})\b")
_WEEKDAY = re.compile(rf"\b(Mon|Tues?|Wed|Thur?s?|Fri|Sat|Sun)\b\.?(?=,?\s+(?:{_MONTH}\b|\d))")

_MERIDIEM = re.compile(r"\b([ap])\.m\b\.?", re.I)
_CLOCK = re.compile(r"(?<![\w:])(\d{1,2}):(\d{2})(?::\d{2})?(?:\s*([AaPp][Mm])\b)?(?![\w:])")
_HOUR = re.compile(r"\b(\d{1,2})\s*([AaPp][Mm])\b")

# Unit symbols are said as words, with the number first: "$129" is "... dollars", not "dollar sign".
# (singular, plural, minor singular, minor plural)
_CURRENCY = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "\u20AC": ("euro", "euros", "cent", "cents"),
    "\u00A3": ("pound", "pounds", "penny", "pence"),
    "\u00A5": ("yen", "yen", "", ""),
    "\u20B9": ("rupee", "rupees", "paisa", "paise"),
}
_UNIT_WORDS = {
    "%": ("percent", "percent"), "\u2030": ("per thousand", "per thousand"), "\u00A2": ("cent", "cents"),
    "mg": ("milligram", "milligrams"), "mcg": ("microgram", "micrograms"), "\u00B5g": ("microgram", "micrograms"),
    "kg": ("kilogram", "kilograms"), "ml": ("milliliter", "milliliters"), "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"), "km": ("kilometer", "kilometers"), "lb": ("pound", "pounds"), "lbs": ("pound", "pounds"),
    "oz": ("ounce", "ounces"), "khz": ("kilohertz", "kilohertz"), "hz": ("hertz", "hertz"),
    "gb": ("gigabyte", "gigabytes"), "mb": ("megabyte", "megabytes"), "kb": ("kilobyte", "kilobytes"),
}  # fmt: skip
_DEGREE_SCALES = {"C": " Celsius", "F": " Fahrenheit", "K": " Kelvin"}
_MONEY_SIGN = r"[$\u20AC\u00A3\u00A5\u20B9]"
_MONEY_SCALED = re.compile(rf"({_MONEY_SIGN})\s?(\d[\d,]*(?:\.\d+)?)\s?(thousand|million|billion|trillion)\b", re.I)
_MONEY = re.compile(rf"({_MONEY_SIGN})\s?(\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.(\d{{2}}))?(?!\d|\.\d)")
_MONEY_RANGE = re.compile(rf"({_MONEY_SIGN})\s?(\d[\d,]*)\s?[-\u2013]\s?\1?\s?(\d[\d,]*)(?!\d|\.\d)")  # $20-$30
_UNIT_AFTER = re.compile(
    rf"(\d[\d,]*(?:\.\d+)?)\s?(%|\u2030|\u00A2|{_MONEY_SIGN}|\u00B0\s?[CFK]?(?![A-Za-z])"
    r"|(?:mg|mcg|\u00B5g|kg|mL|ml|cm|mm|km|lbs?|oz|kHz|Hz|GB|MB|KB)(?![A-Za-z]))"
)
_NUMBER_SIGN = re.compile(r"#(?=\d)")
# Symbols with nothing sensible to say on their own.
_UNIT_LOOSE = re.compile(r"[$\u20AC\u00A3\u00A5\u20B9\u00A2\u2030\u00B0#\u2122\u00AE\u00A9\u00A7\u00B6\u2020\u2021\u2022]")
_MARKUP = re.compile(r"[*_`~|^=<>\\]+")
_EQUALS = re.compile(r"(?<=\d)\s*=\s*(?=\d)")
_TIME_RANGE = re.compile(
    r"(?<=\d)\s*[-\u2013]\s*(?=\d{1,2}(?::\d{2})?\s*[AaPp]\.?[Mm])|(?<=[AaPp][Mm])\s*[-\u2013]\s*(?=\d)|(?<=[AaPp]\.[Mm]\.)\s*[-\u2013]\s*(?=\d)"
)
_WORD_RANGE = re.compile(r"(?<=[A-Za-z])\u2013(?=[A-Za-z])")  # Monday–Thursday

_ORDINAL = re.compile(r"\b(\d{1,4})(?:st|nd|rd|th)\b")
_STREET = r"(?:Street|St\b|Avenue|Ave\b|Road|Rd\b|Boulevard|Blvd\b|Drive|Way|Lane|Place)"
_STREET_NUMBER = re.compile(rf"\b(\d{{4}})(?=\s+(?:[A-Z][a-z]+\s+){{1,2}}{_STREET})")
_BARE_YEAR = re.compile(rf"(?<![\w.,])({_YEAR})(?![\w,]|\.\d)")
_RANGE = re.compile(r"(?<=\d)\s*\u2013\s*(?=\d)|(?<=\b\d)-(?=\d{1,2}\b)|(?<=\b\d\d)-(?=\d{1,2}\b)")
_GROUPED = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+)(?:\.(\d+))?(?![\w])")
_DECIMAL = re.compile(r"(?<![\w.])(\d+)\.(\d+)(?![\w.]|\.\d)")
_INTEGER = re.compile(r"(?<![\w.])(\d+)(?!\w)")
_SIGNED = re.compile(r"(?<![\w.])\+(?=\d)")

_ABBREVIATIONS = [
    (re.compile(r"\bDr\.\s*"), "Doctor "),
    (re.compile(r"\be\.g\.,?\s*", re.I), "for example, "),
    (re.compile(r"\bi\.e\.,?\s*", re.I), "that is, "),
    (re.compile(r"\betc\.", re.I), "and so on"),
    (re.compile(r"\bapprox\.\s*", re.I), "approximately "),
]
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([,.!?;:])")
_SPACES = re.compile(r"\s+")


def _say_address(text: str) -> str:
    """An email or web address as a person reads it out: words, 'dot', 'at', digits one by one."""
    out: list[str] = []
    for piece in re.findall(r"[A-Za-z]+|\d+|[^A-Za-z\d]", text):
        if piece.isdigit():
            out.append(digit_words(piece))
        elif piece.isalpha():
            out.append(piece)
        elif piece in _URL_SYMBOL:
            out.append(_URL_SYMBOL[piece])
    return " ".join(out)


def _email(m: re.Match) -> str:
    return f"{_say_address(m[1])} at {_say_address(m[2])}"


def _url(m: re.Match) -> str:
    raw = m[0]
    address = raw.rstrip(".,;:!?)'\"")
    tail = raw[len(address) :]
    address = re.sub(r"^https?://", "", address, flags=re.I)
    address = re.sub(r"^www\.", "", address, flags=re.I)
    address = re.split(r"[?#]", address, maxsplit=1)[0].rstrip("/")  # nobody reads a query string aloud
    return _say_address(address) + tail


def _phone(m: re.Match) -> str:
    groups = [g for g in m.groups() if g]
    return ", ".join(digit_words(g) for g in groups)


def _us_date(m: re.Match) -> str:
    return _spoken_date(int(m[1]), int(m[2]), m[3]) or m[0]


def _day_month(m: re.Match) -> str:
    day = int(m[1])
    if not 1 <= day <= 31:
        return m[0]
    article = "" if m.string[max(0, m.start() - 4) : m.start()].lower() == "the " else "the "
    return f"{article}{ordinal_words(day)} of {_month_name(m[2])}" + (f", {_year_words(m[3])}" if m[3] else "")


def _money(m: re.Match) -> str:
    one, many, minor_one, minor_many = _CURRENCY[m[1]]
    whole, cents = int(m[2].replace(",", "")), int(m[3] or 0)
    if cents and not minor_many:  # a currency with no smaller unit: read the decimals as written
        return f"{_quantity(m[2], m[3])} {many}"
    small = f"{number_words(cents)} {minor_one if cents == 1 else minor_many}"
    if whole == 0 and cents:
        return small
    spoken = f"{number_words(whole)} {one if whole == 1 else many}"
    return f"{spoken} and {small}" if cents else spoken


def _unit_after(m: re.Match) -> str:
    """ "40%" -> "40 percent": the number stays for the number rules, the symbol becomes its word."""
    number, symbol = m[1], m[2]
    single = number.replace(",", "") in ("1", "1.0")
    if symbol.startswith("\u00B0"):
        return f"{number} {'degree' if single else 'degrees'}{_DEGREE_SCALES.get(symbol[-1], '')}"
    if symbol in _CURRENCY:
        return f"{number} {_CURRENCY[symbol][0 if single else 1]}"
    one, many = _UNIT_WORDS[symbol.lower()]
    return f"{number} {one if single else many}"


def _integer(m: re.Match) -> str:
    digits = m[1]
    if len(digits) > 15:
        return digit_words(digits)
    return _quantity(digits)


def normalize(text: str) -> str:
    """Written text in, speakable text out. Safe to call on every sentence sent to a voice."""
    if not _NEEDS_WORK.search(text):
        return _SPACES.sub(" ", text).strip()

    t = _HIDDEN_BLOCK.sub(" ", text)
    t = _TAG.sub(" ", t)
    t = _BRACKETED.sub(" ", t)
    t = _EMOJI.sub("", t)
    t = _BULLET.sub("", t)
    t = re.sub(r"\s*\u2014\s*", ", ", t)

    # Addresses first: their dots, slashes and digits must not be read as anything else.
    t = _EMAIL.sub(_email, t)
    t = _URL.sub(_url, t)
    t = t.replace("&", " and ").replace("@", " at ")

    # Things made of digits that are not amounts.
    t = _CODE.sub(lambda m: f"{m[1]} {digit_words(m[2])}", t)
    t = _ISO_DATE.sub(lambda m: _spoken_date(int(m[2]), int(m[3]), m[1]) or m[0], t)
    t = _PHONE.sub(_phone, t)
    t = _PHONE_PLAIN.sub(_phone, t)
    t = _PHONE_LOCAL.sub(_phone, t)
    t = _SHORT_CODE.sub(lambda m: digit_words(m[1]), t)
    t = _ZIP.sub(lambda m: digit_words(m[1]) + (f", {digit_words(m[2])}" if m[2] else ""), t)

    # Dates and times.
    t = _FRACTION.sub(lambda m: _FRACTIONS[m[1]], t)
    t = _US_DATE.sub(_us_date, t)
    t = _WEEKDAY.sub(lambda m: _WEEKDAYS[m[1][:3].lower()], t)
    t = _MONTH_DAY.sub(lambda m: _spoken_date(m[1], int(m[2]), m[3]) or m[0], t)
    t = _DAY_MONTH.sub(_day_month, t)
    t = _MONTH_YEAR.sub(lambda m: _spoken_date(m[1], None, m[2]) or m[0], t)
    t = _TIME_RANGE.sub(" to ", t)
    t = _WORD_RANGE.sub(" to ", t)
    t = _MERIDIEM.sub(lambda m: m[1].upper() + "M", t)
    t = _CLOCK.sub(lambda m: _time_words(int(m[1]), int(m[2]), (m[3] or "").upper()), t)
    t = _HOUR.sub(lambda m: f"{number_words(int(m[1]))} {m[2].upper()}", t)

    # Unit symbols become the word, after the number.
    t = _MONEY_SCALED.sub(lambda m: f"{m[2]} {m[3]} {_CURRENCY[m[1]][1]}", t)
    t = _MONEY_RANGE.sub(lambda m: f"{m[2]} to {m[3]} {_CURRENCY[m[1]][1]}", t)
    t = _MONEY.sub(_money, t)
    t = _UNIT_AFTER.sub(_unit_after, t)
    t = _NUMBER_SIGN.sub("number ", t)
    t = t.replace("%", " percent ")
    t = _UNIT_LOOSE.sub("", t)
    t = _EQUALS.sub(" equals ", t)
    t = _MARKUP.sub(" ", t)

    for pattern, spoken in _ABBREVIATIONS:
        t = pattern.sub(spoken, t)

    # Whatever numbers are left.
    t = _ORDINAL.sub(lambda m: ordinal_words(int(m[1])), t)
    t = _STREET_NUMBER.sub(lambda m: _pair_words(m[1]), t)
    t = _RANGE.sub(" to ", t).replace("\u2013", ", ")
    t = _GROUPED.sub(lambda m: _quantity(m[1], m[2]), t)
    t = _BARE_YEAR.sub(lambda m: _year_words(m[1]), t)
    t = _DECIMAL.sub(lambda m: _quantity(m[1], m[2]), t)
    t = _SIGNED.sub("plus ", t)
    t = _INTEGER.sub(_integer, t)
    t = t.replace("/", " or ").replace("+", " plus ")

    t = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", t)
    return _SPACES.sub(" ", t).strip()
