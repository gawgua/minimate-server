"""Vietnamese text normalization before TTS: numbers, times, dates and symbols as spoken words.

Piper reads digits and symbols inconsistently ("08:30", "8h30" and "8 giờ 30" come out
differently), so every reply is spelled out the same way first:

    08:30 -> tám giờ ba mươi        8,5 / 8.5 -> tám phẩy năm       50% -> năm mươi phần trăm
    15/12 -> ngày mười lăm tháng mười hai          1.000.000 -> một triệu
    thứ 4 -> thứ tư                 0912345678 -> digit by digit    MiniMate -> mi ni mết

The text shown on the dashboard is left as written; only the TTS input changes.
"""

import re
import unicodedata

DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
GROUPS = ("", "nghìn", "triệu", "tỷ")
WEEKDAYS = {"1": "nhất", "2": "hai", "3": "ba", "4": "tư", "5": "năm", "6": "sáu", "7": "bảy"}
UNITS = {
    "km": "ki lô mét",
    "cm": "xen ti mét",
    "mm": "mi li mét",
    "kg": "ki lô gam",
    "°c": "độ xê",
    "ml": "mi li lít",
}
SYMBOLS = {"&": " và ", "+": " cộng ", "=": " bằng ", "%": " phần trăm ", "@": " a còng "}


def tens_words(n: int) -> str:
    """0..99 the way they are said: mười lăm, hai mươi mốt, ba mươi tư."""
    tens, unit = divmod(n, 10)
    if tens == 0:
        return DIGITS[unit]
    head = "mười" if tens == 1 else f"{DIGITS[tens]} mươi"
    if unit == 0:
        return head
    if unit == 5:
        tail = "lăm"
    elif unit == 1 and tens > 1:
        tail = "mốt"
    elif unit == 4 and tens > 1:
        tail = "tư"
    else:
        tail = DIGITS[unit]
    return f"{head} {tail}"


def hundreds_words(n: int, inner: bool) -> str:
    """0..999. inner: a group after a larger one, which keeps "không trăm" and "linh"."""
    hundreds, rest = divmod(n, 100)
    parts = []
    if hundreds or inner:
        parts.append(f"{DIGITS[hundreds]} trăm")
    if rest:
        parts.append(f"linh {DIGITS[rest]}" if rest < 10 and parts else tens_words(rest))
    return " ".join(parts)


def number_words(n: int) -> str:
    """An integer in Vietnamese words, up to hundreds of billions; larger ones digit by digit."""
    if n < 0:
        return f"âm {number_words(-n)}"
    if n < 100:
        return tens_words(n)
    if n >= 10**12:
        return digit_words(str(n))
    groups = []
    while n:
        n, group = divmod(n, 1000)
        groups.append(group)
    parts = []
    for index in range(len(groups) - 1, -1, -1):
        group = groups[index]
        if group == 0:
            continue
        words = hundreds_words(group, inner=bool(parts))
        parts.append(f"{words} {GROUPS[index]}".strip())
    return " ".join(parts)


def digit_words(digits: str) -> str:
    return " ".join(DIGITS[int(d)] for d in digits)


def decimal_words(whole: str, fraction: str) -> str:
    """8,5 -> tám phẩy năm; 3,14 -> ba phẩy mười bốn; 0,05 -> không phẩy không năm."""
    if fraction.startswith("0") or len(fraction) > 2:
        tail = digit_words(fraction)
    else:
        tail = number_words(int(fraction))
    return f"{number_words(int(whole))} phẩy {tail}"


def integer_words(digits: str) -> str:
    """Numbers with a leading zero (phone numbers, codes) are read digit by digit."""
    if len(digits) > 1 and digits.startswith("0"):
        return digit_words(digits)
    return number_words(int(digits))


def clock_words(hour: int, minute: int, second: int | None = None) -> str:
    words = f"{number_words(hour)} giờ"
    if minute:
        words += f" {number_words(minute)}"
        if second is not None:
            words += " phút"
    if second:
        words += f" {number_words(second)} giây"
    return words


def _time(match: re.Match) -> str:
    hour, minute = int(match["h"]), int(match["m"])
    second = int(match["s"]) if match["s"] else None
    if hour <= 24 and minute <= 59 and (second is None or second <= 59):
        return clock_words(hour, minute, second)
    # Not a clock time (e.g. 08:99): say the numbers and the colon.
    parts = [match["h"], match["m"]] + ([match["s"]] if match["s"] else [])
    return " hai chấm ".join(number_words(int(p)) for p in parts)


def _date(match: re.Match) -> str:
    day, month = int(match["d"]), int(match["mo"])
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return f"{number_words(day)} trên {number_words(month)}"
    words = f"ngày {number_words(day)} tháng {number_words(month)}"
    if match["y"]:
        words += f" năm {number_words(int(match['y']))}"
    return words


def _money(match: re.Match) -> str:
    amount = int(match["n"].replace(".", ""))
    if match["k"]:
        amount *= 1000
    return f"{number_words(amount)} đồng"


def spoken(text: str) -> str:
    """The text with numbers, times, dates and symbols written out for TTS."""
    t = unicodedata.normalize("NFC", text)
    t = re.sub(r"\bmini\s?mate\b", "mi ni mết", t, flags=re.IGNORECASE)
    # Times: 08:30, 8:30:15, 8h30, 8h.
    t = re.sub(r"(?<![\d/])(?P<h>\d{1,2})(?::|h)(?P<m>\d{2})(?::(?P<s>\d{2}))?(?![\d/])", _time, t)
    t = re.sub(r"(?<![\w.,])(\d{1,2})h\b", lambda m: f"{number_words(int(m[1]))} giờ", t)
    # Dates: 15/12, 15/12/2026, "ngày 15/12" (without a second "ngày").
    t = re.sub(
        r"(?:\bngày\s+)?\b(?P<d>\d{1,2})/(?P<mo>\d{1,2})(?:/(?P<y>\d{4}))?\b",
        _date,
        t,
        flags=re.IGNORECASE,
    )
    # Weekdays: thứ 4 -> thứ tư.
    t = re.sub(r"\bthứ\s+([1-7])\b", lambda m: f"thứ {WEEKDAYS[m[1]]}", t, flags=re.IGNORECASE)
    # Money: 50.000đ, 50.000 VND, 50k.
    t = re.sub(
        r"\b(?P<n>\d{1,3}(?:\.\d{3})+|\d+)\s?(?:(?P<k>k)\b|(?:đ|₫|vnđ|vnd|đồng)\b)",
        _money,
        t,
        flags=re.IGNORECASE,
    )
    # Ranges: 5-10 phút -> năm đến mười phút.
    t = re.sub(r"(?<=\d)\s*[-–]\s*(?=\d)", " đến ", t)
    # Negative numbers.
    t = re.sub(r"(?<![\w.,])-(\d)", r"âm \1", t)
    # Thousands separators: 1.000.000.
    t = re.sub(r"\b\d{1,3}(?:\.\d{3})+\b", lambda m: number_words(int(m[0].replace(".", ""))), t)
    # Decimals: 8,5 and 8.5.
    t = re.sub(r"\b(\d+)[.,](\d+)\b", lambda m: decimal_words(m[1], m[2]), t)
    # Units after a number.
    t = re.sub(
        r"(?<=\d)\s?(km|cm|mm|kg|ml|°c)\b",
        lambda m: f" {UNITS[m[1].lower()]}",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\b(km|cm|mm|kg|ml)\b", lambda m: UNITS[m[1].lower()], t)
    # Remaining integers.
    t = re.sub(r"\d+", lambda m: integer_words(m[0]), t)
    for symbol, words in SYMBOLS.items():
        t = t.replace(symbol, words)
    return re.sub(r"\s+([,.!?;:])", r"\1", re.sub(r"[ \t]+", " ", t)).strip()
