import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Candidate:
    span: str
    msg_idx: int
    total_msgs: int
    buyer_msg_idx: int
    total_buyer_msgs: int
    start: int
    end: int
    msg_text: str
    num_value: float
    has_digit: bool
    has_suffix: bool
    is_variant: bool = False


# Space characters inside numbers (regular space, nbsp, narrow nbsp)
_SP = r"[ \u00a0\u202f]"

# Digit core: e.g. 12 500, 4\xa0116, 12,5, 200.000, 1.500.000, 5300 000, 1’850, 3500
_NUM_CORE = (
    rf"(?<!\d)"
    rf"(?:"
    rf"\d{{1,4}}(?:[ \u00a0\u202f'’]\d{{3}})+(?:[.,]\d+)?"  # grouped by space/apostrophe: 1 500 000, 5300 000, 1’850
    rf"|\d{{1,4}}(?:\.\d{{3}})+"                            # grouped by dots: 200.000, 1.500.000
    rf"|\d+(?:[.,]\d+)?"                                    # plain or decimal: 12,5 / 3500 / 8.5
    rf")"
)

# Magnitude and currency separated so we can generate clean variants
_MAG_PAT = (
    rf"(?:тысяч[аиу]?|тыс\.?|тыщ[иу]?\.?|млн\.?|миллион(?:ов|а|у)?|мил\.?|мл\.?|лям(?:ов|а|у)?)"
)
_CUR_PAT = (
    rf"(?:рублей|рубля|рубль|руб\.?|р\.?(?![а-яёa-z])|₽|\$|€|евро|доллар(?:ов|а)?|дирхам(?:ов|а)?|тенге|у\.?е\.?)"
)

_SUFFIX_PAT = (
    rf"(?:"
    rf"(?P<mag>{_SP}*{_MAG_PAT})(?P<cur>{_SP}*{_CUR_PAT})?"
    rf"|(?P<tr1>{_SP}*т\.?)(?P<tr2>{_SP}*р\.?(?![а-яёa-z]))"
    rf"|{_SP}*тр(?![а-яёa-z])"
    rf"|{_SP}*{_CUR_PAT}"
    rf"|{_SP}*(?:[кkКK](?![а-яёa-z])|[рpРP]\.?(?![а-яёa-z])|[тtТT]\.?(?![а-яёa-z])|[мmМM]\.?(?![а-яёa-z]))"
    rf")"
)

DIGIT_CAND_RE = re.compile(rf"({_NUM_CORE})({_SUFFIX_PAT})?", re.IGNORECASE)

# Compound million + thousands: e.g. "1 млн 50", "2м 400", "2 млн 300 тыс", "миллион 100"
COMPOUND_MLN_RE = re.compile(
    rf"(?<!\d)"
    rf"(?:\d+(?:[.,]\d+)?{_SP}*(?:млн\.?|миллион(?:ов|а|у)?|мил\.?|мл\.?|м(?![а-яёa-z])|лям(?:ов|а|у)?)"
    rf"|(?:миллион|мильон|лям))"
    rf"{_SP}+\d{{1,3}}(?:{_SP}*(?:тыс\.?|тысяч[аиу]?|т\.?(?![а-яёa-z])))?",
    re.IGNORECASE,
)

# Russian word-based numbers for ~1.1% no-digit targets
_WORD_NUM = (
    r"(?:одн[ауо]|один|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|"
    r"семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|"
    r"шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|"
    r"пятьсот|шестьсот|семьсот|восемьсот|девятьсот|трехсот|трёхсот|двухсот|"
    r"четырехсот|четырёхсот|пятисот|шестисот|семисот|восьмисот|девятисот|"
    r"полтора|полторы|пол|сотку|сотка|сотни|сотен|косарь|косаря|косарей|"
    r"штуку|штуки|штук|рубас|рубасов|двестиписят|полторы)"
)
_WORD_MAG = (
    r"(?:тысяч[аиу]?|тыс\.?|тыщ[иу]?|миллион(?:ов|а|у)?|мильон(?:ов|а|у)?|млн\.?|"
    r"лям(?:ов|а|у)?|сотен|сотни|сотку|рублей|рубля|рубль|руб\.?|цены)"
)

WORD_CAND_RE = re.compile(
    rf"(?<![а-яёa-z0-9])"
    rf"(?:"
    rf"(?:{_WORD_NUM}(?:{_SP}+{_WORD_NUM}){{0,2}}{_SP}+{_WORD_MAG}(?:{_SP}+{_WORD_MAG})?)"
    rf"|(?:(?:миллион|мильон|лям|тысячу|тысяча|сотку|сотка)(?:{_SP}+(?:{_WORD_NUM}|{_WORD_MAG})){{0,2}})"
    rf"|(?:{_WORD_NUM}{_SP}+{_WORD_NUM})"
    rf")"
    rf"(?![а-яёa-z0-9])",
    re.IGNORECASE,
)

# PII / system placeholder tags like <PERSON_NAME-#0>, <PHONE-#0>, <ADDRESS_HOUSE-#0>
PII_TAG_RE = re.compile(r"<[A-Z0-9_]+-#\d+>")

# Prefix magnitude + number: e.g. "тысяч 5", "тыс 10", "миллиона 2"
PREFIX_MAG_RE = re.compile(
    rf"(?<![а-яёa-z0-9])(?:тысяч[аиу]?|тыс\.?|тыщ|миллион(?:а|ов)?|млн\.?){_SP}+\d+(?:[.,]\d+)?(?![а-яёa-z0-9])",
    re.IGNORECASE,
)
# Standalone small/round word numbers only in strong price contexts (checked via regex)
STANDALONE_WORD_PRICE_RE = re.compile(
    r"(?:за|до|максимум|бюджет|отдам|заберу|готов\w*)\s+(" + _WORD_NUM + r")(?![а-яёa-z0-9])",
    re.IGNORECASE,
)


def parse_numeric_value(num_str: str, suf_str: str) -> float:
    """Estimate numeric value in rubles (approximate, for ranking/max comparison)."""
    s = re.sub(r"[\s\u00a0\u202f'’]", "", num_str)
    # Check if dots are thousand separators (e.g. 200.000 or 1.500.000)
    if re.match(r"^\d{1,3}(\.\d{3})+$", s):
        s = s.replace(".", "")
    else:
        s = s.replace(",", ".")
    try:
        val = float(s)
    except ValueError:
        return 0.0

    suf = suf_str.lower().strip()
    if any(k in suf for k in ("млн", "милл", "мил", "мл", "лям")) or suf in ("м", "m", "м."):
        val *= 1_000_000
    elif any(k in suf for k in ("тыс", "тыщ", "тр", "т.р", "т р", "к", "k")) or suf in ("т", "t", "т."):
        val *= 1_000
    return val


def parse_word_value(span: str) -> float:
    """Rough numeric estimate for Russian word-only price spans."""
    s = span.lower()
    if any(w in s for w in ("миллион", "мильон", "лям", "млн")):
        base = 1_000_000.0
        if "два" in s or "две" in s:
            return 2_000_000.0
        if "три" in s:
            return 3_000_000.0
        if "четыре" in s:
            return 4_000_000.0
        if "пять" in s:
            return 5_000_000.0
        if "полтор" in s:
            return 1_500_000.0
        return base
    if any(w in s for w in ("тысяч", "тыс", "тыщ", "косар", "штук")):
        if "пятьсот" in s:
            return 500_000.0
        if "триста" in s:
            return 300_000.0
        if "двести" in s:
            return 200_000.0
        if "сто" in s:
            return 100_000.0
        if "пятьдесят" in s:
            return 50_000.0
        if "десять" in s:
            return 10_000.0
        if "пять" in s:
            return 5_000.0
        return 1_000.0
    if "сотк" in s:
        return 100_000.0
    if "пятьсот" in s:
        return 500.0
    if "трехсот" in s or "трёхсот" in s or "триста" in s:
        return 300.0
    if "двести" in s:
        return 200.0
    if "сто" in s:
        return 100.0
    return 10.0


def extract_candidates(messages: List[dict]) -> List[Candidate]:
    """Extract candidate price spans from buyer messages (side == False)."""
    total_msgs = len(messages)
    buyer_indices = [i for i, m in enumerate(messages) if not m["side"]]
    total_buyer_msgs = len(buyer_indices)
    buyer_pos_map = {msg_i: b_i for b_i, msg_i in enumerate(buyer_indices)}

    cands: List[Candidate] = []
    for msg_idx in buyer_indices:
        text = messages[msg_idx]["text"]
        b_idx = buyer_pos_map[msg_idx]
        seen_spans = set()
        pii_ranges = [(pm.start(), pm.end()) for pm in PII_TAG_RE.finditer(text)]

        def _overlaps_pii(s: int, e: int) -> bool:
            return any(not (e <= ps or s >= pe) for ps, pe in pii_ranges)

        # 1. Digit-based candidates
        for m in DIGIT_CAND_RE.finditer(text):
            if _overlaps_pii(m.start(), m.end()):
                continue
            num_part = m.group(1)
            suf_part = m.group(2) or ""
            full_start, full_end = m.start(), m.end()
            num_end = m.end(1)

            # Skip obvious phone numbers (10-11 consecutive digits) or dates like 12.05.2024
            raw_digits = re.sub(r"\D", "", num_part)
            if len(raw_digits) >= 10:
                continue

            full_span = text[full_start:full_end]
            val_full = parse_numeric_value(num_part, suf_part)

            def add_cand(s_start, s_end, suf_s, is_var=False):
                sp = text[s_start:s_end]
                key = (s_start, s_end)
                if not sp or key in seen_spans:
                    return
                seen_spans.add(key)
                cands.append(
                    Candidate(
                        span=sp,
                        msg_idx=msg_idx,
                        total_msgs=total_msgs,
                        buyer_msg_idx=b_idx,
                        total_buyer_msgs=total_buyer_msgs,
                        start=s_start,
                        end=s_end,
                        msg_text=text,
                        num_value=parse_numeric_value(num_part, suf_s),
                        has_digit=True,
                        has_suffix=bool(suf_s),
                        is_variant=is_var,
                    )
                )

            # Primary candidate (full match)
            add_cand(full_start, full_end, suf_part, is_var=False)

            # If suffix has both magnitude + currency (e.g. "1 млн р", "280 тыс р"), also add magnitude-only variant
            if m.group("mag") and m.group("cur"):
                mag_end = m.end("mag")
                add_cand(full_start, mag_end, m.group("mag"), is_var=True)
            if m.group("tr1") and m.group("tr2"):
                add_cand(full_start, m.end("tr1"), m.group("tr1"), is_var=True)

            # If suffix has trailing dot (e.g. "тыс." or "т.р." or "руб." or "р."), also add without trailing dot
            if suf_part.endswith("."):
                add_cand(full_start, full_end - 1, suf_part[:-1], is_var=True)

            # If suffix ends with /мес or /месяц, also add without /мес(яц)
            m_mes = re.search(r"[ \u00a0\u202f]*/мес(?:яц)?$", suf_part, re.IGNORECASE)
            if m_mes and m_mes.start() > 0:
                add_cand(full_start, num_end + m_mes.start(), suf_part[:m_mes.start()], is_var=True)

            # If suffix is present, also consider bare number when suffix could be next word or excluded by annotator
            if suf_part:
                suf_stripped = suf_part.strip().lower()
                if suf_stripped in ("м", "м.", "m", "т", "т.", "t", "р", "р.", "p", "к", "k", "нал", "/мес"):
                    add_cand(full_start, num_end, "", is_var=True)

        # 1b. Compound million + thousands candidates (e.g. "1 млн 50", "2м 400", "миллион 100")
        for m in COMPOUND_MLN_RE.finditer(text):
            s_start, s_end = m.start(), m.end()
            key = (s_start, s_end)
            if key not in seen_spans:
                seen_spans.add(key)
                sp = text[s_start:s_end]
                # Estimate numeric value: e.g. "2м 400" -> 2_400_000
                nums = re.findall(r"\d+(?:[.,]\d+)?", sp)
                if len(nums) >= 2:
                    v1 = float(nums[0].replace(",", ".")) * 1_000_000
                    v2 = float(nums[1].replace(",", ".")) * 1_000
                    val = v1 + v2
                elif len(nums) == 1:
                    val = 1_000_000 + float(nums[0].replace(",", ".")) * 1_000
                else:
                    val = 1_000_000.0
                cands.append(
                    Candidate(
                        span=sp,
                        msg_idx=msg_idx,
                        total_msgs=total_msgs,
                        buyer_msg_idx=b_idx,
                        total_buyer_msgs=total_buyer_msgs,
                        start=s_start,
                        end=s_end,
                        msg_text=text,
                        num_value=val,
                        has_digit=any(ch.isdigit() for ch in sp),
                        has_suffix=True,
                        is_variant=False,
                    )
                )

        # 1c. Prefix magnitude + number (e.g. "тысяч 5", "тыс 10")
        for m in PREFIX_MAG_RE.finditer(text):
            if _overlaps_pii(m.start(), m.end()):
                continue
            s_start, s_end = m.start(), m.end()
            key = (s_start, s_end)
            if key not in seen_spans:
                seen_spans.add(key)
                sp = text[s_start:s_end]
                nums = re.findall(r"\d+(?:[.,]\d+)?", sp)
                base_v = float(nums[0].replace(",", ".")) if nums else 1.0
                mult = 1_000_000.0 if ("милл" in sp.lower() or "млн" in sp.lower()) else 1_000.0
                cands.append(
                    Candidate(
                        span=sp,
                        msg_idx=msg_idx,
                        total_msgs=total_msgs,
                        buyer_msg_idx=b_idx,
                        total_buyer_msgs=total_buyer_msgs,
                        start=s_start,
                        end=s_end,
                        msg_text=text,
                        num_value=base_v * mult,
                        has_digit=True,
                        has_suffix=True,
                        is_variant=True,
                    )
                )

        # 2. Word-based candidates
        for m in WORD_CAND_RE.finditer(text):
            s_start, s_end = m.start(), m.end()
            key = (s_start, s_end)
            if key not in seen_spans:
                seen_spans.add(key)
                sp = text[s_start:s_end]
                cands.append(
                    Candidate(
                        span=sp,
                        msg_idx=msg_idx,
                        total_msgs=total_msgs,
                        buyer_msg_idx=b_idx,
                        total_buyer_msgs=total_buyer_msgs,
                        start=s_start,
                        end=s_end,
                        msg_text=text,
                        num_value=parse_word_value(sp),
                        has_digit=False,
                        has_suffix=True,
                        is_variant=False,
                    )
                )

        for m in STANDALONE_WORD_PRICE_RE.finditer(text):
            s_start, s_end = m.start(1), m.end(1)
            key = (s_start, s_end)
            if key not in seen_spans:
                seen_spans.add(key)
                sp = text[s_start:s_end]
                cands.append(
                    Candidate(
                        span=sp,
                        msg_idx=msg_idx,
                        total_msgs=total_msgs,
                        buyer_msg_idx=b_idx,
                        total_buyer_msgs=total_buyer_msgs,
                        start=s_start,
                        end=s_end,
                        msg_text=text,
                        num_value=parse_word_value(sp),
                        has_digit=False,
                        has_suffix=False,
                        is_variant=True,
                    )
                )

    return cands


if __name__ == "__main__":
    import csv, json
    from collections import Counter

    for split in ("train", "val"):
        with open(f"avito_price/data/{split}.csv", "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        tot_pos = 0
        hit_pos = 0
        tot_cands = 0
        missed = []
        by_v_tot = Counter()
        by_v_hit = Counter()
        for r in rows:
            msgs = json.loads(r["payload"])
            cands = extract_candidates(msgs)
            tot_cands += len(cands)
            t = r["target"]
            if t == "NONE":
                continue
            tot_pos += 1
            by_v_tot[r["vertical"]] += 1
            spans = {c.span for c in cands}
            if t in spans:
                hit_pos += 1
                by_v_hit[r["vertical"]] += 1
            else:
                if len(missed) < 30:
                    missed.append((r["vertical"], t, [c.span for c in cands[:12]]))
        print(f"=== {split}: exact candidate recall = {hit_pos}/{tot_pos} ({hit_pos/tot_pos*100:.2f}%), avg cands/chat = {tot_cands/len(rows):.2f} ===")
        for v in sorted(by_v_tot):
            print(f"  {v:10s}: {by_v_hit[v]}/{by_v_tot[v]} ({by_v_hit[v]/by_v_tot[v]*100:.2f}%)")
        if split == "val":
            print("Sample missed on val:")
            for v, t, sp in missed[:20]:
                print(f"  [{v:9s}] target={t!r:22s} | extracted={sp}")
