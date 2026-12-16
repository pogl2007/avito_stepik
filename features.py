import json
import math
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from candidates import Candidate, DIGIT_CAND_RE, extract_candidates, parse_numeric_value

VERTICAL_TO_ID = {"Goods": 0, "Transport": 1, "Realty": 2, "Services": 3}

# Positive price-offer cue patterns
POS_LEFT_RE = re.compile(
    r"(?:^|[\s,;.!?(\n])(за|до|максимум|макс\.?|бюджет|отдам|заберу|готов\w*|предлож\w*|дам|"
    r"могу|потяну|уступит\w*|отдадит\w*|скинет\w*\s+до|торг\s+до|в\s+пределах|в\s+приделах|"
    r"рассмотрит\w*|рассчитыва\w*|располага\w*|есть\s+только|на\s+руках|край|потолок|"
    r"предлагаю|куплю|возьму|сниму|цена|ценник|стоимость|около|примерно|ориентир\w*)\s*$",
    re.IGNORECASE,
)
POS_RIGHT_RE = re.compile(
    r"^\s*(?:отдадит\w*|уступит\w*|заберу|готов\w*|норм|пойдет|пойдёт|реально|возможно|"
    r"рассмотрит\w*|согласн\w*|договоримся|максимум|край|бюджет|потолок|наличк\w*|налом|"
    r"сразу|сегодня|завтра|приеду|оформлю|переведу|куплю|возьму|\?)",
    re.IGNORECASE,
)

# Anti-price / trap patterns
DISCOUNT_RE = re.compile(
    r"(?:скидк\w*|скинут\w*|скинет\w*|минус|дешевле\s+на|уступит\w*\s+на|%|процент\w*|торг\s+на)",
    re.IGNORECASE,
)
DELIVERY_RE = re.compile(
    r"(?:доставк\w*|сдэк|почт\w*|пересыл\w*|курьер\w*|авито\s+доставк\w*|отправк\w*|логистик\w*|такси)",
    re.IGNORECASE,
)
EXCHANGE_RE = re.compile(
    r"(?:доплат\w*|обмен\w*|поменя\w*|бартер|с\s+моей|с\s+вашей)",
    re.IGNORECASE,
)
NEGATION_RE = re.compile(
    r"(?:дорого\w*|много\b|не\s+готов\w*|не\s+могу|не\s+потяну|не\s+устраива\w*|высокая|завышен\w*|перебор)",
    re.IGNORECASE,
)
NON_PRICE_UNIT_AFTER_RE = re.compile(
    r"^\s*(?:км|м2|м²|кв\.?\s*м|кв\.?|см|мм|кг|гр\.?|г\b|л\.?(?![а-яё])|литр\w*|гб|gb|тб|tb|мб|mb|"
    r"дюйм\w*|шт\.?|штук\w*|чел\.?|человек\w*|час\w*|мин\.?|минут\w*|сек\.?|дн\w*|день|недел\w*|"
    r"месяц\w*|мес\b|лет|год\w*|г\.|этаж\w*|комн\w*|сот\w*|га\b|л\.?\s*с\.?|лс\b|квт|вт\b|вольт|"
    r"ампер|об\b|размер\w*|пробег\w*|влад\w*|дтп|двер\w*|мест\w*|цилиндр\w*|класс\w*|сери\w*|"
    r"поколен\w*|проб\w*|карат|мг|мл\b|ватт|герц|hz|ghz|mhz|mp|мп|mah|мач|кВт|соток|сотки|квм)",
    re.IGNORECASE,
)
NON_PRICE_BEFORE_RE = re.compile(
    r"(?:пробег|год|размер|рост|вес|возраст|этаж|комнат|площад\w*|объем|объём|мощност\w*|"
    r"диаметр|длин\w*|ширин\w*|высот\w*|глубин\w*|толщин\w*|модел\w*|верси\w*|артикул|"
    r"номер|тел\.?|телефон|квартира|кв\.|дом|корпус|строение|офис|каб\.|индекс|серия|"
    r"в\s+|на\s+срок|через\s+|с\s+|по\s+адресу|ул\.|улица)\s*$",
    re.IGNORECASE,
)
RANGE_BEFORE_RE = re.compile(r"(?:\d\s*[-–—]\s*|от\s+\d[\d\s.,]*\s+до\s+)$", re.IGNORECASE)
RANGE_AFTER_RE = re.compile(r"^\s*(?:[-–—]\s*\d|до\s+\d)", re.IGNORECASE)

SELLER_BUDGET_Q_RE = re.compile(
    r"(?:бюджет|предлагай\w*|ваша\s+цена|ваше\s+предлож|за\s+сколько|сколько\s+готов|какую\s+цену|торг)",
    re.IGNORECASE,
)
# Reverse-role / buyout (выкуп авто, скупка): buyer is pitching an item TO the seller!
BUYOUT_BUYER_RE = re.compile(
    r"(?:интересно\?|за\s+сколько\s+(?:возьм|забер|купи)|вам\s+не\s+нуж|выкупает|скупает|"
    r"оцените|сколько\s+дадите|продам\s+сво|на\s+выкуп|не\s+на\s+ходу|битая|битый)",
    re.IGNORECASE,
)
BUYOUT_SELLER_RE = re.compile(
    r"(?:сколько\s+хотите|ваша\s+цена\?|пришлите\s+фото|скиньте\s+фото|гос\s*номер|вин\b|vin\b|"
    r"какой\s+пробег|состояние\s+кузова|за\s+обе\s+\d|откажусь)",
    re.IGNORECASE,
)
# Buyer quoting/questioning the listing's price rather than offering their own
LISTING_QUOTE_RE = re.compile(
    r"(?:написано|указан\w*|в\s+объявлени\w*|объявление\s+фейк|фейк\?|чем\s+аргументирован\w*|"
    r"почему\s+такая\s+цена|это\s+цена\s+за|цена\s+в\s+какой\s+валюте|сумма\s+за\s+\d|цена\s+актуальн\w*)",
    re.IGNORECASE,
)
TIME_MEET_LEFT_RE = re.compile(r"(?:после|к|в|с|около|часов\s+в)\s*$", re.IGNORECASE)
TIME_MEET_RIGHT_RE = re.compile(
    r"^\s*(?:сегодня|завтра|вечера|утра|дня|час\w*|посмотреть|приех\w*|заех\w*|подойт\w*|глянуть)",
    re.IGNORECASE,
)
CURRENCY_AFTER_RE = re.compile(
    r"^\s*(?:₽|руб\w*|тыс\w*|тыщ\w*|млн\w*|миллион\w*|лям\w*|т\.?\s*р\.?|тр\b|р\.?\b|к\b|k\b|\$|€)",
    re.IGNORECASE,
)


def _infer_ruble_value(val: float, vertical: str, has_suffix: bool, has_mln: bool, has_tys: bool, has_k: bool) -> float:
    """Normalize shorthand prices (e.g. '1050' in Transport -> 1_050_000, '28' -> 28_000) for accurate max comparison."""
    if val <= 0:
        return 0.0
    if has_mln or has_tys or has_k:
        return val
    if vertical == "Transport":
        if 1.0 <= val < 25.0 and (val != int(val)):
            return val * 1_000_000.0
        if 30.0 <= val <= 9999.0:
            return val * 1_000.0
    elif vertical == "Realty":
        if 1.0 <= val < 50.0 and (val != int(val)):
            return val * 1_000_000.0
        if 20.0 <= val <= 9999.0:
            return val * 1_000.0
    return val


def _extract_seller_numbers(messages: List[dict], before_msg_idx: int) -> List[float]:
    nums: List[float] = []
    for i in range(before_msg_idx):
        if messages[i]["side"]:
            for m in DIGIT_CAND_RE.finditer(messages[i]["text"]):
                raw_d = re.sub(r"\D", "", m.group(1))
                if len(raw_d) >= 10:
                    continue
                val = parse_numeric_value(m.group(1), m.group(2) or "")
                if val > 0:
                    nums.append(val)
    return nums


def _extract_all_seller_numbers(messages: List[dict]) -> List[float]:
    return _extract_seller_numbers(messages, len(messages))


def _prev_seller_text(messages: List[dict], msg_idx: int) -> str:
    parts = []
    for i in range(msg_idx - 1, -1, -1):
        if messages[i]["side"]:
            parts.append(messages[i]["text"])
            if len(parts) >= 2:
                break
    return " ".join(reversed(parts))


def _next_seller_text(messages: List[dict], msg_idx: int) -> str:
    for i in range(msg_idx + 1, len(messages)):
        if messages[i]["side"]:
            return messages[i]["text"]
    return ""


def build_datasets(rows: List[dict], has_target: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build:
      1) cand_df: one row per extracted candidate span, with domain/context features & text views
      2) chat_df: one row per dialogue, with dialogue-level text & metadata
    """
    cand_records: List[dict] = []
    chat_records: List[dict] = []

    for row_idx, r in enumerate(rows):
        chat_id = r["chat_id"]
        vertical = r["vertical"]
        v_id = VERTICAL_TO_ID[vertical]
        msgs = json.loads(r["payload"])
        target = r["target"] if has_target else None

        buyer_msgs = [m["text"] for m in msgs if not m["side"]]
        seller_msgs = [m["text"] for m in msgs if m["side"]]
        buyer_all_text = " \n ".join(buyer_msgs)
        seller_all_text = " \n ".join(seller_msgs)
        full_text = " \n ".join(("S: " if m["side"] else "B: ") + m["text"] for m in msgs)

        cands = extract_candidates(msgs)
        all_seller_nums = _extract_all_seller_numbers(msgs)
        max_seller_num = max(all_seller_nums) if all_seller_nums else 0.0

        chat_records.append(
            {
                "chat_id": chat_id,
                "vertical": vertical,
                "vertical_id": v_id,
                "num_msgs": len(msgs),
                "num_buyer_msgs": len(buyer_msgs),
                "num_seller_msgs": len(seller_msgs),
                "num_cands": len(cands),
                "buyer_chars": len(buyer_all_text),
                "seller_chars": len(seller_all_text),
                "buyer_all_text": buyer_all_text,
                "full_text": full_text,
                "target": target if has_target else "",
                "has_price": int(target != "NONE") if has_target else -1,
            }
        )

        if not cands:
            continue

        # Precompute dialogue-level candidate statistics
        vals = [c.num_value for c in cands]
        max_val = max(vals) if vals else 0.0
        min_val = min(vals) if vals else 0.0
        unique_vals_sorted = sorted(set(vals), reverse=True)
        val_to_rank = {v: i for i, v in enumerate(unique_vals_sorted)}

        inferred_vals = []
        for c in cands:
            sl = c.span.lower()
            hk = bool(re.search(r"[кk](?![а-яёa-z])", sl))
            ht = bool(re.search(r"тыс|тыщ|т\.?\s*р|тр(?![а-яёa-z])|\bт\.?$", sl))
            hm = bool(re.search(r"млн|милл|мил|мл\b|лям|\bм\.?$", sl))
            inferred_vals.append(_infer_ruble_value(c.num_value, vertical, c.has_suffix, hm, ht, hk))
        max_inf_val = max(inferred_vals) if inferred_vals else 0.0
        unique_inf_sorted = sorted(set(inferred_vals), reverse=True)
        inf_to_rank = {v: i for i, v in enumerate(unique_inf_sorted)}

        is_buyout_buyer = int(bool(BUYOUT_BUYER_RE.search(buyer_all_text)))
        is_buyout_seller = int(bool(BUYOUT_SELLER_RE.search(seller_all_text)))
        is_buyout_both = int(is_buyout_buyer and is_buyout_seller)
        listing_quote_chat = int(bool(LISTING_QUOTE_RE.search(buyer_all_text)))
        span_counts: Dict[str, int] = {}
        start_lengths: Dict[Tuple[int, int], List[int]] = {}
        for c in cands:
            span_counts[c.span] = span_counts.get(c.span, 0) + 1
            start_lengths.setdefault((c.msg_idx, c.start), []).append(len(c.span))

        # Per-message candidate counts
        msg_cand_counts: Dict[int, int] = {}
        for c in cands:
            msg_cand_counts[c.msg_idx] = msg_cand_counts.get(c.msg_idx, 0) + 1

        for c_idx, c in enumerate(cands):
            txt = c.msg_text
            left_60 = txt[max(0, c.start - 60) : c.start]
            right_60 = txt[c.end : min(len(txt), c.end + 60)]
            left_25 = txt[max(0, c.start - 25) : c.start]
            right_25 = txt[c.end : min(len(txt), c.end + 25)]
            window_80 = left_60[-40:] + " <CAND> " + right_60[:40]
            masked_msg = txt[: c.start] + " <CAND> " + txt[c.end :]
            prev_s = _prev_seller_text(msgs, c.msg_idx)
            next_s = _next_seller_text(msgs, c.msg_idx)

            prev_seller_nums = _extract_seller_numbers(msgs, c.msg_idx)
            prev_max_s = max(prev_seller_nums) if prev_seller_nums else 0.0

            # Raw digits & numeric shape
            raw_digits = re.sub(r"\D", "", c.span)
            n_digits = len(raw_digits)
            try:
                raw_num = float(raw_digits) if raw_digits else 0.0
            except ValueError:
                raw_num = 0.0

            sp_low = c.span.lower()
            has_k = int(bool(re.search(r"[кk](?![а-яёa-z])", sp_low)))
            has_tys = int(bool(re.search(r"тыс|тыщ|т\.?\s*р|тр(?![а-яёa-z])|\bт\.?$", sp_low)))
            has_mln = int(bool(re.search(r"млн|милл|мил|мл\b|лям|\bм\.?$", sp_low)))
            has_rub = int(bool(re.search(r"₽|руб|\bр\.?$", sp_low)))
            has_space_sep = int(bool(re.search(r"\d[ \u00a0\u202f]\d", c.span)))
            has_dot = int("." in c.span)
            has_comma = int("," in c.span)
            ends_dot = int(c.span.endswith("."))
            ends_ruble_sign = int(c.span.endswith("₽"))

            # Boundary character checks
            ch_before = txt[c.start - 1] if c.start > 0 else ""
            ch_after = txt[c.end] if c.end < len(txt) else ""
            is_time_or_ratio = int(ch_before == ":" or ch_after == ":")
            is_date_like = int(
                bool(re.match(r"^\d{1,2}\.\d{1,2}(\.\d{2,4})?$", c.span))
                or (ch_before == "." and c.start >= 2 and txt[c.start - 2].isdigit())
                or (ch_after == "." and c.end + 1 < len(txt) and txt[c.end + 1].isdigit())
            )
            is_year_like = int(1950 <= c.num_value <= 2027 and not c.has_suffix and n_digits == 4)

            # Overlap / variant sibling features
            same_start_lens = start_lengths[(c.msg_idx, c.start)]
            has_longer_same_start = int(max(same_start_lens) > len(c.span))
            has_shorter_same_start = int(min(same_start_lens) < len(c.span))

            # Check if same numeric value appeared in seller's previous messages
            in_prev_seller_exact = int(
                any(abs(c.num_value - sn) < 1e-6 or (sn > 0 and abs(c.num_value * 1000 - sn) < 1e-6) for sn in prev_seller_nums)
            )

            # Ratios to seller price
            ratio_prev_s = (c.num_value / prev_max_s) if prev_max_s > 0 else -1.0
            ratio_all_s = (c.num_value / max_seller_num) if max_seller_num > 0 else -1.0
            # Also check 1000x scaled ratio (buyer says "12" when seller said "14000")
            ratio_prev_s_k = (c.num_value * 1000 / prev_max_s) if (prev_max_s > 0 and c.num_value < 10000) else -1.0

            is_counter_offer_ratio = int(
                (0.25 <= ratio_prev_s <= 1.05) or (0.25 <= ratio_prev_s_k <= 1.05)
            )

            # Context regex signals
            pos_left = int(bool(POS_LEFT_RE.search(left_25)))
            pos_right = int(bool(POS_RIGHT_RE.search(right_25)))
            disc_near = int(bool(DISCOUNT_RE.search(left_25 + " " + right_25)))
            disc_msg = int(bool(DISCOUNT_RE.search(txt)))
            deliv_near = int(bool(DELIVERY_RE.search(left_25 + " " + right_25)))
            deliv_msg = int(bool(DELIVERY_RE.search(txt)))
            exch_near = int(bool(EXCHANGE_RE.search(left_25 + " " + right_25)))
            exch_msg = int(bool(EXCHANGE_RE.search(txt)))
            neg_near = int(bool(NEGATION_RE.search(left_25 + " " + right_25)))
            non_price_after = int(bool(NON_PRICE_UNIT_AFTER_RE.search(right_25)))
            non_price_before = int(bool(NON_PRICE_BEFORE_RE.search(left_25)))
            is_range_upper = int(bool(RANGE_BEFORE_RE.search(left_25)))
            is_range_lower = int(bool(RANGE_AFTER_RE.search(right_25)))
            seller_asked_budget = int(bool(SELLER_BUDGET_Q_RE.search(prev_s)))
            currency_after = int(bool(CURRENCY_AFTER_RE.search(right_25)))

            # Roundness features
            is_int = int(abs(c.num_value - round(c.num_value)) < 1e-6)
            div_1000 = int(is_int and c.num_value >= 1000 and int(round(c.num_value)) % 1000 == 0)
            div_500 = int(is_int and c.num_value >= 500 and int(round(c.num_value)) % 500 == 0)
            div_100 = int(is_int and c.num_value >= 100 and int(round(c.num_value)) % 100 == 0)
            div_50 = int(is_int and c.num_value >= 50 and int(round(c.num_value)) % 50 == 0)
            div_10 = int(is_int and c.num_value >= 10 and int(round(c.num_value)) % 10 == 0)

            inf_val = inferred_vals[c_idx]
            large_num_with_mag = int(raw_num >= 10000 and (has_tys or has_mln or has_k))
            listing_quote_msg = int(bool(LISTING_QUOTE_RE.search(txt)))
            is_time_meeting = int(
                1 <= c.num_value <= 24
                and not c.has_suffix
                and (bool(TIME_MEET_LEFT_RE.search(left_25)) and bool(TIME_MEET_RIGHT_RE.search(right_25)))
            )
            starts_with_word = int(bool(c.span) and c.span[0].isalpha())

            label = int(c.span == target) if has_target else -1

            cand_records.append(
                {
                    "chat_id": chat_id,
                    "vertical": vertical,
                    "vertical_id": v_id,
                    "span": c.span,
                    "label": label,
                    # Numeric & span shape
                    "log_val": math.log1p(max(c.num_value, 0.0)),
                    "num_value": c.num_value,
                    "log_inf_val": math.log1p(max(inf_val, 0.0)),
                    "inf_val_rank_desc": inf_to_rank[inf_val],
                    "is_max_inf_val": int(inf_val == max_inf_val),
                    "inf_val_ratio_to_max": inf_val / max_inf_val if max_inf_val > 0 else 0.0,
                    "large_num_with_mag": large_num_with_mag,
                    "is_buyout_buyer": is_buyout_buyer,
                    "is_buyout_seller": is_buyout_seller,
                    "is_buyout_both": is_buyout_both,
                    "listing_quote_chat": listing_quote_chat,
                    "listing_quote_msg": listing_quote_msg,
                    "is_time_meeting": is_time_meeting,
                    "starts_with_word": starts_with_word,
                    "log_raw_num": math.log1p(max(raw_num, 0.0)),
                    "n_digits": n_digits,
                    "span_len": len(c.span),
                    "has_digit": int(c.has_digit),
                    "has_suffix": int(c.has_suffix),
                    "is_variant": int(c.is_variant),
                    "has_k": has_k,
                    "has_tys": has_tys,
                    "has_mln": has_mln,
                    "has_rub": has_rub,
                    "has_space_sep": has_space_sep,
                    "has_dot": has_dot,
                    "has_comma": has_comma,
                    "ends_dot": ends_dot,
                    "ends_ruble_sign": ends_ruble_sign,
                    "is_int": is_int,
                    "div_1000": div_1000,
                    "div_500": div_500,
                    "div_100": div_100,
                    "div_50": div_50,
                    "div_10": div_10,
                    # Boundary & sibling features
                    "ch_before_is_space": int(ch_before.isspace() or ch_before == ""),
                    "ch_after_is_space": int(ch_after.isspace() or ch_after == ""),
                    "ch_after_is_qmark": int(ch_after == "?"),
                    "ch_after_is_punct": int(ch_after in ".,!?;:)\n" or ch_after == ""),
                    "ch_after_is_letter": int(ch_after.isalpha()),
                    "ch_after_is_dot": int(ch_after == "."),
                    "has_longer_same_start": has_longer_same_start,
                    "has_shorter_same_start": has_shorter_same_start,
                    "currency_after": currency_after,
                    # Position & dialogue structure
                    "msg_idx": c.msg_idx,
                    "total_msgs": c.total_msgs,
                    "msg_pos_rel": c.msg_idx / max(c.total_msgs - 1, 1),
                    "buyer_msg_idx": c.buyer_msg_idx,
                    "total_buyer_msgs": c.total_buyer_msgs,
                    "buyer_pos_rel": c.buyer_msg_idx / max(c.total_buyer_msgs - 1, 1),
                    "is_first_buyer_msg": int(c.buyer_msg_idx == 0),
                    "is_last_buyer_msg": int(c.buyer_msg_idx == c.total_buyer_msgs - 1),
                    "cand_pos_in_msg": c.start / max(len(txt), 1),
                    "msg_len": len(txt),
                    "msg_is_only_cand": int(len(txt.strip()) <= len(c.span) + 3),
                    "msg_has_qmark": int("?" in txt),
                    "msg_cand_count": msg_cand_counts[c.msg_idx],
                    "num_cands_in_chat": len(cands),
                    "num_unique_vals": len(unique_vals_sorted),
                    "span_count_in_chat": span_counts[c.span],
                    "cand_idx_in_chat": c_idx,
                    "cand_idx_rel": c_idx / max(len(cands) - 1, 1),
                    # Cross-candidate numeric ranking
                    "val_rank_desc": val_to_rank[c.num_value],
                    "is_max_val": int(c.num_value == max_val),
                    "is_min_val": int(c.num_value == min_val),
                    "val_ratio_to_max": c.num_value / max_val if max_val > 0 else 0.0,
                    "log_val_diff_max": math.log1p(max(max_val, 0.0)) - math.log1p(max(c.num_value, 0.0)),
                    # Seller interaction features
                    "num_seller_msgs": len(seller_msgs),
                    "seller_has_num": int(max_seller_num > 0),
                    "log_prev_seller_max": math.log1p(prev_max_s),
                    "log_all_seller_max": math.log1p(max_seller_num),
                    "ratio_prev_s": min(ratio_prev_s, 10.0),
                    "ratio_all_s": min(ratio_all_s, 10.0),
                    "ratio_prev_s_k": min(ratio_prev_s_k, 10.0),
                    "is_counter_offer_ratio": is_counter_offer_ratio,
                    "in_prev_seller_exact": in_prev_seller_exact,
                    "seller_asked_budget": seller_asked_budget,
                    # Context cues & traps
                    "pos_left": pos_left,
                    "pos_right": pos_right,
                    "disc_near": disc_near,
                    "disc_msg": disc_msg,
                    "deliv_near": deliv_near,
                    "deliv_msg": deliv_msg,
                    "exch_near": exch_near,
                    "exch_msg": exch_msg,
                    "neg_near": neg_near,
                    "non_price_after": non_price_after,
                    "non_price_before": non_price_before,
                    "is_range_upper": is_range_upper,
                    "is_range_lower": is_range_lower,
                    "is_time_or_ratio": is_time_or_ratio,
                    "is_date_like": is_date_like,
                    "is_year_like": is_year_like,
                    # Text views for TF-IDF OOF models
                    "left_ctx": left_60,
                    "right_ctx": right_60,
                    "window_ctx": f"[{vertical}] " + window_80,
                    "masked_msg": f"[{vertical}] " + masked_msg,
                    "prev_seller_msg": f"[{vertical}] " + prev_s[:200],
                    "next_seller_msg": next_s[:150],
                }
            )

    cand_df = pd.DataFrame(cand_records)
    chat_df = pd.DataFrame(chat_records)
    return cand_df, chat_df
