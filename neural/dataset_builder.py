"""
Dataset builder for Qwen2.5-3B-Instruct LoRA SFT, verifiable DPO preference pairs,
and Best-Fit sequence packing statistics.

Key design choices:
1. Candidate-grounded instruction format preserves character-level span fidelity
   required by the exact-match Macro-F1 metric across 4 verticals.
2. Stratified curation retains 100% of candidate-bearing train dialogs (all positives
   and all numeric hard negatives) + a balanced 1,500-dialog slice of 0-candidate
   negatives + verified GigaChat synthetic Services hard cases.
3. Automatic DPO preference pair mining (`chosen` vs `rejected`) from multi-candidate
   and hard-negative dialogs without manual annotation noise.
4. Best-Fit Decreasing (BFD) token length packing benchmark vs naive padding.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from candidates import Candidate, extract_candidates

SYSTEM_PROMPT = (
    "Ты система точного извлечения максимальной цены покупателя из диалога объявления.\n"
    "Правила:\n"
    "1. Извлеки ТОЧНУЮ подстроку (символ в символ) максимальной суммы, которую покупатель "
    "(реплики [Покупатель]) сам предложил или обозначил как свой максимальный бюджет.\n"
    "2. Если покупатель только спрашивает цену, цитирует/переспрашивает цену продавца без встречного "
    "предложения, называет неценовые числа (размеры, площадь, время, дату, количество), либо сам продаёт "
    "вещь скупщику (выкуп/скупка в Services) — верни \"NONE\".\n"
    "3. Ответь СТРОГО валидным JSON-объектом формата: {\"target_price\": \"...\"}."
)

NUMBER_WORD_CHECK_RE = re.compile(
    r"\d|(?:тысяч|тыс|тыщ|миллион|млн|лям|сотк|сотен|сотн|косар|штук|полтор|двест|трист|четырест|пятьсот)",
    re.IGNORECASE,
)


def format_dialog_messages(messages: List[Dict[str, Any]], max_chars: int = 1750) -> str:
    """Format JSON messages into compact [Покупатель]/[Продавец] transcript preserving all buyer turns."""
    lines: List[str] = []
    for m in messages:
        role = "Продавец" if m.get("side") else "Покупатель"
        txt = re.sub(r"[ \t]+", " ", str(m.get("text", "")).strip())
        txt = re.sub(r"\n{3,}", "\n\n", txt)
        if not m.get("side"):
            # Keep buyer turns intact up to generous cap
            if len(txt) > 550:
                txt = txt[:275] + " ... " + txt[-260:]
        else:
            # Trim long seller boilerplate (e.g. terms of rent/pricelist)
            if len(txt) > 260:
                txt = txt[:160] + " ... " + txt[-90:]
        lines.append(f"[{role}]: {txt}")

    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined

    # If still long, keep first turn + last turns where final price bargaining occurs
    head = lines[0]
    tail_acc: List[str] = []
    budget = max_chars - len(head) - 25
    for ln in reversed(lines[1:]):
        if sum(len(x) + 1 for x in tail_acc) + len(ln) <= budget:
            tail_acc.append(ln)
        elif ln.startswith("[Покупатель]:") and sum(len(x) + 1 for x in tail_acc) < budget + 200:
            tail_acc.append(ln[:200])
    tail_acc.reverse()
    return head + "\n...\n" + "\n".join(tail_acc)


def unique_ordered_spans(cands: Iterable[Candidate], limit: int = 14) -> List[str]:
    seen = set()
    out: List[str] = []
    for c in cands:
        if c.span not in seen:
            seen.add(c.span)
            out.append(c.span)
            if len(out) >= limit:
                break
    return out


def build_user_prompt(vertical: str, messages: List[Dict[str, Any]], cand_spans: List[str]) -> str:
    dialog_str = format_dialog_messages(messages)
    cands_json = json.dumps(cand_spans, ensure_ascii=False)
    return (
        f"Вертикаль: {vertical}\n"
        f"Диалог:\n{dialog_str}\n\n"
        f"Кандидаты из реплик покупателя: {cands_json}\n"
        f"Верни JSON с полем target_price."
    )


def format_target_json(target: str) -> str:
    clean_t = target if (target and target != "nan") else "NONE"
    return json.dumps({"target_price": clean_t}, ensure_ascii=False)


def dialog_needs_llm(messages: List[Dict[str, Any]], cands: List[Candidate]) -> bool:
    """Fast pre-filter: if buyer has 0 candidates AND 0 digits/number stems, output is deterministically NONE."""
    if cands:
        return True
    for m in messages:
        if not m.get("side") and NUMBER_WORD_CHECK_RE.search(str(m.get("text", ""))):
            return True
    return False


def snap_prediction_to_buyer_text(pred_span: str, messages: List[Dict[str, Any]], cand_spans: List[str]) -> str:
    """Ensure predicted non-NONE span matches exact character encoding (e.g. NBSP \\u00a0) in buyer turns."""
    if not pred_span or pred_span.strip().upper() == "NONE":
        return "NONE"
    s = pred_span.strip()
    buyer_texts = [str(m.get("text", "")) for m in messages if not m.get("side")]

    # 1. Exact match in buyer text
    if any(s in bt for bt in buyer_texts):
        return s

    # 2. Whitespace-normalized match against extracted candidates first
    def _norm_ws(x: str) -> str:
        return re.sub(r"[\s\u00a0\u202f]+", " ", x).strip().lower()

    s_norm = _norm_ws(s)
    for cs in cand_spans:
        if _norm_ws(cs) == s_norm:
            return cs

    # 3. Regex whitespace-tolerant search inside buyer messages
    tokens = [re.escape(tok) for tok in re.split(r"[\s\u00a0\u202f]+", s) if tok]
    if tokens:
        pat = re.compile(r"[\s\u00a0\u202f]+".join(tokens), re.IGNORECASE)
        for bt in buyer_texts:
            m = pat.search(bt)
            if m:
                return bt[m.start() : m.end()]

    return "NONE"


def parse_llm_json_output(raw_text: str) -> str:
    """Robustly parse `target_price` from model output JSON."""
    txt = raw_text.strip()
    if "```" in txt:
        m = re.search(r"```(?:json)?\s*(.*?)```", txt, re.DOTALL | re.IGNORECASE)
        if m:
            txt = m.group(1).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            val = obj.get("target_price", "NONE")
            return str(val).strip() if val is not None else "NONE"
        except Exception:
            pass
    m_kv = re.search(r'"target_price"\s*:\s*"([^"]*)"', txt)
    if m_kv:
        return m_kv.group(1).strip() or "NONE"
    return "NONE"


def best_fit_pack_lengths(lengths: List[int], max_seq_len: int = 1024) -> Dict[str, float]:
    """
    Best-Fit Decreasing (BFD) sequence packing algorithm benchmarked against naive padding.
    Demonstrates sequence packing efficiency without cross-contamination truncation.
    """
    clipped = [min(L, max_seq_len) for L in lengths if L > 0]
    if not clipped:
        return {"num_items": 0, "num_bins": 0, "packing_efficiency": 0.0, "naive_efficiency": 0.0}

    total_tokens = sum(clipped)
    naive_capacity = len(clipped) * max_seq_len
    naive_eff = total_tokens / naive_capacity

    # Best-Fit Decreasing using bucketed free-space tracking
    sorted_lens = sorted(clipped, reverse=True)
    bins_remaining: List[int] = []
    for L in sorted_lens:
        best_idx = -1
        best_rem = max_seq_len + 1
        # Scan active open bins for tightest fit (cap linear scan window for speed on 20k items)
        scan_start = max(0, len(bins_remaining) - 512)
        for idx in range(scan_start, len(bins_remaining)):
            rem = bins_remaining[idx]
            if L <= rem < best_rem:
                best_rem = rem
                best_idx = idx
                if rem == L:
                    break
        if best_idx != -1:
            bins_remaining[best_idx] -= L
        else:
            bins_remaining.append(max_seq_len - L)

    packed_capacity = len(bins_remaining) * max_seq_len
    packed_eff = total_tokens / packed_capacity
    return {
        "num_items": len(clipped),
        "max_seq_len": max_seq_len,
        "total_tokens_est": total_tokens,
        "naive_batches": len(clipped),
        "packed_bins": len(bins_remaining),
        "speedup_ratio": round(len(clipped) / max(1, len(bins_remaining)), 2),
        "naive_efficiency_pct": round(naive_eff * 100, 2),
        "best_fit_efficiency_pct": round(packed_eff * 100, 2),
        "padding_waste_reduction_pp": round((packed_eff - naive_eff) * 100, 2),
    }


def load_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_synth_jsonl(jsonl_path: Path) -> List[Dict[str, str]]:
    if not jsonl_path.exists():
        return []
    rows = []
    for line in jsonl_path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_sft_and_dpo_records(
    train_rows: List[Dict[str, str]],
    synth_rows: List[Dict[str, str]],
    zero_cand_sample: int = 1500,
    max_dpo_pairs: int = 2600,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Returns:
      - sft_base: curated real train SFT records
      - sft_aug: sft_base + verified synthetic Services records (upsampled 2x for rare-domain balance)
      - dpo_pairs: verifiable preference pairs {prompt_messages, chosen, rejected, vertical, pair_type}
      - stats: summary dictionary including Best-Fit Packing efficiency
    """
    rng = random.Random(seed)
    with_cands_records: List[Dict[str, Any]] = []
    zero_cands_records: List[Dict[str, Any]] = []
    dpo_pool_hard_neg: List[Dict[str, Any]] = []
    dpo_pool_multi_pos: List[Dict[str, Any]] = []

    for r in train_rows:
        msgs = json.loads(r["payload"])
        target = r.get("target") or "NONE"
        if target == "nan" or not target.strip():
            target = "NONE"
        vertical = r["vertical"]
        cands = extract_candidates(msgs)
        spans = unique_ordered_spans(cands)
        user_prompt = build_user_prompt(vertical, msgs, spans)
        assistant_json = format_target_json(target)

        rec = {
            "chat_id": str(r["chat_id"]),
            "vertical": vertical,
            "target": target,
            "num_cands": len(spans),
            "source": "train_real",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_json},
            ],
        }

        if dialog_needs_llm(msgs, cands):
            with_cands_records.append(rec)
        else:
            zero_cands_records.append(rec)

        # Mine deterministic DPO preference pairs from multi-candidate / hard-negative dialogs
        if spans:
            if target == "NONE":
                # Pick highest-numeric or last candidate as realistic hard distraction
                best_distractor = max(cands, key=lambda c: (not c.is_variant, c.buyer_msg_idx, c.num_value)).span
                dpo_pool_hard_neg.append(
                    {
                        "chat_id": str(r["chat_id"]),
                        "vertical": vertical,
                        "pair_type": "hard_negative_vs_false_span",
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "chosen": format_target_json("NONE"),
                        "rejected": format_target_json(best_distractor),
                    }
                )
            elif target in spans:
                wrong_spans = [s for s in spans if s != target]
                if wrong_spans:
                    # Prefer non-trivial distractor (either boundary variant or lower offer)
                    distractor = wrong_spans[0]
                    dpo_pool_multi_pos.append(
                        {
                            "chat_id": str(r["chat_id"]),
                            "vertical": vertical,
                            "pair_type": "gold_span_vs_wrong_candidate",
                            "prompt": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": user_prompt},
                            ],
                            "chosen": format_target_json(target),
                            "rejected": format_target_json(distractor),
                        }
                    )
                else:
                    # Single candidate positive: contrast gold span vs false NONE refusal
                    if vertical == "Services":
                        dpo_pool_multi_pos.append(
                            {
                                "chat_id": str(r["chat_id"]),
                                "vertical": vertical,
                                "pair_type": "services_recall_vs_false_none",
                                "prompt": [
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": user_prompt},
                                ],
                                "chosen": format_target_json(target),
                                "rejected": format_target_json("NONE"),
                            }
                        )

    rng.shuffle(zero_cands_records)
    sampled_zero = zero_cands_records[: min(zero_cand_sample, len(zero_cands_records))]
    sft_base = with_cands_records + sampled_zero
    rng.shuffle(sft_base)

    # Process verified GigaChat synthetic Services records
    synth_sft: List[Dict[str, Any]] = []
    synth_dpo: List[Dict[str, Any]] = []
    for r in synth_rows:
        msgs = json.loads(r["payload"])
        target = r.get("target") or "NONE"
        cands = extract_candidates(msgs)
        spans = unique_ordered_spans(cands)
        user_prompt = build_user_prompt("Services", msgs, spans)
        rec = {
            "chat_id": str(r["chat_id"]),
            "vertical": "Services",
            "target": target,
            "num_cands": len(spans),
            "source": f"gigachat_synth:{r.get('scenario', 'services')}",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": format_target_json(target)},
            ],
        }
        synth_sft.append(rec)
        if spans:
            if target == "NONE":
                distractor = max(cands, key=lambda c: (not c.is_variant, c.buyer_msg_idx, c.num_value)).span
                synth_dpo.append(
                    {
                        "chat_id": str(r["chat_id"]),
                        "vertical": "Services",
                        "pair_type": "synth_services_hard_neg",
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "chosen": format_target_json("NONE"),
                        "rejected": format_target_json(distractor),
                    }
                )
            else:
                wrong_spans = [s for s in spans if s != target]
                rej = wrong_spans[0] if wrong_spans else "NONE"
                synth_dpo.append(
                    {
                        "chat_id": str(r["chat_id"]),
                        "vertical": "Services",
                        "pair_type": "synth_services_pos",
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "chosen": format_target_json(target),
                        "rejected": format_target_json(rej),
                    }
                )

    # Upsample verified synthetic Services 2x so rare edge patterns get crisp gradient signal
    sft_aug = list(sft_base) + synth_sft * 2
    rng.shuffle(sft_aug)

    # Assemble balanced DPO set prioritizing Services + multi-candidate disambiguation
    services_hn = [p for p in dpo_pool_hard_neg if p["vertical"] == "Services"]
    other_hn = [p for p in dpo_pool_hard_neg if p["vertical"] != "Services"]
    rng.shuffle(services_hn)
    rng.shuffle(other_hn)
    rng.shuffle(dpo_pool_multi_pos)

    budget_rem = max(0, max_dpo_pairs - len(synth_dpo))
    n_srv_hn = min(len(services_hn), budget_rem // 4)
    n_mp = min(len(dpo_pool_multi_pos), budget_rem // 2)
    n_oth_hn = min(len(other_hn), budget_rem - n_srv_hn - n_mp)

    dpo_pairs = synth_dpo + services_hn[:n_srv_hn] + dpo_pool_multi_pos[:n_mp] + other_hn[:n_oth_hn]
    rng.shuffle(dpo_pairs)

    # Estimate token lengths (~1 token per 3.3 Russian chars + chat template overhead) for Best-Fit Packing stats
    est_token_lens = [
        int(sum(len(m["content"]) for m in rec["messages"]) / 3.3) + 28 for rec in sft_aug
    ]
    packing_stats = best_fit_pack_lengths(est_token_lens, max_seq_len=1024)

    stats = {
        "train_total_dialogs": len(train_rows),
        "train_candidate_dialogs": len(with_cands_records),
        "train_zero_cand_sampled": len(sampled_zero),
        "sft_base_count": len(sft_base),
        "synth_services_verified": len(synth_sft),
        "sft_aug_count": len(sft_aug),
        "dpo_pairs_count": len(dpo_pairs),
        "dpo_by_vertical": dict(Counter(p["vertical"] for p in dpo_pairs)),
        "dpo_by_type": dict(Counter(p["pair_type"] for p in dpo_pairs)),
        "best_fit_packing_1024": packing_stats,
    }
    return sft_base, sft_aug, dpo_pairs, stats


def build_eval_records(rows: List[Dict[str, str]], has_target: bool = True) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        msgs = json.loads(r["payload"])
        cands = extract_candidates(msgs)
        spans = unique_ordered_spans(cands)
        needs_llm = dialog_needs_llm(msgs, cands)
        rec: Dict[str, Any] = {
            "chat_id": str(r["chat_id"]),
            "vertical": r["vertical"],
            "needs_llm": needs_llm,
            "cand_spans": spans,
            "raw_messages": msgs,
            "prompt_messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(r["vertical"], msgs, spans)},
            ],
        }
        if has_target:
            t = r.get("target") or "NONE"
            rec["target"] = t if (t and t != "nan") else "NONE"
        out.append(rec)
    return out


if __name__ == "__main__":
    train_rows = load_csv_rows(ROOT_DIR / "data" / "train.csv")
    synth_rows = load_synth_jsonl(ROOT_DIR / "output" / "synth_services_verified.jsonl")
    sft_base, sft_aug, dpo_pairs, stats = build_sft_and_dpo_records(train_rows, synth_rows)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
