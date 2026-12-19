"""
Data-centric synthetic data generation & 2-stage verification for the rare/shifted
`Services` domain using GigaChat API over verified Russian Trusted Root CA TLS.

Pipeline:
1. Generation (`GigaChat-2-Max`): targeted hard scenarios in `Services` (dimensions/dates
   hard negatives, reversed-role buyouts, quoting seller price, counter-offers,
   progressive max-price bargaining, structured service briefs).
2. Deterministic Verifier: schema check, exact buyer substring check, `extract_candidates`
   coverage check, hard-negative non-empty candidate requirement, 3-gram Jaccard dedup.
3. Independent LLM-as-a-Judge (`GigaChat-2-Pro`): binary 0/1 label consistency audit.
"""

from __future__ import annotations

import json
import os
import re
import ssl
import time
import uuid
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from candidates import extract_candidates

ROOT_DIR = Path(__file__).resolve().parent
ENV_PATH = ROOT_DIR / ".env"
CA_CERT_PATH = ROOT_DIR / "certs" / "russian_trusted_root_ca.pem"
CA_URL = "https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt"
OUT_JSONL = ROOT_DIR / "output" / "synth_services_verified.jsonl"
REPORT_JSON = ROOT_DIR / "neural" / "synth_curation_report.json"


def load_env(path: Path = ENV_PATH) -> Dict[str, str]:
    env = dict(os.environ)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def build_tls_context(ca_path: Path = CA_CERT_PATH) -> ssl.SSLContext:
    ca_path.parent.mkdir(parents=True, exist_ok=True)
    if not ca_path.exists():
        req = urllib.request.Request(CA_URL, headers={"User-Agent": "Mozilla/5.0"})
        ca_path.write_bytes(urllib.request.urlopen(req, timeout=20).read())
    return ssl.create_default_context(cafile=str(ca_path))


class GigaChatClient:
    def __init__(self, credentials: str, scope: str = "GIGACHAT_API_PERS") -> None:
        self.credentials = credentials
        self.scope = scope
        self.ctx = build_tls_context()
        self._token: Optional[str] = None
        self._expires_at: float = 0.0

    def get_token(self) -> str:
        now_ms = time.time() * 1000
        if self._token and now_ms < self._expires_at - 60_000:
            return self._token
        body = urllib.parse.urlencode({"scope": self.scope}).encode("utf-8")
        req = urllib.request.Request(
            "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
            data=body,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
                "RqUID": str(uuid.uuid4()),
                "Authorization": f"Basic {self.credentials}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, context=self.ctx, timeout=25) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        self._token = payload["access_token"]
        self._expires_at = float(payload.get("expires_at", now_ms + 1_500_000))
        return self._token

    def chat(self, model: str, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
        for attempt in range(5):
            try:
                token = self.get_token()
                body = json.dumps(
                    {
                        "model": model,
                        "temperature": temperature,
                        "max_tokens": 3200,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                req = urllib.request.Request(
                    "https://gigachat.devices.sberbank.ru/api/v1/chat/completions",
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        "Authorization": f"Bearer {token}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, context=self.ctx, timeout=75) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
            except Exception as exc:
                if attempt == 4:
                    raise exc
                time.sleep(1.8 * (attempt + 1))
        return ""


SCENARIOS: List[Tuple[str, str, int]] = [
    ("hard_neg_dimensions_time", "NONE", 8),
    ("hard_neg_reversed_buyout", "NONE", 7),
    ("hard_neg_quote_seller_price", "NONE", 7),
    ("pos_bargain_counteroffer", "POS", 6),
    ("pos_progressive_max", "POS", 5),
    ("pos_structured_brief", "POS", 5),
]

SCENARIO_SPECS: Dict[str, str] = {
    "hard_neg_dimensions_time": (
        "Клиент (side: false) пишет исполнителю услуги (ремонт, уборка, перевозка, репетитор, монтаж, эвакуатор) "
        "и называет ЧИСЛА, которые НЕ являются его ценой: площадь (42 м², 18 кв м), размеры (120 на 80 см), "
        "время/дату (к 14:00, 25 числа, на 3 часа), количество комнат/пассажиров/кг/км. Исполнитель (side: true) "
        "может назвать свою цену, но клиент НЕ называет свою цену/бюджет (отвечает 'спасибо, подумаю', 'дорого' или "
        "'ок, понял'). Поле target СТРОГО равно \"NONE\"."
    ),
    "hard_neg_reversed_buyout": (
        "Перевёрнутые роли в вертикали Services: автор объявления (side: true) оказывает услугу СКУПКИ / ВЫКУПА "
        "(выкуп авто, скупка техники/дисков/инструмента/металла). Автор обращения (side: false) фактически ПРОДАЁТ "
        "свою вещь скупщику и называет желаемую сумму продажи ('отдам за 95', 'хочу 15 тыс', 'меньше 250 не отдам'). "
        "Поскольку side: false здесь продаёт вещь, а не платит за услугу, поле target СТРОГО равно \"NONE\"."
    ),
    "hard_neg_quote_seller_price": (
        "Исполнитель услуги (side: true) называет цену работы (например '6500', '12 тыс', '3500 р'). Клиент (side: false) "
        "переспрашивает ИМЕННО ЭТУ цену исполнителя с сомнением ('6500? А дешевле не получится?', '12 тыс это за всё?', "
        "'3500 дороговато'), НЕ предлагая конкретной встречной суммы. Поле target СТРОГО равно \"NONE\"."
    ),
    "pos_bargain_counteroffer": (
        "Клиент (side: false) заказывает услугу (доставка, ремонт, клининг, эвакуатор, сантехник, автоподбор, ведущий) "
        "и САМ предлагает конкретную максимальную сумму или встречную цену в торге ('За 15 договоримся?', "
        "'Бюджет до 40 тыс рублей', 'За 3500 сделаете?', 'Готов заплатить 8к'). Поле target — ТОЧНАЯ подстрока этой цены "
        "из реплики side: false (символ в символ, без предлогов 'за'/'до', например \"15\", \"40 тыс рублей\", \"3500\", \"8к\")."
    ),
    "pos_progressive_max": (
        "Торг за услугу в нескольких репликах: клиент (side: false) сначала предлагает меньшую сумму ('давайте за 4000'), "
        "исполнитель (side: true) отказывается ('нет, минимум 6000'), и клиент повышает предложение до своего максимума "
        "('ладно, максимум 5000 дам', 'ну за 5 тыс по рукам?'). Поле target — ТОЧНАЯ подстрока НАИБОЛЬШЕЙ предложенной "
        "клиентом цены из реплики side: false (например \"5000\" или \"5 тыс\")."
    ),
    "pos_structured_brief": (
        "Первое сообщение клиента (side: false) — полуструктурированная заявка на услугу Авито (уборка квартиры, ремонт, "
        "перевозка, репетитор) с параметрами (комнаты, м², детали) И явным бюджетом клиента ('Бюджет: 4500', "
        "'Рассчитываю до 6000р', 'Готов оплатить 3000 руб'). Поле target — ТОЧНАЯ подстрока суммы бюджета из реплики side: false."
    ),
}

GEN_SYSTEM = (
    "Ты генератор реалистичных русскоязычных переписок Авито в категории Услуги (Services) для обучения ML-модели. "
    "Пиши живым разговорным языком с естественными сокращениями, иногда мелкими опечатками или тегами <PERSON_NAME-#0>, <IMAGE>. "
    "ВАЖНО: внутри текстов реплик используй ТОЛЬКО кавычки-ёлочки «...», никогда не ставь двойные кавычки внутри строки text. "
    "Возвращай ТОЛЬКО валидный JSON-массив из 6 объектов без пояснений вокруг."
)

EXAMPLE_OUTPUT = """Пример строгого формата JSON-массива (верни ровно 6 разных диалогов):
[
  {
    "messages": [
      {"side": false, "text": "Здравствуйте! Нужно перевезти диван 210 см и 4 коробки, этаж 3 без лифта."},
      {"side": true, "text": "Добрый день, с грузчиками выйдет 4500 р."},
      {"side": false, "text": "За 3500 договоримся сегодня после 18:00?"},
      {"side": true, "text": "Давайте за 4000 и выезжаем."}
    ],
    "target": "3500"
  }
]"""

JUDGE_SYSTEM = (
    "Ты строгий аудитор разметки датасета диалогов Авито (вертикаль Services). "
    "Задача разметки: извлечь точную подстроку МАКСИМАЛЬНОЙ цены, которую покупатель услуги (side: false) "
    "сам готов заплатить за услугу.\n"
    "Правила:\n"
    "1) Если side: false продаёт свой товар скупщику (выкуп авто/техники) — target обязан быть \"NONE\".\n"
    "2) Если side: false называет только размеры, м², время, даты или просто переспрашивает цену продавца ('6500? дорого') "
    "без своей цены — target обязан быть \"NONE\".\n"
    "3) Если side: false сам называет бюджет или встречную цену за услугу (или повышает ставку в торге) — target обязан "
    "быть точной подстрокой максимальной предложенной им суммы (без предлогов 'за'/'до').\n"
    "Тебе даётся пакет пронумерованных диалогов. Верни ТОЛЬКО JSON-массив оценок по примеру: "
    "[{\"id\": 0, \"verdict\": 1}, {\"id\": 1, \"verdict\": 0}] (1 = безупречно, 0 = ошибка)."
)


def _repair_inner_quotes(s: str) -> str:
    """Replace unescaped double quotes inside `"text": "..."` values with Russian guillemets."""
    def _fix_match(m: re.Match) -> str:
        inner = m.group(1).replace('\\"', "«").replace('"', "«")
        return f'"text": "{inner}"'

    return re.sub(r'"text"\s*:\s*"(.*?)"(?=\s*\})', _fix_match, s, flags=re.DOTALL)


def extract_json_block(raw: str) -> Any:
    cleaned = raw.strip()
    if "```" in cleaned:
        m = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
        if m:
            cleaned = m.group(1).strip()

    for candidate in (cleaned, _repair_inner_quotes(cleaned)):
        start_arr = candidate.find("[")
        start_obj = candidate.find("{")
        try:
            if start_arr != -1 and (start_obj == -1 or start_arr < start_obj):
                end_arr = candidate.rfind("]")
                if end_arr > start_arr:
                    return json.loads(candidate[start_arr : end_arr + 1])
            if start_obj != -1:
                end_obj = candidate.rfind("}")
                if end_obj > start_obj:
                    return json.loads(candidate[start_obj : end_obj + 1])
        except Exception:
            pass

    # Fallback: salvage individual {"messages": [...], "target": "..."} blocks so 1 bad item never drops a batch
    repaired = _repair_inner_quotes(cleaned)
    salvaged = []
    for m in re.finditer(r'\{\s*"messages"\s*:\s*\[.*?\]\s*,\s*"target"\s*:\s*"[^"]*"\s*\}', repaired, flags=re.DOTALL):
        try:
            salvaged.append(json.loads(m.group(0)))
        except Exception:
            continue
    if salvaged:
        return salvaged
    return json.loads(cleaned)


def char_ngrams(text: str, n: int = 4) -> set:
    s = re.sub(r"\s+", " ", text.lower()).strip()
    if len(s) <= n:
        return {s}
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def verify_item_deterministic(item: Dict[str, Any], expected_mode: str) -> Tuple[bool, str]:
    msgs = item.get("messages")
    target = item.get("target")
    if not isinstance(msgs, list) or len(msgs) < 2 or not isinstance(target, str):
        return False, "bad_schema"

    norm_msgs = []
    for m in msgs:
        if not isinstance(m, dict) or not isinstance(m.get("side"), bool) or not isinstance(m.get("text"), str):
            return False, "bad_msg_schema"
        txt = m["text"].strip()
        if not txt:
            return False, "empty_msg"
        norm_msgs.append({"side": m["side"], "text": txt})

    buyer_texts = [m["text"] for m in norm_msgs if not m["side"]]
    seller_texts = [m["text"] for m in norm_msgs if m["side"]]
    if not buyer_texts or not seller_texts:
        return False, "missing_side"

    cands = extract_candidates(norm_msgs)
    cand_spans = {c.span for c in cands}

    if expected_mode == "NONE":
        if target != "NONE":
            return False, "mode_mismatch_expected_none"
        if len(cands) == 0:
            return False, "trivial_negative_no_candidates"
        return True, "ok"

    # Positive mode
    if target == "NONE" or not target.strip():
        return False, "mode_mismatch_expected_pos"
    if any(target.lower().startswith(pref) for pref in ("за ", "до ", "от ", "по ", "около ")):
        return False, "target_has_preposition"
    if not any(target in bt for bt in buyer_texts):
        return False, "target_not_substring_of_buyer"
    if target not in cand_spans:
        return False, "target_not_in_candidate_extractor"

    item["messages"] = norm_msgs
    return True, "ok"


def main() -> None:
    env = load_env()
    creds = env.get("GIGACHAT_CREDENTIALS")
    if not creds:
        raise RuntimeError("GIGACHAT_CREDENTIALS missing in .env")

    client = GigaChatClient(creds, env.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"))
    gen_model = "GigaChat-2-Max"
    judge_model = "GigaChat-2-Pro"

    tasks: List[Tuple[str, str, int]] = []
    for sc_name, mode, n_batches in SCENARIOS:
        for b_idx in range(n_batches):
            tasks.append((sc_name, mode, b_idx))

    print(f"Launching {len(tasks)} sequential generation batches (~{len(tasks)*6} raw dialogs) on {gen_model}...", flush=True)
    raw_items: List[Dict[str, Any]] = []
    stats = Counter()

    SUBTOPICS = [
        "клининг и уборка квартир",
        "грузоперевозки, грузчики и эвакуатор",
        "ремонт квартир, сантехник и электрик",
        "репетиторы, курсы и тренеры",
        "автосервис, детейлинг, автоподбор и выкуп авто",
        "ремонт бытовой техники, телефонов и скупка электроники",
        "бьюти-услуги, фотографы и организация праздников",
        "изготовление мебели, 3D-печать и сварка на заказ",
    ]

    for idx_t, (sc_name, mode, b_idx) in enumerate(tasks, 1):
        subtopic = SUBTOPICS[b_idx % len(SUBTOPICS)]
        user_prompt = (
            f"Сценарий: {sc_name}\n"
            f"Подкатегория услуг: {subtopic} (вариация #{b_idx + 1})\n"
            f"Требование: {SCENARIO_SPECS[sc_name]}\n\n"
            f"{EXAMPLE_OUTPUT}\n"
            f"Сгенерируй 6 РАЗНЫХ диалогов строго по сценарию {sc_name} с разными суммами, стилями речи и городами."
        )
        try:
            txt = client.chat(gen_model, GEN_SYSTEM, user_prompt, temperature=0.85)
            arr = extract_json_block(txt)
            if isinstance(arr, list):
                for obj in arr:
                    if isinstance(obj, dict):
                        obj["_scenario"] = sc_name
                        obj["_mode"] = mode
                        raw_items.append(obj)
                        stats["raw_generated"] += 1
            if idx_t % 6 == 0 or idx_t == len(tasks):
                print(f"  Gen progress {idx_t}/{len(tasks)} -> raw={len(raw_items)}", flush=True)
        except Exception as exc:
            stats["gen_batch_errors"] += 1
            print(f"  Gen batch {idx_t} err: {exc}", flush=True)

    print(f"Raw generated dialogs: {len(raw_items)}", flush=True)

    # Stage A: Deterministic Code Verification + Near-Duplicate Filtering
    det_passed: List[Dict[str, Any]] = []
    seen_grams: List[set] = []
    for item in raw_items:
        ok, reason = verify_item_deterministic(item, item["_mode"])
        if not ok:
            stats[f"reject_{reason}"] += 1
            continue
        joined_buyer = " ".join(m["text"] for m in item["messages"] if not m["side"])
        grams = char_ngrams(joined_buyer, n=4)
        is_dup = False
        for prev_g in seen_grams:
            inter = len(grams & prev_g)
            union = max(1, len(grams | prev_g))
            if inter / union > 0.55:
                is_dup = True
                break
        if is_dup:
            stats["reject_near_duplicate"] += 1
            continue
        seen_grams.append(grams)
        det_passed.append(item)
        stats["passed_deterministic"] += 1

    print(f"Passed deterministic + dedup verifier: {len(det_passed)} / {len(raw_items)}", flush=True)

    # Stage B: Independent Batched Binary LLM-as-a-Judge (`GigaChat-2-Pro`)
    verified_items: List[Dict[str, Any]] = []
    judge_chunk = 8
    for c_start in range(0, len(det_passed), judge_chunk):
        chunk = det_passed[c_start : c_start + judge_chunk]
        blocks = []
        for local_i, item in enumerate(chunk):
            lines = []
            for m in item["messages"]:
                role = "Продавец (side: true)" if m["side"] else "Покупатель (side: false)"
                lines.append(f"  [{role}]: {m['text']}")
            blocks.append(
                f"--- Диалог id={local_i} (сценарий={item['_scenario']}, target={json.dumps(item['target'], ensure_ascii=False)}) ---\n"
                + "\n".join(lines)
            )
        prompt = "\n\n".join(blocks) + "\n\nВерни JSON-массив вида [{\"id\": 0, \"verdict\": 1}, ...]."
        try:
            resp = client.chat(judge_model, JUDGE_SYSTEM, prompt, temperature=0.0)
            parsed = extract_json_block(resp)
            verdict_map = {}
            if isinstance(parsed, list):
                for row in parsed:
                    if isinstance(row, dict) and "id" in row:
                        verdict_map[int(row["id"])] = int(row.get("verdict", 0))
            for local_i, it in enumerate(chunk):
                if verdict_map.get(local_i, 0) == 1:
                    verified_items.append(it)
                    stats["passed_llm_judge"] += 1
                else:
                    stats["reject_llm_judge"] += 1
        except Exception as exc:
            stats["judge_batch_errors"] += 1
            print(f"  Judge batch err: {exc}", flush=True)

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)

    scenario_counts = Counter()
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for idx, it in enumerate(verified_items):
            scenario_counts[it["_scenario"]] += 1
            record = {
                "chat_id": f"synth_srv_{idx:04d}",
                "vertical": "Services",
                "payload": json.dumps(it["messages"], ensure_ascii=False),
                "target": it["target"],
                "scenario": it["_scenario"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = {
        "generator_model": gen_model,
        "judge_model": judge_model,
        "tls_verification": "Russian Trusted Root CA (gu-st.ru)",
        "counts": dict(stats),
        "verified_by_scenario": dict(scenario_counts),
        "total_verified": len(verified_items),
        "pos_count": sum(1 for x in verified_items if x["target"] != "NONE"),
        "hard_neg_count": sum(1 for x in verified_items if x["target"] == "NONE"),
    }
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved verified synthetic dataset:", OUT_JSONL)
    print("Curation summary:", json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
