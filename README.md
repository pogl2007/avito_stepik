# Dialog Price Ranker — Извлечение максимальной цены покупателя (`main` GBDT vs `v2-neural` Qwen2.5 LoRA + DPO)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pogl2007/avito_stepik/blob/v2-neural/colab_train_qwen_lora_dpo.ipynb)
[![Hugging Face Adapter](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA%2BDPO-qwen2.5--3b--dialog--price-blue)](https://huggingface.co/pogl16/qwen2.5-3b-dialog-price-lora-dpo)

Решение задачи точного посимвольного извлечения максимальной цены покупателя (`side: false`) из мультидоменных диалогов по 4 вертикалям (`Goods`, `Transport`, `Realty`, `Services`, 23 497 диалогов).

Репозиторий организован в **двух ветках** для честного сравнения классического таблично-текстового стекинга и data-centric post-training подхода на базе LLM:
- **`main` (Baseline — GBDT 2-Stage Stacking):** двухшаговый экстрактор кандидатов (`recall = 98.26%`, `1.48` канд./диалог) + OOF TF-IDF (`StratifiedGroupKFold`) + 2-stage стекинг `LightGBM + XGBoost` (`Val Macro-F1 = 0.8563`, ~4.5 мин на CPU).
- **`v2-neural` (эта ветка — `Qwen2.5-3B-Instruct` LoRA SFT + GigaChat Verified Synth + PyTorch DPO + Hybrid):**
  1. **Candidate-Grounded LoRA SFT (`r=16, alpha=32`):** completion-only cross-entropy loss (`-100` маскирование промпта) по детерминированному JSON-ответу `{"target_price": "..."}` с prefill-декодированием и извлечением калиброванной вероятности `p_has_price = 1 - P("NONE")` из логитов первого токена.
  2. **Data-Centric синтетика для домена со сдвигом (`Services`: `12.86% -> 7.93%`):** целевая генерация сложных пограничных диалогов через **`GigaChat-2-Max`** (TLS через корневой сертификат Минцифры РФ без отключения верификации) + двухконтурная фильтрация:
     - *Детерминированный верификатор кода:* проверка JSON-схемы, посимвольного вхождения `target` в реплики `side: false`, покрытия `extract_candidates`, нетривиальности hard-negatives (`len(cands) >= 1`) и 4-gram Jaccard дедупликация;
     - *Независимый бинарный судья (`GigaChat-2-Pro`, `0/1` LLM-as-a-Judge):* аудит соответствия метки правилам перевёрнутых ролей («выкуп/скупка»), цитирования цены продавца и неценовых чисел (м², размеры, время).
  3. **Верифицируемый PyTorch DPO (`beta = 0.12`):** прямое вычисление точных референсных лог-вероятностей SFT-политики ($\pi_{\text{ref}} = \pi_{\text{SFT}}$) без дублирования модели в VRAM; обучение на парах `(chosen, rejected)`, автоматически извлечённых из мультикандидатных и hard-negative диалогов.
  4. **Best-Fit Decreasing (BFD) Sequence Packing:** анализ эффективности упаковки последовательностей в окно `1024` токенов против наивного паддинга.
  5. **Hybrid Ensemble (GBDT v3 + Qwen2.5-3B LoRA+DPO):** leak-free OOF-блендинг вероятностей классического стекинга и дообученной LLM с по-доменной калибровкой порогов.

---

## Структура ветки `v2-neural`

```text
├── candidates.py                 # Экстрактор кандидатов-спанов (recall 98.26%, 1.48 канд./диалог)
├── features.py                   # Доменные, позиционные и кросс-кандидатные признаки (GBDT baseline)
├── metrics.py                    # Точная метрика Macro-F1 по 4 вертикалям с самопроверкой
├── train_and_predict.py          # Пайплайн GBDT 2-stage stacking (Val Macro-F1 = 0.8563)
├── synth_services_gigachat.py    # Генерация hard-кейсов Services (GigaChat-2-Max) + код-верификатор + судья (GigaChat-2-Pro)
├── colab_train_qwen_lora_dpo.ipynb # 1-клик ноутбук обучения Qwen2.5-3B LoRA SFT + DPO для Google Colab Pro (A100/L4)
├── neural/
│   ├── dataset_builder.py        # Сборка SFT/DPO датасетов, span-snapping (NBSP), расчёт Best-Fit Packing
│   ├── train_lora_dpo.py         # PyTorch цикл Stage 0 (Zero-shot) -> Stage 1 (LoRA SFT) -> Stage 2 (Synth + DPO)
│   ├── hybrid_ensemble.py        # OOF-ансамблирование GBDT v3 + Qwen2.5-3B LoRA+DPO и финальный сабмит
│   ├── hf_sync.py                # Приватная синхронизация бандла/результатов через Hugging Face Hub (private=True)
│   ├── synth_curation_report.json# Сводка двухступенчатой фильтрации синтетики GigaChat (без сырых переписок)
│   └── dataset_stats.json        # Статистика SFT/DPO корпусов и выигрыша Best-Fit Packing
└── tests/
    └── test_neural_pipeline.py   # Юнит-тесты верификатора, парсера, BFD-упаковки и PyTorch DPO-лосса
```

---

## Воспроизведение пайплайна `v2-neural`

### 1. Генерация и двухступенчатая верификация синтетики `Services` (GigaChat API)
Создайте `.env` (`GIGACHAT_CREDENTIALS=...`, `HF_TOKEN=...` — файл исключён через `.gitignore`):
```bash
python synth_services_gigachat.py
```

### 2. Сборка SFT + DPO бандла и приватная синхронизация для GPU-обучения
Скрипт проверяет `repo.private == True` перед загрузкой соревновательных выборок:
```bash
python -m neural.hf_sync --push-bundle
```

### 3. Обучение `Qwen2.5-3B-Instruct` (LoRA SFT + PyTorch DPO) на GPU
Откройте [`colab_train_qwen_lora_dpo.ipynb`](https://colab.research.google.com/github/pogl2007/avito_stepik/blob/v2-neural/colab_train_qwen_lora_dpo.ipynb) в Google Colab Pro (`A100` / `L4`) и запустите `Run All` (или выполните CLI на любом GPU-воркере):
```bash
python -m neural.train_lora_dpo --bundle-dir output/colab_bundle --out-dir output
```

### 4. Загрузка результатов и расчёт Hybrid Ensemble (`GBDT v3 + Qwen2.5-3B`)
```bash
python -m neural.hf_sync --pull-results
python -m neural.hybrid_ensemble
```

## Реальные метрики подготовки данных (`v2-neural`)

- **Двухконтурная верификация синтетики `Services` (`neural/synth_curation_report.json`):**
  - Сгенерировано на `GigaChat-2-Max` (TLS через сертификат Минцифры РФ): **187** пограничных диалогов по 6 сценариям.
  - Прошли детерминированный верификатор кода (схема, точная подстрока покупателя, покрытие `extract_candidates`, нетривиальность hard-negatives, 4-gram Jaccard dedup): **149 / 187** (`79.7%`).
  - Прошли независимый бинарный аудит `GigaChat-2-Pro` (`0/1` LLM-as-a-Judge): **142 / 149** (**51** сложных позитивов + **91** hard-negatives: размеры/время, перевёрнутые роли «выкуп/скупка», цитирование цены продавца).
- **Корпуса SFT и DPO (`neural/dataset_stats.json`):**
  - `sft_base`: **13 808** диалогов (`12 308` с числовыми/словесными кандидатами + `1 500` стратифицированных без кандидатов).
  - `sft_aug`: **14 092** примеров (`+142` верифицированных hard-диалогов `Services` с 2× апсемплингом редкого домена).
  - `dpo_pairs`: **2 600** верифицируемых пар предпочтений (`chosen` vs `rejected` из тех же диалогов, в т.ч. `985` по домену `Services`).
- **Эффективность упаковки последовательностей (`Best-Fit Decreasing Packing`, окно `1024` токена):**
  - Наивный паддинг: **36.29%** полезных токенов (`14 092` батча) → **Best-Fit Packing: 81.42%** (`6 281` бин, сокращение пустого паддинга на **+45.13 п.п.**, ускорение прохода в **2.24×**).

---

## Итоговая таблица Controlled Ablation (`val.csv`, `main` GBDT vs `v2-neural` Qwen2.5-3B)

Обучение нейронной ветки выполнено на `NVIDIA A100-SXM4-40GB` (`bf16`), адаптер опубликован в [`pogl16/qwen2.5-3b-dialog-price-lora-dpo`](https://huggingface.co/pogl16/qwen2.5-3b-dialog-price-lora-dpo). Все метрики ниже посчитаны строго без утечки `val.csv` (`train -> val`, для гибрида — 5-fold out-of-fold `StratifiedKFold`):

| Подход / Стадия | Val Macro-F1 | Goods | Transport | Realty | Services | Ключевое наблюдение |
|---|---:|---:|---:|---:|---:|---|
| **GBDT v1** (`main` Stage 1) | 0.8421 | 0.9262 | 0.9267 | 0.8840 | 0.6316 | Базовый бустинг + OOF TF-IDF |
| **GBDT v3** (`main` 2-Stage Stacking) | 0.8563 | 0.9320 | 0.9314 | 0.8805 | **0.6813** | Доменные фичи обратных ролей + по-доменные пороги |
| **Zero-shot `Qwen2.5-3B-Instruct`** | 0.7077 | 0.7842 | 0.8163 | 0.7576 | 0.4727 | Много ложных срабатываний на `Services` (скупка/размеры) |
| **`Qwen2.5-3B` + LoRA SFT (`r=16`)** | 0.8462 | **0.9445** | 0.9360 | **0.8889** | 0.6154 | **Обгоняет GBDT v3 на 3 из 4 доменов** (`+1.25 п.п.` на Goods) |
| **`Qwen2.5-3B` + Synth + PyTorch DPO** | 0.7950 | 0.9266 | 0.9138 | 0.8396 | 0.5000 | `pref_acc = 94.7%` (`margin +1.70`): рост precision (`Goods 95.3%`, `Services 81.0%`) ценой консервативных отказов |
| **Hybrid OOF (`GBDT v3 + Qwen SFT+DPO`)** | **0.8589** | 0.9393 | **0.9442** | 0.8854 | 0.6667 | **Лучший общий результат** (`+1.28 п.п.` на Transport, `+0.73 п.п.` на Goods к GBDT v3) |
