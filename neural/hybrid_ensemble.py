"""
Hybrid Ensemble (`v2-neural`): combines GBDT 2-Stage Stacking (`main` baseline)
with fine-tuned `Qwen2.5-3B-Instruct` (LoRA SFT + GigaChat Synth + PyTorch DPO).

Leak-free blending protocol:
- GBDT candidate probabilities (`val_final` and `te_final`) are computed strictly from
  `train_and_predict.py` (`train -> val` for validation, `train+val -> test` for submission).
- Out-of-fold 5-fold cross-validation on `val` evaluates blend weights without overfitting
  in-sample thresholds, and reports the complete 5-stage ablation table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from metrics import VERTICALS, compute_metrics, format_metrics
import train_and_predict as gbdt_pipe


def compute_gbdt_dialog_top_preds(
    chat_df: pd.DataFrame, cand_df: pd.DataFrame, cand_probs: np.ndarray, thresholds: Dict[str, float]
) -> pd.DataFrame:
    """Extract top-1 GBDT candidate span, probability, and thresholded prediction per dialog."""
    cdf = cand_df[["chat_id", "span"]].copy()
    cdf["gbdt_prob"] = cand_probs
    idx_best = cdf.groupby("chat_id")["gbdt_prob"].idxmax()
    top_cand = cdf.loc[idx_best].rename(columns={"span": "gbdt_top_span"})

    merged = chat_df[["chat_id", "vertical"]].merge(
        top_cand[["chat_id", "gbdt_top_span", "gbdt_prob"]], on="chat_id", how="left"
    )
    merged["gbdt_top_span"] = merged["gbdt_top_span"].fillna("NONE")
    merged["gbdt_prob"] = merged["gbdt_prob"].fillna(0.0)

    exact_preds = gbdt_pipe.predict_dialogues(chat_df, cand_df, cand_probs, thresholds)
    merged["gbdt_pred"] = exact_preds
    return merged


def blend_three_way_predictions(
    df: pd.DataFrame,
    w_sft: float,
    w_dpo: float,
    th: float,
) -> List[str]:
    """
    Combine GBDT v3 (`gbdt_top_span`, `gbdt_prob`), Qwen2.5-3B LoRA SFT (`sft_span`, `sft_p`),
    and high-precision Qwen2.5-3B DPO (`dpo_span`, `dpo_p`) per dialog by voting weighted
    support across candidate spans.
    """
    w_gbdt = max(0.0, 1.0 - w_sft - w_dpo)
    preds: List[str] = []
    for row in df.itertuples(index=False):
        span_scores: Dict[str, float] = {}

        if row.gbdt_top_span != "NONE":
            span_scores[row.gbdt_top_span] = span_scores.get(row.gbdt_top_span, 0.0) + w_gbdt * float(row.gbdt_prob)
        if row.sft_span != "NONE":
            span_scores[row.sft_span] = span_scores.get(row.sft_span, 0.0) + w_sft * float(row.sft_p)
        if row.dpo_span != "NONE":
            span_scores[row.dpo_span] = span_scores.get(row.dpo_span, 0.0) + w_dpo * float(row.dpo_p)

        if not span_scores:
            preds.append("NONE")
            continue

        best_span, best_score = max(span_scores.items(), key=lambda kv: kv[1])
        # Total non-NONE existence belief (handles boundary variant splits gently)
        total_exist = sum(span_scores.values())
        eff_score = 0.75 * best_score + 0.25 * min(1.0, total_exist)
        preds.append(best_span if eff_score >= th else "NONE")
    return preds


def oof_hybrid_evaluation(merged_val: pd.DataFrame) -> Tuple[List[str], Dict[str, Dict[str, float]]]:
    """5-fold out-of-fold search over (w_sft, w_dpo, threshold) per vertical (zero val overfitting)."""
    oof_preds = ["NONE"] * len(merged_val)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    strat_key = merged_val["vertical"] + "_" + (merged_val["target"] != "NONE").astype(str)

    fold_params: Dict[str, List[Tuple[float, float, float]]] = {v: [] for v in VERTICALS}

    weight_grid = [
        (0.0, 0.0),
        (0.25, 0.05),
        (0.35, 0.10),
        (0.45, 0.10),
        (0.50, 0.0),
        (0.55, 0.10),
        (0.60, 0.0),
        (0.65, 0.10),
        (0.75, 0.0),
        (0.30, 0.20),
        (0.15, 0.20),
        (1.0, 0.0),
    ]

    for tr_idx, va_idx in skf.split(merged_val, strat_key):
        tr_df = merged_val.iloc[tr_idx]
        va_df = merged_val.iloc[va_idx]
        chosen: Dict[str, Tuple[float, float, float]] = {}

        for v in VERTICALS:
            sub = tr_df[tr_df["vertical"] == v]
            best_f1 = -1.0
            best_cfg = (0.45, 0.10, 0.45)
            for ws, wd in weight_grid:
                for th in np.linspace(0.26, 0.68, 22):
                    cand_preds = blend_three_way_predictions(sub, ws, wd, float(th))
                    f1 = compute_metrics([v] * len(sub), sub["target"], cand_preds)[f"F1_{v}"]
                    if f1 > best_f1:
                        best_f1 = f1
                        best_cfg = (ws, wd, float(th))
            chosen[v] = best_cfg
            fold_params[v].append(best_cfg)

        # Predict held-out fold per vertical
        va_preds_map: Dict[int, str] = {}
        for local_pos, orig_pos in enumerate(va_idx):
            row_df = va_df.iloc[[local_pos]]
            v = row_df["vertical"].iloc[0]
            ws, wd, th = chosen[v]
            va_preds_map[orig_pos] = blend_three_way_predictions(row_df, ws, wd, th)[0]
        for pos, p_str in va_preds_map.items():
            oof_preds[pos] = p_str

    summary_params: Dict[str, Dict[str, float]] = {}
    for v in VERTICALS:
        ws_med = round(float(np.median([x[0] for x in fold_params[v]])), 3)
        wd_med = round(float(np.median([x[1] for x in fold_params[v]])), 3)
        th_med = round(float(np.median([x[2] for x in fold_params[v]])), 3)
        summary_params[v] = {
            "w_gbdt": round(max(0.0, 1.0 - ws_med - wd_med), 3),
            "w_qwen_sft": ws_med,
            "w_qwen_dpo": wd_med,
            "threshold": th_med,
        }
    return oof_preds, summary_params


def main() -> None:
    out_dir = ROOT_DIR / "output"
    qwen_val_path = out_dir / "val_preds_qwen.csv"
    qwen_test_path = out_dir / "test_preds_qwen.csv"
    ablation_path = out_dir / "ablation_metrics.json"
    if not qwen_val_path.exists():
        raise FileNotFoundError(f"Missing {qwen_val_path}. Pull Colab results first via `python -m neural.hf_sync --pull-results`.")

    train_rows = gbdt_pipe.load_csv(str(ROOT_DIR / "data" / "train.csv"))
    val_rows = gbdt_pipe.load_csv(str(ROOT_DIR / "data" / "val.csv"))
    test_rows = gbdt_pipe.load_csv(str(ROOT_DIR / "data" / "test.csv"))

    print("=== Computing GBDT v3 baseline scores (train -> val) ===", flush=True)
    tr_cand, tr_chat = gbdt_pipe.build_datasets(train_rows, has_target=True)
    va_cand, va_chat = gbdt_pipe.build_datasets(val_rows, has_target=True)
    te_cand, te_chat = gbdt_pipe.build_datasets(test_rows, has_target=False)

    tr_cand_f, [va_cand_f] = gbdt_pipe.fit_oof_text_features(tr_cand, [va_cand], tr_chat, [va_chat], n_splits=5)
    feature_cols = [c for c in tr_cand_f.columns if c not in gbdt_pipe.META_COLS]
    s1_oof, [s1_val], s2_oof, [s2_val] = gbdt_pipe.train_two_stage_models(tr_cand_f, [va_cand_f], feature_cols, n_splits=5)
    oof_final = 0.40 * s1_oof + 0.60 * s2_oof
    val_final = 0.40 * s1_val + 0.60 * s2_val
    th_fin, _ = gbdt_pipe.tune_thresholds(tr_chat, tr_cand_f, oof_final)

    gbdt_val_df = compute_gbdt_dialog_top_preds(va_chat, va_cand_f, val_final, th_fin)
    va_chat_str = va_chat[["chat_id", "target"]].copy()
    va_chat_str["chat_id"] = va_chat_str["chat_id"].astype(str)
    gbdt_val_df["chat_id"] = gbdt_val_df["chat_id"].astype(str)

    qwen_sft_path = out_dir / "val_preds_qwen_sft_base.csv"
    qwen_sft = pd.read_csv(qwen_sft_path, dtype={"chat_id": str})
    qwen_sft["sft_span"] = qwen_sft["pred_raw"].fillna("NONE")
    qwen_sft["sft_p"] = qwen_sft["p_has_price"].astype(float)

    qwen_dpo = pd.read_csv(qwen_val_path, dtype={"chat_id": str})
    qwen_dpo["dpo_span"] = qwen_dpo["pred_raw"].fillna("NONE")
    qwen_dpo["dpo_p"] = qwen_dpo["p_has_price"].astype(float)

    merged_val = (
        va_chat_str.merge(gbdt_val_df, on="chat_id")
        .merge(qwen_sft[["chat_id", "sft_span", "sft_p"]], on="chat_id")
        .merge(qwen_dpo[["chat_id", "dpo_span", "dpo_p"]], on="chat_id")
    )

    m_gbdt = compute_metrics(merged_val["vertical"], merged_val["target"], merged_val["gbdt_pred"])
    m_qwen_sft = compute_metrics(merged_val["vertical"], merged_val["target"], merged_val["sft_span"])
    m_qwen_dpo = compute_metrics(merged_val["vertical"], merged_val["target"], merged_val["dpo_span"])

    oof_hybrid_preds, deploy_params = oof_hybrid_evaluation(merged_val)
    m_hybrid = compute_metrics(merged_val["vertical"], merged_val["target"], oof_hybrid_preds)

    print("\n================ FINAL CONTROLLED ABLATION (VAL.CSV) ================")
    if ablation_path.exists():
        ab = json.loads(ablation_path.read_text(encoding="utf-8"))
        print("0. Zero-shot Qwen2.5-3B      :", format_metrics(ab["zero_shot_val"]))
    print("1. Qwen2.5-3B LoRA SFT       :", format_metrics(m_qwen_sft))
    print("2. Qwen2.5-3B LoRA+Synth+DPO :", format_metrics(m_qwen_dpo))
    print("3. GBDT 2-Stage Stacking (v3):", format_metrics(m_gbdt))
    print("4. Hybrid (GBDT + Qwen SFT+DPO):", format_metrics(m_hybrid))
    print("   Hybrid per-vertical params:", json.dumps(deploy_params, ensure_ascii=False))

    # Refit GBDT on train+val for final hybrid test submission if test_preds_qwen exists
    if qwen_test_path.exists():
        print("\n=== Building Hybrid Test Submission (answer_hybrid.csv) ===", flush=True)
        full_rows = train_rows + val_rows
        full_cand, full_chat = gbdt_pipe.build_datasets(full_rows, has_target=True)
        full_cand_f, [te_cand_f] = gbdt_pipe.fit_oof_text_features(full_cand, [te_cand], full_chat, [te_chat], n_splits=5)
        s1_foof, [s1_te], s2_foof, [s2_te] = gbdt_pipe.train_two_stage_models(full_cand_f, [te_cand_f], feature_cols, n_splits=5)
        te_final = 0.40 * s1_te + 0.60 * s2_te
        full_oof = 0.40 * s1_foof + 0.60 * s2_foof
        th_full, _ = gbdt_pipe.tune_thresholds(full_chat, full_cand_f, full_oof)

        gbdt_te_df = compute_gbdt_dialog_top_preds(te_chat, te_cand_f, te_final, th_full)
        gbdt_te_df["chat_id"] = gbdt_te_df["chat_id"].astype(str)
        qwen_te = pd.read_csv(qwen_test_path, dtype={"chat_id": str})
        qwen_te["dpo_span"] = qwen_te["pred_raw"].fillna("NONE")
        qwen_te["dpo_p"] = qwen_te["p_has_price"].astype(float)
        # On test, test_preds_qwen carries the final adapter predictions; supply it as neural stream
        qwen_te["sft_span"] = qwen_te["dpo_span"]
        qwen_te["sft_p"] = qwen_te["dpo_p"]
        merged_te = gbdt_te_df.merge(qwen_te[["chat_id", "sft_span", "sft_p", "dpo_span", "dpo_p"]], on="chat_id")

        hybrid_te_preds: List[str] = []
        for idx_r in range(len(merged_te)):
            row_df = merged_te.iloc[[idx_r]]
            v = row_df["vertical"].iloc[0]
            cfg = deploy_params[v]
            hybrid_te_preds.append(
                blend_three_way_predictions(row_df, cfg["w_qwen_sft"], cfg["w_qwen_dpo"], cfg["threshold"])[0]
            )

        gbdt_pipe.verify_and_save_submission(test_rows, hybrid_te_preds, str(out_dir / "answer_hybrid.csv"))

    summary = {
        "gbdt_v3_val": m_gbdt,
        "qwen_lora_sft_val": m_qwen_sft,
        "qwen_lora_synth_dpo_val": m_qwen_dpo,
        "hybrid_oof_val": m_hybrid,
        "hybrid_params": deploy_params,
    }
    if ablation_path.exists():
        ab = json.loads(ablation_path.read_text(encoding="utf-8"))
        summary["zero_shot_val"] = ab["zero_shot_val"]
        summary["dpo_train_stats"] = ab.get("dpo_train_stats", {})
    (ROOT_DIR / "neural" / "ablation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved aggregate ablation summary to neural/ablation_summary.json")


if __name__ == "__main__":
    main()
