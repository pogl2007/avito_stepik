import csv
import json
import os
import time
import warnings
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from features import build_datasets
from metrics import VERTICALS, compute_metrics, format_metrics

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output")
SUB_PATH = os.path.join(BASE_DIR, "answer.csv")
os.makedirs(OUT_DIR, exist_ok=True)

TEXT_COLS = [
    "left_ctx",
    "right_ctx",
    "window_ctx",
    "masked_msg",
    "prev_seller_msg",
    "next_seller_msg",
]
META_COLS = ["chat_id", "vertical", "span", "label"] + TEXT_COLS


def load_csv(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fit_oof_text_features(
    tr_cand: pd.DataFrame,
    other_cands: List[pd.DataFrame],
    tr_chat: pd.DataFrame,
    other_chats: List[pd.DataFrame],
    n_splits: int = 5,
) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
    """Generate global AND per-vertical leak-free OOF text probabilities."""
    t0 = time.time()
    tr_cand = tr_cand.copy()
    other_cands = [df.copy() for df in other_cands]

    y_cand = tr_cand["label"].values
    groups = tr_cand["chat_id"].values
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    cand_folds = list(sgkf.split(tr_cand, y_cand, groups))

    # 1. Candidate-level single-view text OOF
    views = [
        ("window_word", "window_ctx", dict(ngram_range=(1, 3), min_df=3, max_features=65000, sublinear_tf=True)),
        ("window_char", "window_ctx", dict(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=65000, sublinear_tf=True)),
        ("masked_word", "masked_msg", dict(ngram_range=(1, 2), min_df=3, max_features=65000, sublinear_tf=True)),
        ("left_char", "left_ctx", dict(analyzer="char_wb", ngram_range=(2, 5), min_df=4, max_features=40000, sublinear_tf=True)),
        ("right_char", "right_ctx", dict(analyzer="char_wb", ngram_range=(2, 5), min_df=4, max_features=40000, sublinear_tf=True)),
        ("prev_s_word", "prev_seller_msg", dict(ngram_range=(1, 2), min_df=3, max_features=35000, sublinear_tf=True)),
        ("next_s_word", "next_seller_msg", dict(ngram_range=(1, 2), min_df=3, max_features=25000, sublinear_tf=True)),
    ]

    for name, col, vec_kw in views:
        oof = np.zeros(len(tr_cand), dtype=np.float32)
        other_ps = [np.zeros(len(df), dtype=np.float32) for df in other_cands]

        vec = TfidfVectorizer(**vec_kw)
        X_tr_all = vec.fit_transform(tr_cand[col].fillna(""))
        X_others = [vec.transform(df[col].fillna("")) for df in other_cands]

        for tr_i, va_i in cand_folds:
            clf = LogisticRegression(C=2.0, max_iter=500, solver="lbfgs")
            clf.fit(X_tr_all[tr_i], y_cand[tr_i])
            oof[va_i] = clf.predict_proba(X_tr_all[va_i])[:, 1]
            for k, Xo in enumerate(X_others):
                other_ps[k] += clf.predict_proba(Xo)[:, 1] / n_splits

        tr_cand[f"oof_{name}"] = oof
        for k, df in enumerate(other_cands):
            df[f"oof_{name}"] = other_ps[k]

    # 2. Combined multi-view linear model (C=1.5 and regularized C=0.4)
    vec_specs = [
        ("window_ctx", dict(ngram_range=(1, 3), min_df=3, max_features=55000, sublinear_tf=True)),
        ("window_ctx", dict(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=55000, sublinear_tf=True)),
        ("left_ctx", dict(analyzer="char_wb", ngram_range=(2, 5), min_df=4, max_features=30000, sublinear_tf=True)),
        ("right_ctx", dict(analyzer="char_wb", ngram_range=(2, 5), min_df=4, max_features=30000, sublinear_tf=True)),
        ("masked_msg", dict(ngram_range=(1, 2), min_df=3, max_features=45000, sublinear_tf=True)),
        ("prev_seller_msg", dict(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)),
        ("next_seller_msg", dict(ngram_range=(1, 2), min_df=3, max_features=15000, sublinear_tf=True)),
    ]
    tr_mats = []
    other_mats = [[] for _ in other_cands]
    for col, kw in vec_specs:
        v = TfidfVectorizer(**kw)
        tr_mats.append(v.fit_transform(tr_cand[col].fillna("")))
        for k, df in enumerate(other_cands):
            other_mats[k].append(v.transform(df[col].fillna("")))

    X_tr_comb = hstack(tr_mats).tocsr()
    X_others_comb = [hstack(ms).tocsr() for ms in other_mats]

    for c_val, feat_col in [(1.5, "oof_comb_text"), (0.4, "oof_comb_text_reg")]:
        oof_comb = np.zeros(len(tr_cand), dtype=np.float32)
        other_comb = [np.zeros(len(df), dtype=np.float32) for df in other_cands]
        for tr_i, va_i in cand_folds:
            clf = LogisticRegression(C=c_val, max_iter=500, solver="lbfgs")
            clf.fit(X_tr_comb[tr_i], y_cand[tr_i])
            oof_comb[va_i] = clf.predict_proba(X_tr_comb[va_i])[:, 1]
            for k, Xo in enumerate(X_others_comb):
                other_comb[k] += clf.predict_proba(Xo)[:, 1] / n_splits
        tr_cand[feat_col] = oof_comb
        for k, df in enumerate(other_cands):
            df[feat_col] = other_comb[k]

    # 2b. Per-Vertical specialist combined linear OOF (crucial for Services & Realty!)
    oof_v_cand = np.zeros(len(tr_cand), dtype=np.float32)
    oth_v_cand = [np.zeros(len(df), dtype=np.float32) for df in other_cands]
    for vert in VERTICALS:
        v_mask_tr = (tr_cand["vertical"] == vert).values
        v_idx_tr = np.where(v_mask_tr)[0]
        Xv_tr = X_tr_comb[v_idx_tr]
        yv_tr = y_cand[v_idx_tr]
        gv_tr = groups[v_idx_tr]
        v_sgkf = StratifiedGroupKFold(n_splits=n_splits)
        for tr_i, va_i in v_sgkf.split(Xv_tr, yv_tr, gv_tr):
            clf = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
            clf.fit(Xv_tr[tr_i], yv_tr[tr_i])
            oof_v_cand[v_idx_tr[va_i]] = clf.predict_proba(Xv_tr[va_i])[:, 1]
            for k, (df, Xo) in enumerate(zip(other_cands, X_others_comb)):
                vm_o = np.where((df["vertical"] == vert).values)[0]
                if len(vm_o) > 0:
                    oth_v_cand[k][vm_o] += clf.predict_proba(Xo[vm_o])[:, 1] / n_splits

    tr_cand["oof_vert_comb_text"] = oof_v_cand
    for k, df in enumerate(other_cands):
        df["oof_vert_comb_text"] = oth_v_cand[k]

    # 3. Dialogue-level has_price classifiers (global + per-vertical full_text!)
    chat_strat = tr_chat["vertical"] + "_" + tr_chat["has_price"].astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    chat_folds = list(skf.split(tr_chat, chat_strat))
    y_chat = tr_chat["has_price"].values

    for feat_name, text_col in [
        ("oof_chat_has_price", "buyer_all_text"),
        ("oof_full_chat_has_price", "full_text"),
    ]:
        tr_t = "[" + tr_chat["vertical"] + "] " + tr_chat[text_col].fillna("")
        other_ts = ["[" + df["vertical"] + "] " + df[text_col].fillna("") for df in other_chats]

        vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=65000, sublinear_tf=True)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=55000, sublinear_tf=True)
        Xc_tr = hstack([vw.fit_transform(tr_t), vc.fit_transform(tr_t)]).tocsr()
        Xc_others = [hstack([vw.transform(t), vc.transform(t)]).tocsr() for t in other_ts]

        oof_c = np.zeros(len(tr_chat), dtype=np.float32)
        other_c = [np.zeros(len(df), dtype=np.float32) for df in other_chats]
        for tr_i, va_i in chat_folds:
            clf = LogisticRegression(C=1.5, max_iter=500, solver="lbfgs")
            clf.fit(Xc_tr[tr_i], y_chat[tr_i])
            oof_c[va_i] = clf.predict_proba(Xc_tr[va_i])[:, 1]
            for k, Xo in enumerate(Xc_others):
                other_c[k] += clf.predict_proba(Xo)[:, 1] / n_splits

        tr_cand[feat_name] = tr_cand["chat_id"].map(dict(zip(tr_chat["chat_id"], oof_c))).astype(np.float32)
        for k, (df, cdf) in enumerate(zip(other_cands, other_chats)):
            df[feat_name] = df["chat_id"].map(dict(zip(cdf["chat_id"], other_c[k]))).astype(np.float32)

        # Also fit per-vertical full_text dialogue classifier!
        if text_col == "full_text":
            oof_vc = np.zeros(len(tr_chat), dtype=np.float32)
            oth_vc = [np.zeros(len(df), dtype=np.float32) for df in other_chats]
            for vert in VERTICALS:
                vm_tr = np.where((tr_chat["vertical"] == vert).values)[0]
                Xcv = Xc_tr[vm_tr]
                ycv = y_chat[vm_tr]
                v_skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                for tr_i, va_i in v_skf.split(Xcv, ycv):
                    clf = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
                    clf.fit(Xcv[tr_i], ycv[tr_i])
                    oof_vc[vm_tr[va_i]] = clf.predict_proba(Xcv[va_i])[:, 1]
                    for k, (cdf, Xo) in enumerate(zip(other_chats, Xc_others)):
                        vm_o = np.where((cdf["vertical"] == vert).values)[0]
                        if len(vm_o) > 0:
                            oth_vc[k][vm_o] += clf.predict_proba(Xo[vm_o])[:, 1] / n_splits
            tr_cand["oof_vert_full_chat"] = tr_cand["chat_id"].map(dict(zip(tr_chat["chat_id"], oof_vc))).astype(np.float32)
            for k, (df, cdf) in enumerate(zip(other_cands, other_chats)):
                df["oof_vert_full_chat"] = df["chat_id"].map(dict(zip(cdf["chat_id"], oth_vc[k]))).astype(np.float32)

    # 4. Group-relative features on OOF text scores
    for df in [tr_cand] + other_cands:
        for col in ("oof_comb_text", "oof_vert_comb_text", "oof_window_word", "oof_window_char", "oof_masked_word"):
            grp_max = df.groupby("chat_id")[col].transform("max")
            grp_mean = df.groupby("chat_id")[col].transform("mean")
            df[f"{col}_diff_max"] = df[col] - grp_max
            df[f"{col}_ratio_max"] = df[col] / (grp_max + 1e-6)
            df[f"{col}_diff_mean"] = df[col] - grp_mean
        df["oof_comb_rank"] = df.groupby("chat_id")["oof_comb_text"].rank(ascending=False, method="min")
        df["oof_vert_rank"] = df.groupby("chat_id")["oof_vert_comb_text"].rank(ascending=False, method="min")

    print(f"OOF text features generated in {time.time() - t0:.1f}s")
    return tr_cand, other_cands


def compute_macro_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Upweight underrepresented verticals (Services, Realty) to align tree splits with Macro-F1."""
    pos_counts = df.groupby("vertical")["label"].apply(lambda s: max((s == 1).sum(), 1)).to_dict()
    max_pos = max(pos_counts.values())
    # Dampened inverse sqrt/power weight so Services gets ~2.8x, Realty ~1.5x, Goods ~1.25x, Transport 1.0x
    v_weights = {v: (max_pos / cnt) ** 0.60 for v, cnt in pos_counts.items()}
    return df["vertical"].map(v_weights).values.astype(np.float32)


def add_stage2_group_features(
    df: pd.DataFrame,
    s1_lgb: np.ndarray,
    s1_lgb_w: np.ndarray,
    s1_et: np.ndarray,
    s1_xgb: np.ndarray,
) -> pd.DataFrame:
    """Compute cross-candidate dialogue-level features from 4 diverse Stage-1 GBDTs."""
    out = pd.DataFrame(index=df.index)
    s1 = 0.30 * s1_lgb + 0.25 * s1_lgb_w + 0.15 * s1_et + 0.30 * s1_xgb
    out["s1_lgb"] = s1_lgb
    out["s1_lgb_w"] = s1_lgb_w
    out["s1_et"] = s1_et
    out["s1_xgb"] = s1_xgb
    out["s1_blend"] = s1
    out["s1_std_models"] = np.std(np.vstack([s1_lgb, s1_lgb_w, s1_et, s1_xgb]), axis=0)

    tmp = pd.DataFrame({
        "chat_id": df["chat_id"].values,
        "span": df["span"].values,
        "s1": s1,
        "log_inf_val": df["log_inf_val"].values,
        "msg_idx": df["msg_idx"].values,
    }, index=df.index)

    grp = tmp.groupby("chat_id")["s1"]
    s1_max = grp.transform("max")
    s1_sum = grp.transform("sum")
    s1_mean = grp.transform("mean")
    s1_std = grp.transform("std").fillna(0.0)
    s1_rank = grp.rank(ascending=False, method="min")

    def second_max(x):
        if len(x) < 2:
            return 0.0
        arr = np.partition(x.values, -2)
        return float(arr[-2])

    sec_map = tmp.groupby("chat_id")["s1"].apply(second_max)
    s1_second = tmp["chat_id"].map(sec_map).values
    same_span_max = tmp.groupby(["chat_id", "span"])["s1"].transform("max")

    plaus = tmp["s1"] >= 0.20
    tmp["plaus_val"] = np.where(plaus, tmp["log_inf_val"], -1.0)
    tmp["plaus_msg"] = np.where(plaus, tmp["msg_idx"], -1)
    max_plaus_val = tmp.groupby("chat_id")["plaus_val"].transform("max")
    max_plaus_msg = tmp.groupby("chat_id")["plaus_msg"].transform("max")
    n_plaus = plaus.groupby(tmp["chat_id"]).transform("sum")

    out["s1_max"] = s1_max
    out["s1_second"] = s1_second
    out["s1_margin_top2"] = s1_max - s1_second
    out["s1_sum"] = s1_sum
    out["s1_mean"] = s1_mean
    out["s1_std"] = s1_std
    out["s1_diff_max"] = s1 - s1_max
    out["s1_ratio_max"] = s1 / (s1_max + 1e-6)
    out["s1_share_sum"] = s1 / (s1_sum + 1e-6)
    out["s1_rank"] = s1_rank
    out["same_span_max_s1"] = same_span_max
    out["n_plaus_cands"] = n_plaus
    out["is_max_val_among_plaus"] = ((tmp["log_inf_val"] >= max_plaus_val - 1e-6) & plaus).astype(np.float32)
    out["val_diff_max_plaus"] = tmp["log_inf_val"] - np.maximum(max_plaus_val, 0.0)
    out["is_latest_among_plaus"] = ((tmp["msg_idx"] >= max_plaus_msg) & plaus).astype(np.float32)
    return out


def train_two_stage_models(
    tr_cand: pd.DataFrame,
    other_cands: List[pd.DataFrame],
    feature_cols: List[str],
    n_splits: int = 5,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, List[np.ndarray]]:
    """Train 4 diverse Stage-1 GBDTs + 2 Stage-2 stacking GBDTs."""
    X_tr = tr_cand[feature_cols].astype(np.float32)
    y_tr = tr_cand["label"].values
    groups_tr = tr_cand["chat_id"].values
    sw_macro = compute_macro_sample_weights(tr_cand)
    X_others = [df[feature_cols].astype(np.float32) for df in other_cands]

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds = list(sgkf.split(X_tr, y_tr, groups_tr))

    oof_lgb1 = np.zeros(len(X_tr), dtype=np.float32)
    oth_lgb1 = [np.zeros(len(X), dtype=np.float32) for X in X_others]

    oof_lgbw = np.zeros(len(X_tr), dtype=np.float32)
    oth_lgbw = [np.zeros(len(X), dtype=np.float32) for X in X_others]

    oof_et1 = np.zeros(len(X_tr), dtype=np.float32)
    oth_et1 = [np.zeros(len(X), dtype=np.float32) for X in X_others]

    oof_xgb1 = np.zeros(len(X_tr), dtype=np.float32)
    oth_xgb1 = [np.zeros(len(X), dtype=np.float32) for X in X_others]

    for fold, (tr_i, va_i) in enumerate(folds):
        # 1a. Standard LightGBM
        m_lgb = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
            random_state=42 + fold, n_jobs=-1, verbose=-1,
        )
        m_lgb.fit(X_tr.iloc[tr_i], y_tr[tr_i], eval_set=[(X_tr.iloc[va_i], y_tr[va_i])],
                  callbacks=[lgb.early_stopping(80, verbose=False)])
        oof_lgb1[va_i] = m_lgb.predict_proba(X_tr.iloc[va_i])[:, 1]
        for k, Xo in enumerate(X_others):
            oth_lgb1[k] += m_lgb.predict_proba(Xo)[:, 1] / n_splits

        # 1b. Macro-F1 Sample-Weighted LightGBM (prioritizes Services & Realty!)
        m_lgbw = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.025, num_leaves=47, min_child_samples=25,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
            random_state=542 + fold, n_jobs=-1, verbose=-1,
        )
        m_lgbw.fit(
            X_tr.iloc[tr_i], y_tr[tr_i], sample_weight=sw_macro[tr_i],
            eval_set=[(X_tr.iloc[va_i], y_tr[va_i])], eval_sample_weight=[sw_macro[va_i]],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        oof_lgbw[va_i] = m_lgbw.predict_proba(X_tr.iloc[va_i])[:, 1]
        for k, Xo in enumerate(X_others):
            oth_lgbw[k] += m_lgbw.predict_proba(Xo)[:, 1] / n_splits

        # 1c. ExtraTrees LightGBM (high regularization, low variance)
        m_et = lgb.LGBMClassifier(
            n_estimators=2200, learning_rate=0.03, num_leaves=31, min_child_samples=35,
            extra_trees=True, subsample=0.85, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=1.5, reg_lambda=3.0, random_state=642 + fold, n_jobs=-1, verbose=-1,
        )
        m_et.fit(X_tr.iloc[tr_i], y_tr[tr_i], eval_set=[(X_tr.iloc[va_i], y_tr[va_i])],
                 callbacks=[lgb.early_stopping(80, verbose=False)])
        oof_et1[va_i] = m_et.predict_proba(X_tr.iloc[va_i])[:, 1]
        for k, Xo in enumerate(X_others):
            oth_et1[k] += m_et.predict_proba(Xo)[:, 1] / n_splits

        # 1d. XGBoost (Macro-weighted mild boost)
        m_xgb = xgb.XGBClassifier(
            n_estimators=2000, learning_rate=0.03, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=2.5,
            eval_metric="logloss", early_stopping_rounds=80, tree_method="hist",
            random_state=142 + fold, n_jobs=-1,
        )
        m_xgb.fit(X_tr.iloc[tr_i], y_tr[tr_i], eval_set=[(X_tr.iloc[va_i], y_tr[va_i])], verbose=False)
        oof_xgb1[va_i] = m_xgb.predict_proba(X_tr.iloc[va_i])[:, 1]
        for k, Xo in enumerate(X_others):
            oth_xgb1[k] += m_xgb.predict_proba(Xo)[:, 1] / n_splits

    s1_oof = 0.30 * oof_lgb1 + 0.25 * oof_lgbw + 0.15 * oof_et1 + 0.30 * oof_xgb1
    s1_others = [
        0.30 * l + 0.25 * lw + 0.15 * et + 0.30 * x
        for l, lw, et, x in zip(oth_lgb1, oth_lgbw, oth_et1, oth_xgb1)
    ]

    # --- Stage 2 (Stacking + Cross-Candidate Context) ---
    s2_tr_extra = add_stage2_group_features(tr_cand, oof_lgb1, oof_lgbw, oof_et1, oof_xgb1)
    s2_oth_extras = [
        add_stage2_group_features(df, l, lw, et, x)
        for df, l, lw, et, x in zip(other_cands, oth_lgb1, oth_lgbw, oth_et1, oth_xgb1)
    ]

    keep_core = [
        "vertical_id", "log_val", "log_inf_val", "inf_val_rank_desc", "is_max_inf_val",
        "val_rank_desc", "is_max_val", "has_suffix", "is_variant", "has_longer_same_start",
        "has_shorter_same_start", "ends_dot", "large_num_with_mag", "is_buyout_buyer",
        "is_buyout_seller", "is_buyout_both", "listing_quote_chat", "listing_quote_msg",
        "is_time_meeting", "starts_with_word", "is_range_upper", "is_range_lower",
        "num_cands_in_chat", "msg_pos_rel", "buyer_pos_rel", "oof_chat_has_price",
        "oof_full_chat_has_price", "oof_vert_full_chat", "oof_comb_text", "oof_vert_comb_text",
        "oof_next_s_word", "oof_prev_s_word",
    ]
    X_tr2 = pd.concat([X_tr[keep_core], s2_tr_extra], axis=1).astype(np.float32)
    X_oth2 = [pd.concat([Xo[keep_core], ex], axis=1).astype(np.float32) for Xo, ex in zip(X_others, s2_oth_extras)]

    oof_lgb2 = np.zeros(len(X_tr2), dtype=np.float32)
    oth_lgb2 = [np.zeros(len(X), dtype=np.float32) for X in X_oth2]
    oof_xgb2 = np.zeros(len(X_tr2), dtype=np.float32)
    oth_xgb2 = [np.zeros(len(X), dtype=np.float32) for X in X_oth2]

    for fold, (tr_i, va_i) in enumerate(folds):
        m_lgb2 = lgb.LGBMClassifier(
            n_estimators=1500, learning_rate=0.02, num_leaves=31, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=5.0,
            random_state=242 + fold, n_jobs=-1, verbose=-1,
        )
        m_lgb2.fit(
            X_tr2.iloc[tr_i], y_tr[tr_i], sample_weight=sw_macro[tr_i],
            eval_set=[(X_tr2.iloc[va_i], y_tr[va_i])], eval_sample_weight=[sw_macro[va_i]],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_lgb2[va_i] = m_lgb2.predict_proba(X_tr2.iloc[va_i])[:, 1]
        for k, Xo in enumerate(X_oth2):
            oth_lgb2[k] += m_lgb2.predict_proba(Xo)[:, 1] / n_splits

        m_xgb2 = xgb.XGBClassifier(
            n_estimators=1500, learning_rate=0.02, max_depth=4, min_child_weight=15,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=5.0,
            eval_metric="logloss", early_stopping_rounds=60, tree_method="hist",
            random_state=342 + fold, n_jobs=-1,
        )
        m_xgb2.fit(X_tr2.iloc[tr_i], y_tr[tr_i], eval_set=[(X_tr2.iloc[va_i], y_tr[va_i])], verbose=False)
        oof_xgb2[va_i] = m_xgb2.predict_proba(X_tr2.iloc[va_i])[:, 1]
        for k, Xo in enumerate(X_oth2):
            oth_xgb2[k] += m_xgb2.predict_proba(Xo)[:, 1] / n_splits

    s2_oof = 0.55 * oof_lgb2 + 0.45 * oof_xgb2
    s2_others = [0.55 * l + 0.45 * x for l, x in zip(oth_lgb2, oth_xgb2)]
    return s1_oof, s1_others, s2_oof, s2_others


def predict_dialogues(
    chat_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    cand_probs: np.ndarray,
    thresholds: Dict[str, float],
) -> List[str]:
    tmp = cand_df[["chat_id", "vertical", "span"]].copy()
    tmp["prob"] = cand_probs
    idx_best = tmp.groupby("chat_id")["prob"].idxmax()
    best_df = tmp.loc[idx_best].set_index("chat_id")

    preds: List[str] = []
    for cid, v in zip(chat_df["chat_id"], chat_df["vertical"]):
        if cid in best_df.index:
            row = best_df.loc[cid]
            if row["prob"] >= thresholds[v]:
                preds.append(row["span"])
            else:
                preds.append("NONE")
        else:
            preds.append("NONE")
    return preds


def tune_thresholds(
    chat_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    cand_probs: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    tmp = cand_df[["chat_id", "vertical", "span"]].copy()
    tmp["prob"] = cand_probs
    idx_best = tmp.groupby("chat_id")["prob"].idxmax()
    best_map = tmp.loc[idx_best].set_index("chat_id")[["span", "prob"]].to_dict("index")

    best_th: Dict[str, float] = {}
    for v in VERTICALS:
        sub = chat_df[chat_df["vertical"] == v]
        cids = sub["chat_id"].tolist()
        yt = sub["target"].tolist()
        best_f1 = -1.0
        best_t = 0.5
        for th in np.linspace(0.15, 0.85, 71):
            yp = []
            for cid in cids:
                info = best_map.get(cid)
                if info is not None and info["prob"] >= th:
                    yp.append(info["span"])
                else:
                    yp.append("NONE")
            m = compute_metrics([v] * len(yt), yt, yp)
            if m[f"F1_{v}"] > best_f1:
                best_f1 = m[f"F1_{v}"]
                best_t = float(th)
        best_th[v] = round(best_t, 3)

    preds = predict_dialogues(chat_df, cand_df, cand_probs, best_th)
    metrics = compute_metrics(chat_df["vertical"], chat_df["target"], preds)
    return best_th, metrics


def calibrate_threshold_by_target_rate(
    chat_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    cand_probs: np.ndarray,
    target_rates: Dict[str, float],
) -> Dict[str, float]:
    """Find per-vertical probability threshold that matches target non-NONE prevalence on test."""
    tmp = cand_df[["chat_id", "vertical", "span"]].copy()
    tmp["prob"] = cand_probs
    idx_best = tmp.groupby("chat_id")["prob"].idxmax()
    best_map = tmp.loc[idx_best].set_index("chat_id")["prob"].to_dict()

    th_rate: Dict[str, float] = {}
    for v in VERTICALS:
        sub = chat_df[chat_df["vertical"] == v]
        probs = np.array([best_map.get(cid, 0.0) for cid in sub["chat_id"]], dtype=np.float32)
        k_pos = int(round(target_rates[v] * len(probs)))
        if k_pos <= 0:
            th_rate[v] = 0.85
        elif k_pos >= len(probs):
            th_rate[v] = 0.15
        else:
            s_probs = np.sort(probs)[::-1]
            th_rate[v] = round(float(0.5 * (s_probs[k_pos - 1] + s_probs[k_pos])), 4)
    return th_rate


def verify_and_save_submission(test_rows: List[dict], preds: List[str], out_path: str):
    assert len(test_rows) == len(preds), f"Length mismatch: {len(test_rows)} vs {len(preds)}"
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["chat_id", "target_price"])
        for r, p in zip(test_rows, preds):
            p_clean = p if (p and isinstance(p, str)) else "NONE"
            writer.writerow([str(r["chat_id"]), p_clean])

    with open(out_path, "r", encoding="utf-8", newline="") as f:
        reader = list(csv.reader(f))
    assert reader[0] == ["chat_id", "target_price"], f"Bad header: {reader[0]}"
    assert len(reader) - 1 == len(test_rows), f"Bad row count: {len(reader)-1}"
    assert {str(r["chat_id"]) for r in test_rows} == {row[0] for row in reader[1:]}, "chat_id set mismatch!"
    assert sum(1 for row in reader[1:] if len(row) != 2 or row[1] == "") == 0, "Empty fields found!"
    print(f"\nVerified submission saved to {out_path} ({len(test_rows)} rows, 0 empty fields)")


def main():
    t_start = time.time()
    print("=== STEP 1: Validation Run v3 (train -> val) ===")
    train_rows = load_csv(f"{DATA_DIR}/train.csv")
    val_rows = load_csv(f"{DATA_DIR}/val.csv")
    test_rows = load_csv(f"{DATA_DIR}/test.csv")

    tr_cand, tr_chat = build_datasets(train_rows, has_target=True)
    va_cand, va_chat = build_datasets(val_rows, has_target=True)
    te_cand, te_chat = build_datasets(test_rows, has_target=False)
    print(f"Cleaned candidates (no PII tags): train={len(tr_cand)}, val={len(va_cand)}, test={len(te_cand)}")

    tr_cand_f, [va_cand_f] = fit_oof_text_features(tr_cand, [va_cand], tr_chat, [va_chat], n_splits=5)
    feature_cols = [c for c in tr_cand_f.columns if c not in META_COLS]
    print(f"Total features: {len(feature_cols)}")

    s1_oof, [s1_val], s2_oof, [s2_val] = train_two_stage_models(tr_cand_f, [va_cand_f], feature_cols, n_splits=5)
    oof_final = 0.40 * s1_oof + 0.60 * s2_oof
    val_final = 0.40 * s1_val + 0.60 * s2_val

    th_s1, m_tr_s1 = tune_thresholds(tr_chat, tr_cand_f, s1_oof)
    th_s2, m_tr_s2 = tune_thresholds(tr_chat, tr_cand_f, s2_oof)
    th_fin, m_tr_fin = tune_thresholds(tr_chat, tr_cand_f, oof_final)

    print("\n--- Train OOF ---")
    print("Stage 1 OOF   :", format_metrics(m_tr_s1), "th=", th_s1)
    print("Stage 2 OOF   :", format_metrics(m_tr_s2), "th=", th_s2)
    print("Blend S1+S2   :", format_metrics(m_tr_fin), "th=", th_fin)

    print("\n--- Honest Val Evaluation (using Train-OOF thresholds) ---")
    for name, vp, th in [
        ("Val Stage 1  ", s1_val, th_s1),
        ("Val Stage 2  ", s2_val, th_s2),
        ("Val S1+S2    ", val_final, th_fin),
    ]:
        preds = predict_dialogues(va_chat, va_cand_f, vp, th)
        m = compute_metrics(va_chat["vertical"], va_chat["target"], preds)
        print(f"{name}: {format_metrics(m)}")

    th_val_opt, m_val_opt = tune_thresholds(va_chat, va_cand_f, val_final)
    print("Val S1+S2 (val-tuned):", format_metrics(m_val_opt), "th=", th_val_opt)

    # === STEP 2: Full-data (train + val) refit for final test submission ===
    print("\n=== STEP 2: Final Refit v3 on train + val (23,497 dialogues) -> test.csv ===")
    full_rows = train_rows + val_rows
    full_cand, full_chat = build_datasets(full_rows, has_target=True)
    full_cand_f, [te_cand_f] = fit_oof_text_features(full_cand, [te_cand], full_chat, [te_chat], n_splits=5)

    s1_full_oof, [s1_te], s2_full_oof, [s2_te] = train_two_stage_models(
        full_cand_f, [te_cand_f], feature_cols, n_splits=5
    )
    full_oof = 0.40 * s1_full_oof + 0.60 * s2_full_oof
    te_final = 0.40 * s1_te + 0.60 * s2_te

    th_full_oof, m_full_oof = tune_thresholds(full_chat, full_cand_f, full_oof)
    print("Full (train+val) OOF:", format_metrics(m_full_oof), "th=", th_full_oof)

    # Also tune OOF specifically on the VAL slice of full_oof (leak-free wrt full model!)
    val_ids_set = set(va_chat["chat_id"])
    full_chat_val_slice = full_chat[full_chat["chat_id"].isin(val_ids_set)].reset_index(drop=True)
    val_cand_mask = full_cand_f["chat_id"].isin(val_ids_set).values
    th_val_slice_oof, m_val_slice_oof = tune_thresholds(
        full_chat_val_slice,
        full_cand_f.loc[val_cand_mask].reset_index(drop=True),
        full_oof[val_cand_mask],
    )
    print("Val-slice OOF (in full):", format_metrics(m_val_slice_oof), "th=", th_val_slice_oof)

    # Rate-matched thresholds against val true positive rate (prevents Realty/Services FP overshoot!)
    val_true_rates = {
        v: float((va_chat[va_chat["vertical"] == v]["target"] != "NONE").mean())
        for v in VERTICALS
    }
    th_rate_te = calibrate_threshold_by_target_rate(te_chat, te_cand_f, te_final, val_true_rates)
    print("Rate-matched test th :", th_rate_te)

    # Smooth combination: 35% full OOF + 35% val-slice OOF + 30% val-rate-matched
    th_deploy = {
        v: round(0.35 * th_full_oof[v] + 0.35 * th_val_slice_oof[v] + 0.30 * th_rate_te[v], 4)
        for v in VERTICALS
    }
    print("Final deploy thresholds:", th_deploy)

    te_preds = predict_dialogues(te_chat, te_cand_f, te_final, th_deploy)

    te_df_check = pd.DataFrame({"vertical": te_chat["vertical"], "pred": te_preds})
    print("\nPredicted non-NONE rate on TEST vs ground-truth VAL:")
    for v in VERTICALS:
        te_sub = te_df_check[te_df_check["vertical"] == v]
        va_sub = va_chat[va_chat["vertical"] == v]
        te_rate = (te_sub["pred"] != "NONE").mean() * 100
        va_rate = (va_sub["target"] != "NONE").mean() * 100
        print(f"  {v:10s}: test_pred={te_rate:5.2f}% ({(te_sub['pred'] != 'NONE').sum()}/{len(te_sub)}) | val_true={va_rate:5.2f}% ({(va_sub['target'] != 'NONE').sum()}/{len(va_sub)})")

    # Backup v2 answer.csv and compare diff count
    if os.path.exists(SUB_PATH):
        old_df = pd.read_csv(SUB_PATH, dtype=str)
        old_df.to_csv(os.path.join(OUT_DIR, "answer_v2_085605.csv"), index=False)
        diff_cnt = sum(p1 != p2 for p1, p2 in zip(old_df["target_price"], te_preds))
        print(f"\nChanged predictions vs v2 (0.85605): {diff_cnt} / {len(te_preds)} dialogues")

    verify_and_save_submission(test_rows, te_preds, SUB_PATH)
    print(f"All done in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
