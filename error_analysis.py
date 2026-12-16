import pandas as pd
from collections import Counter

df = pd.read_csv("avito_price/output/val_preds_v1.csv", dtype={"chat_id": str})
df["target"] = df["target"].fillna("NONE")
df["pred"] = df["pred"].fillna("NONE")

print("=== Error breakdown by vertical ===")
for v in ["Goods", "Transport", "Realty", "Services"]:
    sub = df[df["vertical"] == v]
    fp = sub[(sub["target"] == "NONE") & (sub["pred"] != "NONE")]
    fn = sub[(sub["target"] != "NONE") & (sub["pred"] == "NONE")]
    mismatch = sub[(sub["target"] != "NONE") & (sub["pred"] != "NONE") & (sub["target"] != sub["pred"])]
    exact = sub[(sub["target"] != "NONE") & (sub["target"] == sub["pred"])]
    print(f"{v:10s} | Exact={len(exact):3d} | FP(extra)={len(fp):3d} | FN(miss)={len(fn):3d} | Mismatch(wrong span/num)={len(mismatch):3d}")

print("\n=== Top 15 SERVICES False Positives (target=NONE, pred!=NONE) ===")
s_fp = df[(df["vertical"] == "Services") & (df["target"] == "NONE") & (df["pred"] != "NONE")].sort_values("top_prob", ascending=False)
for _, r in s_fp.head(15).iterrows():
    txt = str(r["full_text"]).replace("\n", " | ")[:220]
    print(f"  p={r['top_prob']:.3f} pred={r['pred']!r:15s} | {txt}")

print("\n=== Top 15 SERVICES False Negatives (target!=NONE, pred=NONE) ===")
s_fn = df[(df["vertical"] == "Services") & (df["target"] != "NONE") & (df["pred"] == "NONE")].sort_values("top_prob", ascending=False)
for _, r in s_fn.head(15).iterrows():
    txt = str(r["full_text"]).replace("\n", " | ")[:220]
    print(f"  p={r['top_prob']:.3f} target={r['target']!r:15s} top={r['top_span']!r:15s} | {txt}")

print("\n=== Top 15 MISMATCHES across all verticals (both non-NONE, but text differs) ===")
mm = df[(df["target"] != "NONE") & (df["pred"] != "NONE") & (df["target"] != df["pred"])].sort_values("top_prob", ascending=False)
for _, r in mm.head(20).iterrows():
    txt = str(r["full_text"]).replace("\n", " | ")[:180]
    print(f"  [{r['vertical']:9s}] p={r['top_prob']:.3f} target={r['target']!r:16s} pred={r['pred']!r:16s} | {txt}")
