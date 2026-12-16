import json
import re
from collections import Counter
import csv

def load_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows

for name in ["train", "val", "test"]:
    rows = load_csv(f"avito_price/data/{name}.csv")
    print(f"=== {name}.csv: {len(rows)} rows, cols={list(rows[0].keys())} ===")
    verts = Counter(r["vertical"] for r in rows)
    print("  Verticals:", dict(verts))
    if "target" in rows[0]:
        none_by_v = Counter()
        tot_by_v = Counter()
        not_in_buyer = 0
        not_in_any = 0
        in_seller_only = 0
        non_none = 0
        multi_occ = 0
        no_digits = []
        target_lens = []
        weird_targets = []
        for r in rows:
            v = r["vertical"]
            t = r["target"]
            tot_by_v[v] += 1
            if t == "NONE":
                none_by_v[v] += 1
                continue
            non_none += 1
            target_lens.append(len(t))
            msgs = json.loads(r["payload"])
            buyer_texts = [m["text"] for m in msgs if not m["side"]]
            seller_texts = [m["text"] for m in msgs if m["side"]]
            in_buyer = any(t in txt for txt in buyer_texts)
            in_seller = any(t in txt for txt in seller_texts)
            if not in_buyer:
                not_in_buyer += 1
                if in_seller:
                    in_seller_only += 1
                else:
                    not_in_any += 1
                if len(weird_targets) < 20:
                    weird_targets.append((r["chat_id"], v, t, msgs))
            if not re.search(r"\d", t):
                no_digits.append((r["chat_id"], v, t))
        print(f"  Non-NONE total: {non_none} ({non_none/len(rows)*100:.2f}%)")
        for v in sorted(tot_by_v):
            nn = tot_by_v[v] - none_by_v[v]
            print(f"    {v:10s}: total={tot_by_v[v]:5d}, non-NONE={nn:5d} ({nn/tot_by_v[v]*100:5.2f}%)")
        print(f"  Target NOT substring of any buyer msg: {not_in_buyer} ({not_in_buyer/max(non_none,1)*100:.2f}%) | seller_only={in_seller_only}, not_in_any={not_in_any}")
        print(f"  Target without digits: {len(no_digits)} ({len(no_digits)/max(non_none,1)*100:.2f}%)")
        if no_digits[:15]:
            print("    Sample no-digit targets:", [x[2] for x in no_digits[:15]])
        if name == "train" and weird_targets:
            print("  Sample targets NOT in buyer msgs (first 10):")
            for cid, v, t, msgs in weird_targets[:10]:
                print(f"    [{cid} | {v}] target={t!r}")
                for m in msgs:
                    who = "S" if m["side"] else "B"
                    print(f"      {who}: {m['text']!r}")
    # check chat_id format
    sample_ids = [r["chat_id"] for r in rows[:5]]
    leading_zero = sum(1 for r in rows if r["chat_id"].startswith("0") and len(r["chat_id"]) > 1)
    print(f"  Sample chat_ids: {sample_ids}, leading_zero_count={leading_zero}")
    # message counts & lengths
    msg_counts = [len(json.loads(r["payload"])) for r in rows]
    char_lens = [sum(len(m["text"]) for m in json.loads(r["payload"])) for r in rows]
    print(f"  Msg count: min={min(msg_counts)}, med={sorted(msg_counts)[len(msg_counts)//2]}, p95={sorted(msg_counts)[int(len(msg_counts)*0.95)]}, max={max(msg_counts)}")
    print(f"  Char len:  min={min(char_lens)}, med={sorted(char_lens)[len(char_lens)//2]}, p95={sorted(char_lens)[int(len(char_lens)*0.95)]}, max={max(char_lens)}")
