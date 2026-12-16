import csv, json, re
from collections import Counter

def load_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

train = load_csv("avito_price/data/train.csv")
val = load_csv("avito_price/data/val.csv")

# Analyze suffix patterns of targets
suffixes = Counter()
prefixes = Counter()
range_examples = []
punct_end = Counter()
multi_word = Counter()

for r in train:
    t = r["target"]
    if t == "NONE":
        continue
    # Check ending character
    if not t[-1].isalnum():
        punct_end[t[-1]] += 1
    # Split into number part and trailing text
    m = re.match(r"^(\d[\d\s.,]*)(.*)$", t)
    if m:
        num_part, suf = m.group(1), m.group(2)
        suffixes[suf] += 1
    else:
        suffixes["<NO_LEAD_DIGIT>"] += 1
    # Check if there is text before target in buyer msg
    msgs = json.loads(r["payload"])
    for msg in msgs:
        if not msg["side"] and t in msg["text"]:
            idx = msg["text"].find(t)
            before = msg["text"][max(0, idx-15):idx]
            after = msg["text"][idx+len(t):idx+len(t)+15]
            if re.search(r"[-–—]|до\s*$", before) and len(range_examples) < 25:
                range_examples.append((r["vertical"], t, msg["text"][max(0, idx-25):idx+len(t)+20]))
            break

print("Top 40 suffixes after leading digits:")
for s, c in suffixes.most_common(40):
    print(f"  {s!r:20s}: {c}")

print("\nNon-alnum ending chars in target:")
print(" ", punct_end.most_common(20))

print("\nSample range contexts (before has -, –, — or 'до'):")
for v, t, ctx in range_examples[:20]:
    print(f"  [{v:9s}] target={t!r:18s} | ctx={ctx!r}")

# Check how many targets have trailing dot/punct vs what's right after target in text
after_dot = 0
target_has_dot = 0
after_currency_not_included = Counter()
for r in train:
    t = r["target"]
    if t == "NONE":
        continue
    if t.endswith("."):
        target_has_dot += 1
    msgs = json.loads(r["payload"])
    for msg in msgs:
        if not msg["side"] and t in msg["text"]:
            idx = msg["text"].find(t)
            after = msg["text"][idx+len(t):idx+len(t)+12]
            m_after = re.match(r"^(\s*[.,₽рРтТкКмМ$€]+|\s+(?:руб\w*|тыс\w*|р\.?|к|млн\.?|лям\w*))", after, re.I)
            if m_after:
                after_currency_not_included[m_after.group(1)] += 1
            break

print(f"\nTargets ending with '.': {target_has_dot}")
print("Top 25 currency/unit tokens immediately AFTER target (NOT included in target):")
for s, c in after_currency_not_included.most_common(25):
    print(f"  {s!r:20s}: {c}")
