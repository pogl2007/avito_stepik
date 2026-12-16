from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def compute_metrics(
    verticals: Iterable[str],
    y_true: Iterable[str],
    y_pred: Iterable[str],
) -> Dict[str, float]:
    """Exact Stepik Macro-F1 metric across the 4 Avito verticals."""
    P = defaultdict(int)
    T = defaultdict(int)
    C = defaultdict(int)

    for v, t, p in zip(verticals, y_true, y_pred):
        t_is = t != "NONE"
        p_is = p != "NONE"
        if p_is:
            P[v] += 1
        if t_is:
            T[v] += 1
        if t_is and p_is and t == p:
            C[v] += 1

    res: Dict[str, float] = {}
    f1s: List[float] = []
    for v in VERTICALS:
        denom = P[v] + T[v]
        f1 = (2.0 * C[v] / denom) if denom > 0 else 0.0
        res[f"F1_{v}"] = f1
        res[f"P_{v}"] = P[v]
        res[f"T_{v}"] = T[v]
        res[f"C_{v}"] = C[v]
        f1s.append(f1)

    res["macro_f1"] = sum(f1s) / len(VERTICALS)
    return res


def format_metrics(m: Dict[str, float]) -> str:
    parts = [f"Macro-F1: {m['macro_f1']:.5f}"]
    for v in VERTICALS:
        parts.append(
            f"{v}: {m[f'F1_{v}']:.4f} (C={m[f'C_{v}']}/P={m[f'P_{v}']}/T={m[f'T_{v}']})"
        )
    return " | ".join(parts)


if __name__ == "__main__":
    # Verify against Stepik example from task description
    vs = ["Goods"] * 5
    yt = ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"]
    yp = ["13 тысяч", "1 лям", "8к", "NONE", "NONE"]
    m = compute_metrics(vs, yt, yp)
    assert abs(m["F1_Goods"] - 1 / 3) < 1e-9, f"Expected 1/3, got {m['F1_Goods']}"
    print("Metric self-test PASSED:", format_metrics(m))
