"""Recompute the paper's tables, question groups and intervals from results/. Needs only NumPy.

Run: uv run --no-project --with numpy python reproduce.py
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent / "results"
FIVE = list("ABCDE")
bad = n_checks = 0


def load(name):
    d = json.loads((HERE / f"{name}.json").read_text())
    return {k: np.array(list(map(int, v["correct"])), float) for k, v in d["conditions"].items()}, d


def mean(x, names):
    return np.mean([x[k] for k in names], 0)


def interval(d):
    rng = np.random.default_rng(2026)
    n = len(d)
    z = np.concatenate([d[rng.integers(n, size=(250, n))].mean(1) for _ in range(40)])
    return 100 * np.r_[d.mean(), np.percentile(z, [2.5, 97.5])]


def check(label, got, want, tol=0.0051):
    global bad, n_checks
    got, want = np.atleast_1d(got), np.atleast_1d(want)
    ok = np.all(np.abs(got - want) <= tol + 1e-9)
    n_checks += 1
    bad += not ok
    print("ok  " if ok else "FAIL", label, np.round(got, 3).tolist(), "" if ok else f"paper {want.tolist()}")


rand = lambda x: [k for k in x if k.startswith("random_")]
g14, _ = load("gsm8k_1.4b_l4"); g27, _ = load("gsm8k_2.7b_a100"); g27l, _ = load("gsm8k_2.7b_l4")
t14, dt14 = load("tabmwp_1.4b_l4"); t27, dt27 = load("tabmwp_2.7b_a100")
a14, _ = load("gsm8k_1.4b_a100"); b14, _ = load("tabmwp_1.4b_a100")

print("\nTable 1")
for name, x, row in [("1.4B GSM8K", g14, [59.36, 49.66, 51.06, 59.74, 8.68, 6.63, 10.78]), ("2.7B GSM8K", g27, [73.47, 68.16, 68.34, 73.05, 4.71, 2.55, 6.91]),
                     ("1.4B TabMWP", t14, [60.50, 53.50, 54.83, 61.20, 6.38, 4.25, 8.45]), ("2.7B TabMWP", t27, [74.40, 64.90, 65.40, 71.70, 6.30, 4.03, 8.58])]:
    r, s = mean(x, rand(x)), mean(x, "AB")
    check(name, np.r_[100 * x["earlier"].mean(), 100 * x["final"].mean(), 100 * r.mean(), 100 * s.mean(), interval(s - r)], row, .0101)
    assert min(x[k].sum() for k in FIVE) > max(x[k].sum() for k in rand(x))  # every edit beats every random edit

print("\nFive searches")
for name, x, vs, want in [("1.4B GSM8K - random", g14, None, [7.80, 5.86, 9.79]), ("2.7B GSM8K - random", g27, None, [4.22, 2.11, 6.33]), ("1.4B TabMWP - random", t14, None, [5.97, 3.95, 7.97]),
                          ("2.7B TabMWP - random", t27, None, [6.50, 4.30, 8.72]), ("1.4B GSM8K - earlier", g14, "earlier", [-.50, -2.49, 1.47]), ("1.4B TabMWP - earlier", t14, "earlier", [.30, -1.58, 2.18]),
                          ("2.7B GSM8K - earlier", g27, "earlier", [-.91, -2.84, 1.02]), ("2.7B TabMWP - earlier", t27, "earlier", [-2.50, -4.58, -.42]), ("1.4B GSM8K - average", g14, "average", [1.62, -.35, 3.64])]:
    check(name, interval(mean(x, FIVE) - mean(x, [vs] if vs else rand(x))), want, .0101)
check("GSM8K correct, 1.4B A-E", [g14[k].sum() for k in FIVE], [770, 806, 767, 772, 767])
check("GSM8K correct, 2.7B A-E", [g27[k].sum() for k in FIVE], [968, 959, 953, 955, 950])

print("\nQuestion groups (Figure 1, Table 2 and text)")
groups = lambda x: [(x["earlier"] == a) & (x["final"] == b) for a, b in ((1, 0), (0, 1), (1, 1), (0, 0))]
for name, x, size, sel, rnd in [("1.4B GSM8K", g14, [234, 106, 549, 430], [162, 51.5, 507.5, 67], [55.6, 79.6, 507.3, 31]), ("1.4B TabMWP", t14, [127, 57, 478, 338], [88.5, 22.5, 462, 39], [34.75, 45.75, 452.75, 15])]:
    m = groups(x)
    check(name + " sizes", [i.sum() for i in m], size)
    check(name + " selected", [mean(x, "AB")[i].sum() for i in m], sel, .051)
    check(name + " random", [mean(x, rand(x))[i].sum() for i in m], rnd, .051)
eo, fo = groups(g14)[:2]
for name, ks, want in [("random", rand(g14), [673.5, 55.6, 79.6]), ("weight change", ["weight_change"], [686, 56, 84]), ("activation change", ["activation_change"], [691, 94, 64]), ("activation", ["activation"], [696, 89, 64]),
                       ("layer mix A", ["layer_mix_A"], [713, 104, 60]), ("layer mix B", ["layer_mix_B"], [713, 104, 60]), ("reference token, tuned", ["reference_token_tuned"], [724, 113, 67]), ("all units", ["all_units"], [726, 109, 61]),
                       ("average", ["average"], [755, 142, 45]), ("selected", FIVE, [776.4, 158.8, 48.6])]:
    v = mean(g14, ks); check("Table 2 " + name, [v.sum(), v[eo].sum(), v[fo].sum()], want, .051)
eo, fo = groups(g27)[:2]
check("2.7B GSM8K groups", [eo.sum(), fo.sum(), mean(g27, FIVE)[eo].sum(), mean(g27, FIVE)[fo].sum(), mean(g27, rand(g27))[eo].sum(), mean(g27, rand(g27))[fo].sum()], [172, 102, 119.6, 45.2, 29.3, 87.9], .051)
eo, fo = groups(t27)[:2]
check("2.7B TabMWP groups", [eo.sum(), fo.sum(), *(t27[k][eo].sum() for k in "AB"), *(t27[k][fo].sum() for k in "AB"), mean(t27, rand(t27))[fo].sum()], [149, 54, 94, 92, 25, 27, 41.5])
s, e, f = g27l["A"], g27l["earlier"], g27l["final"]
check("Opening example", [s.sum(), e.sum(), (s * (1 - e)).sum(), (e * (1 - s)).sum(), ((1 - s) * e * f).sum(), ((1 - s) * e * (1 - f)).sum(), (s * (1 - e) * f).sum(), (s * (1 - e) * (1 - f)).sum()], [966, 966, 95, 95, 50, 45, 51, 44])
check("1.4B TabMWP edit A against earlier", [t14["A"].sum(), t14["earlier"].sum(), (t14["A"] * (1 - t14["earlier"])).sum()], [605, 605, 58])
check("Questions changed across devices", (g27["final"] != g27l["final"]).sum(), 31)

print("\nOther comparisons")
check("selected - layer mix", interval(mean(g14, "AB") - mean(g14, ["layer_mix_A", "layer_mix_B"])), [5.69, 3.45, 8.00], .0101)
check("A - tuned reference token", interval(g14["A"] - g14["reference_token_tuned"]), [3.49, .83, 6.07], .0101)
check("sweep 10, 20, 50%", [100 * mean(g14, [f"sweep1_{p}pct", f"sweep2_{p}pct"]).mean() for p in (10, 20, 50)], [56.0, 59.4, 60.9], .051)
for name, d, x, want in [("explicit answers, 1.4B", dt14, t14, [7.08]), ("explicit answers, 2.7B", dt27, t27, [3.80, 1.35, 6.25])]:
    y = {k: x[k] * np.array(list(map(int, d["conditions"][k]["explicit"]))) for k in x}
    check(name, interval(mean(y, "AB") - mean(y, rand(y)))[:len(want)], want, .0101)
sv, _ = load("svamp_1.4b_l4"); ar, _ = load("arith_1.4b_l4")
check("SVAMP - final", interval(mean(sv, "AB") - sv["final"]), [5.00, 2.40, 7.65], .0101)
check("SVAMP test only", interval((mean(sv, "AB") - sv["final"])[700:]), [4.17, 0, 8.50], .0101)
check("arithmetic - final", interval(mean(ar, "AB") - ar["final"]), [-1.70, -3.70, .30], .0101)

print("\nLong inputs (Tables 3 and 4, Figure 2)")
L = {s: json.loads((HERE / f"long_{s}.json").read_text()) for s in ("1.4b", "2.7b")}
def lg(s, key, names): return mean({k: np.array(v, float) for k, v in L[s][key]["scores"].items()}, names)
pen = lambda s, k: interval(lg(s, k, "AB") - lg(s, k, ["no_penalty_A", "no_penalty_B"]))
for k, want in {"passkey_math_32k": [6, 1, 11.5], "passkey_math_62k": [4, -2.5, 11], "passkey_wiki_32k": [.5, 0, 1.5], "passkey_wiki_62k": [3, .5, 6], "tracking_math_32k": [-6.3, -10.5, -2.3],
                "tracking_math_62k": [-8.7, -12.8, -4.9], "tracking_wiki_32k": [1.8, -1.3, 5.5], "tracking_wiki_62k": [-1, -3.8, 1.8]}.items(): check("1.4B penalty " + k, pen("1.4b", k), want, .051)
for k, want in {"passkey_math_62k": [-5, -9, -1.5], "tracking_math_32k": [-3.1, -7, .7], "tracking_math_62k": [-7.4, -11.4, -3.6]}.items(): check("2.7B penalty " + k, pen("2.7b", k), want, .051)
cols = ["passkey_math_32k", "passkey_math_62k", "tracking_math_32k", "tracking_math_62k"]
for name, ks, want in [("final", ["final"], [100, 98, 67.4, 58.8]), ("earlier", ["earlier"], [0] * 4), ("average", ["mix_50"], [18, 0, .8, 0]), ("random", ["random_201", "random_202"], [100, 60.5, 67.3, 48.6]), ("selected", FIVE, [99.2, 79.6, 65, 50.7]),
                       ("with penalty", "AB", [99.5, 81.5, 65.7, 47.4]), ("without", ["no_penalty_A", "no_penalty_B"], [100, 86.5, 68.8, 54.8])]:
    check("Table 4 " + name, [100 * lg("2.7b", k, ks).mean() for k in cols], want, .051)
check("2.7B selected - final, 62k", interval(lg("2.7b", cols[1], FIVE) - lg("2.7b", cols[1], ["final"])), [-18.4, -25.2, -12.2], .051)
check("2.7B selected - random, 62k", interval(lg("2.7b", cols[1], FIVE) - lg("2.7b", cols[1], ["random_201", "random_202"])), [19.1, 12.6, 26.1], .051)
for k, want in ((cols[2], [-7.4, -12.1, -2.9]), (cols[3], [-5.7, -9.7, -1.9])): check("1.4B C,D,E - final " + k, interval(lg("1.4b", k, "CDE") - lg("1.4b", k, ["final"])), want, .051)
T3 = {"final": [50.3, 53.4, 85, 69, 68.2, 64.9, 100, 98], "mix_10": [52.1, 55, 86, 53, 68, 68.5, 100, 42], "mix_25": [55.1, 56.9, 73, 16, 69.9, 69.5, 100, 0], "mix_40": [56.1, 58.5, 50, 0, 72.9, 72.8, 68, 0], "mix_50": [57.2, 58.1, 37, 0, 71.3, 73.2, 18, 0], "selected": [58.8, 60.7, 87.6, 65.6, 72.6, 71.9, 99.2, 79.6]}
for k, want in T3.items():
    ks = FIVE if k == "selected" else [k]
    check("Table 3 " + k, [100 * v.mean() for v in (mean(a14, ks), mean(b14, ks), lg("1.4b", cols[0], ks), lg("1.4b", cols[1], ks), mean(g27, ks), mean(t27, ks), lg("2.7b", cols[0], ks), lg("2.7b", cols[1], ks))], want, .051)
check("1.4B GSM8K - 10% mix", interval(mean(a14, FIVE) - a14["mix_10"]), [6.7, 4.4, 9.0], .051)
check("2.7B GSM8K - 10% mix", interval(mean(g27, FIVE) - g27["mix_10"]), [4.5, 2.4, 6.8], .051)
for k, want in (("mix_10", [7.4, 3.6, 11.4]), ("mix_25", [7.2, 1.8, 12.6])): check("1.4B tracking, " + k + " - selected", interval(lg("1.4b", cols[2], [k]) - lg("1.4b", cols[2], FIVE)), want, .051)

print(f"\n{n_checks - bad} of {n_checks} checks match the paper")
raise SystemExit(bool(bad))