import sys, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scipy import stats as sstats
from src.calibration import calibrate_stratified, alpha_feasibility, _crc_index

n, G, delta = 888, 4, 0.05
labels = np.ones(n*G, dtype=bool)
groups = np.repeat(np.arange(G), n)
print("=== 每组取第 k 小 (n=888) ===")
for a in [0.005, 0.01, 0.02, 0.05, 0.1]:
    k_a = int(np.floor((n+1)*a)); k_b = int(np.floor((n+1)*a/G)); k_c = _crc_index(n, a, delta/G)
    print(f"alpha={a:.3f}  alpha口径 k={k_a} ({k_a/(n+1):.4%})  alpha/G k={k_b} ({k_b/(n+1):.4%})  crc k={k_c} ({k_c/(n+1):.4%})")
print()
print("=== 可行下限 ===")
for lv in ["alpha", "alpha/G", "crc"]:
    f = alpha_feasibility(labels, groups, G, level=lv, delta=delta)
    bound = f["alpha_lower_bound"]
    print(lv, format(bound, ".4%"))
print()
params = [(2,5),(3,4),(2.5,6),(4,5)]
dists = [sstats.beta(a,b) for a,b in params]
rng = np.random.default_rng(7)
trials = 3000
alpha = 0.05
res = {lv: {"viol":0, "fpr":[], "k":[]} for lv in ["alpha","alpha/G","crc"]}
for t in range(trials):
    scores = np.concatenate([d.rvs(n, random_state=rng) for d in dists])
    for lv in res:
        thr, ks = calibrate_stratified(scores, labels, groups, alpha, G, level=lv, delta=delta)
        worst = max(float(d.cdf(thr)) for d in dists)
        res[lv]["fpr"].append(worst)
        res[lv]["k"].append(min(ks))
        if worst > alpha: res[lv]["viol"] += 1
print(f"=== 蒙特卡洛 {trials} 次, alpha=5%, 目标置信 95% ===")
for lv, r in res.items():
    f = np.array(r["fpr"])
    viol = r["viol"]/trials
    print(lv, "越界比例="+format(viol,".2%"), "真实最坏组误伤率 均值="+format(f.mean(),".2%"), "中位="+format(float(np.median(f)),".2%"), "最大="+format(f.max(),".2%"))
