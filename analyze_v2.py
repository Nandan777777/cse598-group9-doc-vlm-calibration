"""
CSE 598 Group 9 -- final experiment, analysis step.

Reads results_v2/raw_v2.csv (from run_v2.py) and produces the numbers + plots for the final slides/report.

Method (follows proposal feedback):
  1. Drop broken fp16 outputs (reported separately).
  2. Split by DOCUMENT into dev (40%) / test (60%); every question and degraded copy of a page stays together.
  3. Raw confidence = a score, not a probability. On DEV, fit a mapping score -> P(correct)
     (Platt / logistic regression on the logit of the score). Two deployable variants:
        - "clean-fit": fitted on clean dev pages only            (what most teams would do; tests H2)
        - "mixed-fit": fitted on all degraded dev pages
     plus an "oracle": fitted per condition on TEST labels (diagnostic ceiling, NOT deployable).
  4. On TEST: accuracy, ECE (10 bins), AUROC, and coverage at 95% precision using a threshold chosen on DEV.
  5. 95% CIs by cluster bootstrap over documents (1,000 resamples).
Correctness = ANLS >= 0.5 (primary); exact match reported as a secondary check.

Usage:  python analyze_v2.py            (optional: CORRECT=correct_em python analyze_v2.py)
"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

OUT = "results_v2"
CORRECT = os.environ.get("CORRECT", "correct_anls")
SEED, B = 0, 1000
rng = np.random.default_rng(SEED)
ORDER = ["clean", "res_0.35", "res_0.25", "res_0.15", "res_0.10"]
SIGNALS = {"conf_token": "Token probability", "conf_verbal": "Verbalized"}

d = pd.read_csv(f"{OUT}/raw_v2.csv")
d["condition"] = pd.Categorical(d.condition, ORDER, ordered=True)
n_broken = int(d.broken.sum())
broken_by = d.groupby("condition", observed=True).broken.sum()
d = d[d.broken == 0].copy()
y_all = d[CORRECT].astype(int)

# ---------- document-level split ----------
docs = np.array(sorted(d.doc_id.unique()))
rng.shuffle(docs)
dev_docs = set(docs[: int(0.4 * len(docs))])
d["split"] = np.where(d.doc_id.isin(dev_docs), "dev", "test")

# ---------- helpers ----------
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))

def fit_map(scores, y):
    m = LogisticRegression(C=1e4)  # Platt scaling; ~unregularized
    if len(np.unique(y)) < 2:
        return lambda s: np.full(len(s), y.mean())
    m.fit(logit(scores).reshape(-1, 1), y)
    return lambda s: m.predict_proba(logit(np.asarray(s)).reshape(-1, 1))[:, 1]

def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y, float)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e

def auroc(p, y):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan

def threshold_for_precision(p, y, target=0.95):
    """Lowest threshold on DEV whose accepted set has precision >= target."""
    order = np.argsort(-p)
    ps, ys = p[order], np.asarray(y)[order]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(prec >= target)[0]
    return ps[ok.max()] if len(ok) else 1.01

def accept_stats(p, y, t):
    acc = p >= t
    cov = acc.mean()
    prec = np.asarray(y)[acc].mean() if acc.any() else np.nan
    return cov, prec

def cluster_boot(df, fn):
    groups = {k: g for k, g in df.groupby("doc_id")}
    keys = list(groups)
    vals = []
    for _ in range(B):
        samp = pd.concat([groups[k] for k in rng.choice(keys, len(keys))])
        vals.append(fn(samp))
    vals = np.array(vals, float)
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5)

dev, test = d[d.split == "dev"], d[d.split == "test"]
rows = []
for sig, sname in SIGNALS.items():
    dv = dev.dropna(subset=[sig]); ts = test.dropna(subset=[sig])
    f_clean = fit_map(dv[dv.condition == "clean"][sig].values, dv[dv.condition == "clean"][CORRECT].values)
    f_mixed = fit_map(dv[sig].values, dv[CORRECT].values)
    t_clean = threshold_for_precision(f_clean(dv[dv.condition == "clean"][sig].values), dv[dv.condition == "clean"][CORRECT].values)
    t_mixed = threshold_for_precision(f_mixed(dv[sig].values), dv[CORRECT].values)
    for cond in ORDER:
        g = ts[ts.condition == cond]
        if len(g) < 5:
            continue
        y = g[CORRECT].values
        raw = g[sig].values
        pc, pm = f_clean(raw), f_mixed(raw)
        f_or = fit_map(raw, y)  # oracle: uses test labels
        cov_c, prec_c = accept_stats(pc, y, t_clean)
        cov_m, prec_m = accept_stats(pm, y, t_mixed)
        lo, hi = cluster_boot(g, lambda s: ece(f_clean(s[sig].values), s[CORRECT].values))
        rows.append(dict(signal=sname, condition=cond, n=len(g), n_docs=g.doc_id.nunique(),
                         accuracy=y.mean(), mean_raw_conf=raw.mean(),
                         ece_raw=ece(raw, y), ece_cleanfit=ece(pc, y), ece_cleanfit_lo=lo, ece_cleanfit_hi=hi,
                         ece_mixedfit=ece(pm, y), ece_oracle=ece(f_or(raw), y),
                         auroc=auroc(raw, y),
                         cov95_cleanfit=cov_c, prec_cleanfit=prec_c, cov95_mixedfit=cov_m, prec_mixedfit=prec_m))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/summary_v2.csv", index=False)

# ---------- by answer type (H3), token signal, clean-fit ----------
tok = test.dropna(subset=["conf_token"])
f_c = fit_map(dev[dev.condition == "clean"].conf_token.dropna().values,
              dev[dev.condition == "clean"].dropna(subset=["conf_token"])[CORRECT].values)
h3 = []
for (at, cond), g in tok.groupby(["answer_type", "condition"], observed=True):
    if len(g) >= 5:
        h3.append(dict(answer_type=at, condition=cond, n=len(g), accuracy=g[CORRECT].mean(),
                       mean_raw_conf=g.conf_token.mean(), ece_cleanfit=ece(f_c(g.conf_token.values), g[CORRECT].values)))
h3 = pd.DataFrame(h3); h3.to_csv(f"{OUT}/by_answer_type_v2.csv", index=False)

# ---------- mitigation 3: scan-quality gate (+ confidence threshold) ----------
# Gate threshold chosen on DEV: route pages blurrier than 90% of clean dev pages to a human.
gate = None
if "sharpness" in d.columns:
    gate = np.percentile(dev[dev.condition == "clean"].sharpness, 10)
    tv = test.dropna(subset=["conf_token"])
    dv = dev.dropna(subset=["conf_token"])
    fm = fit_map(dv.conf_token.values, dv[CORRECT].values)
    passed_dev = dv[dv.sharpness >= gate]
    t_gate = threshold_for_precision(fm(passed_dev.conf_token.values), passed_dev[CORRECT].values)
    g_rows = []
    for cond, g in tv.groupby("condition", observed=True):
        y = g[CORRECT].values; ok = g.sharpness.values >= gate
        p = fm(g.conf_token.values); acc_mask = ok & (p >= t_gate)
        g_rows.append(dict(condition=cond, n=len(g), accuracy=y.mean(),
                           routed_by_gate=1 - ok.mean(),
                           errors_caught_by_gate=((~ok) & (y == 0)).sum() / max(1, (y == 0).sum()),
                           auto_accepted=acc_mask.mean(),
                           precision_of_accepted=y[acc_mask].mean() if acc_mask.any() else np.nan))
    gate_df = pd.DataFrame(g_rows); gate_df.to_csv(f"{OUT}/gate_v2.csv", index=False)

# ---------- print key facts ----------
pd.set_option("display.width", 200)
print(f"Correctness = {CORRECT}. Rows kept: {len(d)}  | broken fp16 outputs dropped: {n_broken}")
print("Broken by condition:", broken_by.to_dict())
print(f"Documents: {d.doc_id.nunique()} ({len(dev_docs)} dev / {d.doc_id.nunique()-len(dev_docs)} test)")
print(f"Verbal confidence parse rate: {d.conf_verbal.notna().mean():.1%}")
print(res.round(3).to_string(index=False))
print(h3.round(3).to_string(index=False))
if gate is not None:
    print(f"Scan-quality gate threshold (from dev): sharpness < {gate:.1f} -> human review")
    print(gate_df.round(3).to_string(index=False))

# ---------- plots ----------
x = np.arange(len(ORDER)); labels = ["clean", "0.35x", "0.25x", "0.15x", "0.10x"]
tk = res[res.signal == "Token probability"].set_index("condition").reindex(ORDER)
vb = res[res.signal == "Verbalized"].set_index("condition").reindex(ORDER)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(x, tk.accuracy, "-o", color="#1F2A33", lw=2, label="Accuracy")
ax[0].plot(x, tk.mean_raw_conf, "--s", color="#E8A33D", lw=2, label="Mean confidence (token)")
if vb.accuracy.notna().any():
    ax[0].plot(x, vb.mean_raw_conf, ":^", color="#5B7083", lw=2, label="Mean confidence (verbalized)")
ax[0].set(xticks=x, xticklabels=labels, ylim=(0, 1.05), xlabel="Resolution (fraction of original)", ylabel="Rate",
          title="Accuracy falls; does confidence follow?")
ax[0].legend(fontsize=8, loc="lower left")
ax[1].errorbar(x, tk.ece_cleanfit, yerr=[tk.ece_cleanfit - tk.ece_cleanfit_lo, tk.ece_cleanfit_hi - tk.ece_cleanfit],
               fmt="-o", color="#E8A33D", capsize=3, lw=2, label="Calibrated on clean dev (deployable)")
ax[1].plot(x, tk.ece_mixedfit, "-s", color="#5B7083", lw=2, label="Calibrated on degraded dev (deployable)")
ax[1].plot(x, tk.ece_oracle, ":", color="#999999", lw=2, label="Oracle per condition (not deployable)")
ax[1].set(xticks=x, xticklabels=labels, xlabel="Resolution (fraction of original)", ylabel="ECE on held-out docs",
          title="Calibration error, token probability")
ax[1].legend(fontsize=8)
fig.suptitle(f"Qwen2.5-VL-3B, DocVQA val, held-out test documents (95% doc-level bootstrap CI)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_main.png", dpi=200)

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(x, tk.cov95_cleanfit, "-o", color="#E8A33D", lw=2, label="Token probability")
if vb.accuracy.notna().any():
    ax.plot(x, vb.cov95_cleanfit, "-s", color="#5B7083", lw=2, label="Verbalized")
ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.05), xlabel="Resolution (fraction of original)",
       ylabel="Share auto-accepted", title="Auto-accept rate at a 95%-precision threshold\n(threshold chosen on clean dev docs)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig_coverage.png", dpi=200)
if gate is not None:
    gd = gate_df.set_index("condition").reindex(ORDER)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(x, gd.routed_by_gate, "-o", color="#5B7083", lw=2, label="Pages sent to human by gate")
    ax.plot(x, gd.errors_caught_by_gate, "-s", color="#E8A33D", lw=2, label="Share of model errors caught")
    ax.plot(x, gd.precision_of_accepted, "--^", color="#1F2A33", lw=2, label="Precision of auto-accepted")
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.05), xlabel="Resolution (fraction of original)", ylabel="Rate",
           title="Scan-quality gate + confidence threshold")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig_gate.png", dpi=200)
print("Saved summary_v2.csv, by_answer_type_v2.csv, fig_main.png, fig_coverage.png in", OUT)
