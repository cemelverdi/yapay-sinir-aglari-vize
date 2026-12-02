"""
Rapor varlıklarını results/ ve configs/ dosyalarından KODLA üretir:
  report/tables/*.tex   - LaTeX tabloları (Tablo 1-7, Ek tablolar)
  report/numbers.tex    - metinde geçen sayılar için LaTeX makroları
  report/figs/*.pdf     - rapor şekilleri (Şekil 1-7, Ek şekil)
Rapordaki hiçbir sayı elle yazılmaz; metin bu makroları kullanır.

Kullanım (repo kökünden):  python report/make_report_assets.py
Not: test şekilleri/tabloları kilitli tahmin commit'inden sonra üretilebilir.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ysa  # noqa: E402

R = ROOT / "results"
OUT = ROOT / "report"
TAB = OUT / "tables"; TAB.mkdir(parents=True, exist_ok=True)
FIG = OUT / "figs"; FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True,
                     "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": .02})


# ----------------------------------------------------------------- biçimleme
def f(x, d=3):
    """Türkçe ondalık virgül."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def ms(s, d=3):
    s = pd.Series(s, dtype=float)
    return f"{f(s.mean(), d)} ± {f(s.std(ddof=1), d)}"


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


MACROS = {}


def mac(name, value):
    assert name.isalpha(), name
    MACROS[name] = value


def roman(i):
    return {1: "i", 2: "ii", 3: "iii", 4: "iv", 5: "v", 6: "vi"}[i]


def cid_macro(cid):  # "M3" -> "Miii"
    return cid[0] + roman(int(cid[1:]))


def write_table(name, body):
    (TAB / f"{name}.tex").write_text(body, encoding="utf-8")
    print("tablo:", name)


# ----------------------------------------------------------------- veri / sonuç okuma
settings = json.load(open(ROOT / "configs/training_settings.json", encoding="utf-8"))
manual = json.load(open(ROOT / "configs/manual_candidates.json", encoding="utf-8"))["candidates"]
auto = json.load(open(ROOT / "configs/random_candidates.json", encoding="utf-8"))["candidates"]
cands = manual + auto
final = json.load(open(R / "final_hyperparameters.json", encoding="utf-8"))
split_sum = pd.read_csv(R / "split_summary.csv")
feat_tbl = pd.read_csv(R / "eda_feature_table.csv")
num_stats = pd.read_csv(R / "eda_numeric_stats.csv", index_col=0)
dup = pd.read_csv(R / "duplicate_check.csv")
corr = pd.read_csv(R / "eda_correlation_matrix.csv", index_col=0)
rates = pd.read_csv(R / "eda_category_positive_rates.csv")
by_y = pd.read_csv(R / "eda_numeric_by_target.csv", index_col=0)
inner = pd.read_csv(R / "inner_cv_fold_results.csv")
dev_inner = pd.read_csv(R / "dev_inner_cv_fold_results.csv")
outer = pd.read_csv(R / "outer_cv_results.csv")
hist_inner = pd.read_csv(R / "training_histories_inner_cv.csv")
hist_dev = pd.read_csv(R / "training_histories_dev_inner_cv.csv")
final_hist = pd.read_csv(R / "final_training_history.csv")
final_det = pd.read_csv(R / "final_model_training_details.csv")
test_m = pd.read_csv(R / "test_metrics.csv").set_index("Model")
ci = pd.read_csv(R / "test_bootstrap_ci.csv")
seed_tbl = pd.read_csv(R / "seed_stability_results.csv")
e1 = pd.read_csv(R / "extra_E1_unknown_policy.csv", index_col=0)
err_num = pd.read_csv(R / "test_error_analysis_numeric.csv", index_col=0)
err_cat = pd.read_csv(R / "test_error_analysis_categorical.csv", index_col=0)
pre_state = json.load(open(R / "final_preprocessing_state.json", encoding="utf-8"))
manifest = json.load(open(R / "locked_manifest.json", encoding="utf-8"))

# ----------------------------------------------------------------- genel sayılar
row = lambda g: split_sum[split_sum.grup.str.startswith(g)].iloc[0]
for key, g in [("All", "Tüm"), ("Dev", "Development"), ("Test", "Independent")]:
    r = row(g)
    mac(f"n{key}", f"{int(r['n']):,}".replace(",", "."))
    mac(f"pos{key}", str(int(r["pozitif (yes)"])))
    mac(f"prev{key}", f(r["pozitif oranı %"], 2))
mac("baseSeed", str(ysa.BASE_SEED))
mac("seedSplit", str(ysa.SEEDS["test_split"])); mac("seedES", str(ysa.SEEDS["early_stop_split"])); mac("seedRS", str(ysa.SEEDS["random_search"]))
mac("nInputs", str(pre_state["n_inputs_after_preprocessing"]))
mac("nOHE", str(sum(len(v) for v in pre_state["onehot_categories"].values())))
mac("dupFull", str(int(dup.adet[0]))); mac("dupFeatRows", str(int(dup.adet[1])))
mac("dupFeatGroups", str(int(dup.adet[2]))); mac("dupConflict", str(int(dup.adet[3])))
ft = feat_tbl.set_index("özellik")
mac("pdaysNinenine", f(ft.loc["pdays", "özel kodlu %"], 1))
mac("nContacted", str(int(num_stats.loc["pdays (yalnız temas edilmiş)", "n"])))
for c, m in [("default", "unkDefault"), ("education", "unkEducation"), ("housing", "unkHousing"), ("job", "unkJob"), ("marital", "unkMarital")]:
    mac(m, f(ft.loc[c, "özel kodlu %"], 1))
mac("skewCampaign", f(num_stats.loc["campaign", "çarpıklık"], 2)); mac("skewPrevious", f(num_stats.loc["previous", "çarpıklık"], 2))
mac("maxCampaign", str(int(num_stats.loc["campaign", "maks"])))
mac("corrEurEmp", f(corr.loc["emp.var.rate", "euribor3m"], 2)); mac("corrEurNr", f(corr.loc["euribor3m", "nr.employed"], 2))
mac("corrEmpNr", f(corr.loc["emp.var.rate", "nr.employed"], 2))
mac("eurMedNeg", f(by_y.loc["euribor3m", "medyan | y=0"], 2)); mac("eurMedPos", f(by_y.loc["euribor3m", "medyan | y=1"], 2))
rr = rates.set_index(["özellik", "kategori"])["pozitif_oranı"]
mac("rateSuccess", f(rr[("poutcome", "success")], 1)); mac("rateCell", f(rr[("contact", "cellular")], 1))
mac("rateTel", f(rr[("contact", "telephone")], 1)); mac("rateNonexist", f(rr[("poutcome", "nonexistent")], 1))
n_fit_inner = int(inner.n_fit.iloc[0]); n_es_inner = int(inner.n_es.iloc[0])
mac("nFitInner", f"{n_fit_inner:,}".replace(",", ".")); mac("nEsInner", str(n_es_inner))
mac("nFitFinal", f"{int(final_det.n_fit.iloc[0]):,}".replace(",", ".")); mac("nEsFinal", str(int(final_det.n_es.iloc[0])))
mac("nInnerTrain", str(len(inner))); mac("nDevInnerTrain", str(len(dev_inner)))

# ----------------------------------------------------------------- aday özetleri
def summ(df):
    g = df.groupby("candidate", sort=False)
    return pd.DataFrame({"mean": g.AP.mean(), "sd": g.AP.std(ddof=1), "be": g.best_epoch.mean(),
                         "se": g.stopped_epoch.mean(), "t": g.train_time_s.sum(), "np": g.n_params.first(),
                         "maxep": g.warnings.apply(lambda x: int(x.fillna("").str.contains("max_epochs").sum()))})


S_dev = summ(dev_inner)
S_all = summ(pd.concat([inner, dev_inner]))
S_outer_ctx = inner.groupby(["context", "candidate"]).AP.mean().unstack(0)
for c in cands:
    k = cid_macro(c["id"])
    mac(f"devAP{k}", f(S_dev.loc[c["id"], "mean"])); mac(f"devSD{k}", f(S_dev.loc[c["id"], "sd"]))
    mac(f"bestEp{k}", f(S_all.loc[c["id"], "be"], 1)); mac(f"stopEp{k}", f(S_all.loc[c["id"], "se"], 1))
    mac(f"maxEp{k}", str(S_all.loc[c["id"], "maxep"]))
    mac(f"timePer{k}", f(S_all.loc[c["id"], "t"] / 12, 2))
    for ctx in ["outer0", "outer1", "outer2"]:
        mac(f"o{['zero','one','two'][int(ctx[-1])]}AP{k}", f(S_outer_ctx.loc[c["id"], ctx]))
mac("devAPmin", f(S_dev["mean"].min())); mac("devAPmax", f(S_dev["mean"].max()))
mac("devSDmin", f(S_dev["sd"].min(), 2)); mac("devSDmax", f(S_dev["sd"].max(), 2))
# scheduler analizi
hh = pd.concat([hist_inner, hist_dev])
on = [c["id"] for c in cands if c["scheduler"]]
n_tot = n_after = 0
for (_, cid, _), g in hh[hh.candidate.isin(on)].groupby(["context", "candidate", "inner_fold"]):
    n_tot += 1
    drop = g[g.lr < g.lr.iloc[0]].epoch.min()
    be = g.loc[g.es_val_loss.idxmin(), "epoch"]
    n_after += int(pd.notna(drop) and be >= drop)
m1 = pd.concat([inner, dev_inner]); a = m1[m1.candidate == "M1"].AP.to_numpy(); b = m1[m1.candidate == "M6"].AP.to_numpy()
assert np.allclose(a, b), "M1 ve M6 beklenen şekilde aynı değil"
mac("nSchedRuns", str(n_tot)); mac("nSchedAfter", str(n_after))
sel_outer = outer[outer.method.str.startswith("MLP")].groupby("method").selected.apply(lambda x: ", ".join(x))
mac("selOuterManual", sel_outer["MLP – Manuel arama"]); mac("selOuterRandom", sel_outer["MLP – Otomatik (random) arama"])
mac("selDevManual", final["selected_manual"]["id"]); mac("selDevRandom", final["selected_random"]["id"])
mac("finalID", final["final_candidate"])
fc = final["final_config"]
mac("finalLR", f(fc["lr"], 5)); mac("finalBatch", str(fc["batch_size"])); mac("finalHidden", ",".join(map(str, fc["hidden"])))
mac("finalWD", f(fc["weight_decay"], 0) if fc["weight_decay"] == 0 else str(fc["weight_decay"]))
mac("finalOpt", fc["optimizer"]); mac("finalAct", "ReLU" if fc["activation"] == "relu" else "tanh")
mac("finalScaler", {"standard": "StandardScaler", "minmax": "MinMaxScaler", "robust": "RobustScaler"}[fc["scaler"]])
mac("finalNparams", str(int(final_det.n_params.iloc[0])))
mac("finalFormula", ysa.param_count_formula(pre_state["n_inputs_after_preprocessing"], fc["hidden"]).replace("×", r"$\times$"))
mac("devAPgap", f(final["selected_random"]["dev_inner_mean_AP"] - final["selected_manual"]["dev_inner_mean_AP"]))
e1v = e1["mean_AP"].to_numpy(); mac("eOneCat", f(e1v[0])); mac("eOneMode", f(e1v[1])); mac("eOneSD", f(e1["sd_AP"].mean(), 3))

# ----------------------------------------------------------------- outer
METH = {"MLP – Manuel arama": "Man", "MLP – Otomatik (random) arama": "Rnd", "LogisticRegression": "LR", "Dummy (most_frequent)": "Dum"}
for m, k in METH.items():
    g = outer[outer.method == m]
    for col, ck in [("AP", "AP"), ("ROC_AUC", "AUC"), ("F", "F"), ("Sensitivity", "Sens"), ("Specificity", "Spec"),
                    ("Balanced_Accuracy", "BA"), ("Accuracy", "Acc")]:
        col = "F1" if col == "F" else col
        mac(f"out{ck}{k}", ms(g[col]))
mac("seedPrimary", str(final["primary_seed"])); mac("seedsAll", ", ".join(map(str, final["final_init_seeds"])))

# ----------------------------------------------------------------- test
mlp_name = [i for i in test_m.index if i.startswith("MLP")][0]
for name, k in [(mlp_name, "MLP"), ("LogisticRegression", "LR"), ("Dummy (most_frequent)", "Dum")]:
    r = test_m.loc[name]
    for col, ck in [("AP", "AP"), ("ROC_AUC", "AUC"), ("F1", "F"), ("Sensitivity", "Sens"), ("Specificity", "Spec"),
                    ("Balanced_Accuracy", "BA"), ("Accuracy", "Acc"), ("Precision", "Prec"), ("PR_AUC_trapz", "PRtrapz"), ("Brier", "Brier")]:
        mac(f"t{ck}{k}", f(r[col]))
    for c in ["TP", "FP", "TN", "FN"]:
        mac(f"t{c}{k}", str(int(r[c])))
for _, r in ci.iterrows():
    k = "MLP" if r.Model.startswith("MLP") else "LR"
    mk = {"ROC_AUC": "AUC", "AP": "AP", "F1": "F"}[r.Metrik]
    mac(f"ciLo{mk}{k}", f(r["CI %2.5"])); mac(f"ciHi{mk}{k}", f(r["CI %97.5"])); mac(f"bsSD{mk}{k}", f(r["bootstrap SD"]))
for col, ck in [("AP", "AP"), ("ROC_AUC", "AUC"), ("F1", "F")]:
    mac(f"seed{ck}", ms(seed_tbl[col]))
    mac(f"seedMin{ck}", f(seed_tbl[col].min())); mac(f"seedMax{ck}", f(seed_tbl[col].max()))
mac("lockHash", "")  # metinde commit mesajı kullanılır

# eşleştirilmiş bootstrap farkı (notebook ile aynı seed ve prosedür)
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score  # noqa: E402
y_test = ysa.load_test_labels().to_numpy()
locked = pd.read_csv(ysa.LOCKED_PRED_PATH)
p_mlp = locked[f"mlp_proba_seed{final['primary_seed']}"].to_numpy(); p_lr = locked["lr_proba"].to_numpy()
thr = final["threshold"]


def boot(p, seed=ysa.SEEDS["bootstrap"], B=1000):
    rng = np.random.default_rng(seed); out = []
    while len(out) < B:
        idx = rng.integers(0, len(y_test), len(y_test)); yb = y_test[idx]
        if yb.min() == yb.max():
            continue
        pb = p[idx]
        out.append((roc_auc_score(yb, pb), average_precision_score(yb, pb), f1_score(yb, (pb >= thr).astype(int), zero_division=0)))
    return np.array(out)


d = boot(p_mlp) - boot(p_lr)
for j, k in enumerate(["AUC", "AP", "F"]):
    lo, hi = np.percentile(d[:, j], [2.5, 97.5]); mac(f"diffLo{k}", f(lo)); mac(f"diffHi{k}", f(hi))
pred = (p_mlp >= thr).astype(int)
mac("fnShare", f(100 * ((pred == 0) & (y_test == 1)).sum() / y_test.sum(), 1))
mac("fpShare", f(100 * ((pred == 1) & (y_test == 0)).sum() / max(pred.sum(), 1), 1))
mac("fnMedProba", f(err_num.loc["FN", "proba"], 2)); mac("tpMedEur", f(err_num.loc["TP", "euribor3m"], 2))
mac("fpMedAge", f(err_num.loc["FP", "age"], 1))
ec = err_cat.reset_index().rename(columns={"index": "kategori", "Unnamed: 0": "kategori"})
ec = ec.set_index(["özellik", ec.columns[0]])
mac("tpSuccess", f(ec.loc[("poutcome", "success"), "TP"], 1)); mac("fnNonexist", f(ec.loc[("poutcome", "nonexistent"), "FN"], 1))
mac("fnTel", f(ec.loc[("contact", "telephone"), "FN"], 1)); mac("fnMay", f(ec.loc[("month", "may"), "FN"], 1))
mac("fpPrevContact", f(ec.loc[("poutcome", "success"), "FP"] + ec.loc[("poutcome", "failure"), "FP"], 1))
mac("fpMar", f(ec.loc[("month", "mar"), "FP"], 1))
mac("testGapAP", f(test_m.loc[mlp_name, "AP"] - outer[outer.method == final["final_method"]].AP.mean(), 3))
mac("testGapLR", f(test_m.loc["LogisticRegression", "AP"] - outer[outer.method == "LogisticRegression"].AP.mean(), 3))
mac("finalBestEpochs", ", ".join(str(int(x)) for x in final_det.best_epoch))

# ================================================================= TABLOLAR
# Tablo 1 (a) bölünme  (b) sayısal istatistik  (c) özel kodlar
t1a = "\n".join(
    f"{tex_escape(r.grup)} & {int(r.n)} & {int(r['pozitif (yes)'])} & {int(r['negatif (no)'])} & {f(r['pozitif oranı %'], 2)} \\\\"
    for _, r in split_sum.iterrows())
ns = num_stats.copy()
t1b = "\n".join(
    f"\\texttt{{{tex_escape(i)}}} & {f(r['ortalama'], 2)} & {f(r['medyan'], 2)} & {f(r['SD'], 2)} & {f(r['IQR'], 2)} & "
    f"{f(r['min'], 2)} & {f(r['maks'], 2)} & {f(r['çarpıklık'], 2)} \\\\"
    for i, r in ns.iterrows())
sp = feat_tbl[feat_tbl["özel kodlu n"] > 0]
t1c = "; ".join(f"\\texttt{{{tex_escape(r['özellik'])}}} {int(r['özel kodlu n'])} (\\%{f(r['özel kodlu %'], 1)})" for _, r in sp.iterrows())
write_table("tab1", rf"""\begin{{table}}[t]
\centering\small
\caption{{Veri seti, sınıf dağılımı, özel kodlu değerler ve development verisinde tanımlayıcı istatistikler.}}
\label{{tab:data}}
\begin{{tabular}}{{lrrrr}}
\toprule
\multicolumn{{5}}{{l}}{{\textbf{{(a) Bölünme ve sınıf dağılımı}} (stratified, seed {ysa.SEEDS['test_split']})}}\\
Grup & $n$ & Pozitif & Negatif & Pozitif \% \\
\midrule
{t1a}
\bottomrule
\end{{tabular}}

\vspace{{4pt}}
\begin{{tabular}}{{lrrrrrrr}}
\toprule
\multicolumn{{8}}{{l}}{{\textbf{{(b) Sayısal özellikler}} (development, $n$ = {int(row('Dev')['n'])}; \texttt{{pdays}} ham değerlerle ve yalnız temas edilmişlerde)}}\\
Özellik & Ort. & Medyan & SD & IQR & Min & Maks & Çarpıklık \\
\midrule
{t1b}
\bottomrule
\end{{tabular}}

\vspace{{3pt}}
\parbox{{0.95\linewidth}}{{\footnotesize \textbf{{(c) Özel kodlu değerler (development):}} \texttt{{pdays = 999}} ve ``unknown'' sayıları: {t1c}. Veride gerçek \texttt{{NaN}} yoktur.}}
\end{{table}}
""")

# Tablo 2 manuel
CHANGE = {"M1": "temel", "M2": "optimizer = Adam", "M3": "optimizer = SGD+Mom.", "M4": "scaler = MinMax",
          "M5": "gizli = (64,32)", "M6": "scheduler kapalı"}
rows = []
for c in manual:
    i = c["id"]
    o = S_outer_ctx.loc[i]
    rows.append(f"{i} & {CHANGE[i]} & {int(S_dev.loc[i,'np'])} & {f(o['outer0'])} & {f(o['outer1'])} & {f(o['outer2'])} & "
                f"{f(S_dev.loc[i,'mean'])} ± {f(S_dev.loc[i,'sd'])} & {f(S_all.loc[i,'be'],1)} & {S_all.loc[i,'maxep']}/12 & {f(S_all.loc[i,'t'],1)} \\\\")
write_table("tab2", r"""\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption{Manuel arama (M1--M6): iç CV ortalama AP. Ortak ayarlar: AdamW, (32,), ReLU, LR = 0,001, WD = $10^{-4}$, batch = 64, dropout = 0, StandardScaler, kırpma yok, scheduler açık; her aday M1'den yalnızca belirtilen değişkenle ayrılır. ``Outer $k$'' sütunları $k$. dış katın Outer Train'i içindeki 3 iç katın ortalamasıdır; ``Tam dev'' tüm development üzerindeki 3 katlı iç CV'dir (ort. ± örnek SD). En iyi epoch ve süre 12 iç eğitim üzerindendir.}
\label{tab:manual}
\begin{tabular}{llrrrrcrrr}
\toprule
Kod & Değişiklik & Param. & Outer 0 & Outer 1 & Outer 2 & Tam dev AP & En iyi ep. & 150 ep.\textsuperscript{a} & Süre (s) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\multicolumn{10}{l}{\footnotesize \textsuperscript{a} Early stopping tetiklenmeden 150 epoch üst sınırına ulaşan eğitim sayısı.}
\end{tabular}
\end{table}
""")

# Tablo 3 random
SC = {"standard": "Std", "minmax": "MinMax", "robust": "Robust"}
rows = []
for c in auto:
    i = c["id"]
    rows.append(f"{i} & {c['optimizer']} & ({','.join(map(str,c['hidden']))}) & {c['activation']} & {f(c['lr'],5) if c['lr']<1e-3 else f(c['lr'],4)} & "
                f"{c['weight_decay'] if c['weight_decay'] else 0} & {c['batch_size']} & {SC[c['scaler']]} & "
                f"{'P1--P99' if c['clipping']!='none' else 'yok'} & {f(S_dev.loc[i,'mean'])} ± {f(S_dev.loc[i,'sd'])} & "
                f"{f(S_outer_ctx.loc[i].mean())} & {f(S_all.loc[i,'be'],1)} & {f(S_all.loc[i,'t'],1)} \\\\")
write_table("tab3", r"""\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3.2pt}
\caption{Otomatik random arama (R1--R6). Adaylar nested CV'den önce \texttt{configs/search\_space.json} uzayından sabit seed ile örneklenmiş ve kaydedilmiştir (her optimizer için 2 aday, LR log-ölçekte; scheduler açık). Örneklenen 6 adayın hepsinde dropout = 0 çıkmıştır. ``Outer ort.'' üç dış kattaki iç CV ortalamalarının ortalamasıdır.}
\label{tab:random}
\begin{tabular}{llllrlrllcrrr}
\toprule
Kod & Opt. & Gizli & Akt. & LR & WD & Batch & Scaler & Kırpma & Tam dev AP & Outer ort. & En iyi ep. & Süre (s) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Tablo 4 outer kat bazlı
LBL = {"MLP – Manuel arama": "MLP--manuel", "MLP – Otomatik (random) arama": "MLP--random", "LogisticRegression": "LogReg", "Dummy (most_frequent)": "Dummy"}
rows = []
for k in range(3):
    g = outer[outer.outer_fold == k]
    for j, (_, r) in enumerate(g.iterrows()):
        first = f"\\multirow{{4}}{{*}}{{{k}}}" if j == 0 else ""
        rows.append(f"{first} & {LBL[r.method]} & {r.selected if r.selected != '-' else '--'} & {f(r.AP)} & {f(r.ROC_AUC)} & {f(r.F1)} & "
                    f"{f(r.Sensitivity)} & {f(r.Specificity)} & {f(r.Balanced_Accuracy)} & {int(r.TP)}/{int(r.FP)}/{int(r.TN)}/{int(r.FN)} \\\\")
    if k < 2:
        rows.append(r"\midrule")
write_table("tab4", r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{4pt}
\caption{Outer CV kat bazlı sonuçlar (eşik 0,50). MLP satırlarında ``Seçilen'', o katın Outer Train'i içindeki iç CV ile seçilip Outer Train'de yeniden eğitilen adaydır; değerlendirme Outer Evaluation'da bir kez yapılmıştır.}
\label{tab:outerfold}
\begin{tabular}{cllrrrrrrc}
\toprule
Kat & Yöntem & Seçilen & AP & ROC-AUC & F1 & Sens. & Spec. & Bal. Acc. & TP/FP/TN/FN \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Tablo 5 outer mean ± SD
rows = []
for m in METH:
    g = outer[outer.method == m]
    rows.append(f"{LBL[m]} & {ms(g.AP)} & {ms(g.ROC_AUC)} & {ms(g.F1)} & {ms(g.Sensitivity)} & {ms(g.Specificity)} & {ms(g.Balanced_Accuracy)} \\\\")
write_table("tab5", r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{4pt}
\caption{Outer CV özet: ortalama ± örnek standart sapma ($n$ = 3 dış kat, ddof = 1). Katlar bağımsız tekrarlar değildir; SD bir güven aralığı olarak yorumlanmamalıdır.}
\label{tab:outersum}
\begin{tabular}{lcccccc}
\toprule
Yöntem & AP & ROC-AUC & F1 & Sensitivity & Specificity & Bal. Accuracy \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Tablo 6 test + CI
rows = []
for name, lab in [(mlp_name, f"MLP ({final['final_candidate']}, seed {final['primary_seed']})"), ("LogisticRegression", "LogisticRegression"), ("Dummy (most_frequent)", "Dummy")]:
    r = test_m.loc[name]
    rows.append(f"{lab} & {f(r.AP)} & {f(r.ROC_AUC)} & {f(r.Accuracy)} & {f(r.Precision)} & {f(r.Sensitivity)} & {f(r.Specificity)} & "
                f"{f(r.F1)} & {f(r.Balanced_Accuracy)} & {f(r.PR_AUC_trapz)} \\\\")
cirows = []
for k, lab in [("MLP", f"MLP ({final['final_candidate']})"), ("LR", "LogisticRegression")]:
    cirows.append(f"{lab} & {MACROS['t' + 'AUC' + k]} [{MACROS['ciLoAUC' + k]}; {MACROS['ciHiAUC' + k]}] & "
                  f"{MACROS['tAP' + k]} [{MACROS['ciLoAP' + k]}; {MACROS['ciHiAP' + k]}] & {MACROS['tF' + k]} [{MACROS['ciLoF' + k]}; {MACROS['ciHiF' + k]}] \\\\")
cirows.append(f"Fark (MLP $-$ LR), eşleştirilmiş & [{MACROS['diffLoAUC']}; {MACROS['diffHiAUC']}] & [{MACROS['diffLoAP']}; {MACROS['diffHiAP']}] & [{MACROS['diffLoF']}; {MACROS['diffHiF']}] \\\\")
write_table("tab6", r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{3.5pt}
\caption{Bağımsız test sonuçları ($n$ = """ + str(len(y_test)) + r""", """ + str(int(y_test.sum())) + r""" pozitif; eşik 0,50). (a) Nokta tahminleri. AP (\texttt{average\_precision\_score}) ile trapez yöntemli PR-AUC ayrı sütunlardadır. (b) 1.000 tekrarlı bootstrap ile \%95 yüzdelik güven aralıkları (her yeniden örneklemede iki sınıfın varlığı kontrol edilmiştir; reddedilen örneklem: 0).}
\label{tab:test}
\begin{tabular}{lrrrrrrrrr}
\toprule
\multicolumn{10}{l}{\textbf{(a) Test metrikleri}}\\
Model & AP & ROC-AUC & Acc. & Prec. & Sens. & Spec. & F1 & Bal. Acc. & PR-AUC\textsubscript{trapez} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{lccc}
\toprule
\multicolumn{4}{l}{\textbf{(b) Bootstrap \%95 güven aralıkları}}\\
Model & ROC-AUC [CI] & AP [CI] & F1 [CI] \\
\midrule
""" + "\n".join(cirows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Tablo 7 seed
rows = []
for _, r in seed_tbl.iterrows():
    rows.append(f"{int(r.seed)}{' (birincil)' if r.birincil else ''} & {int(r.best_epoch)} & {f(r.AP)} & {f(r.ROC_AUC)} & {f(r.F1)} & "
                f"{f(r.Sensitivity)} & {f(r.Specificity)} \\\\")
rows.append(r"\midrule")
rows.append("Ortalama ± SD ($n$ = 3) & -- & " + " & ".join(ms(seed_tbl[c]) for c in ["AP", "ROC_AUC", "F1", "Sensitivity", "Specificity"]) + r" \\")
write_table("tab7", r"""\begin{table}[t]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption{Önceden belirlenmiş üç ağırlık-başlangıç seed'inin bağımsız test performansı (nihai konfigürasyon """ + final["final_candidate"] + r"""). Ana sonuç birincil seed'dir; en yüksek skor seçilmemiştir.}
\label{tab:seed}
\begin{tabular}{lrccccc}
\toprule
Seed & En iyi ep. & AP & ROC-AUC & F1 & Sensitivity & Specificity \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Ek A: tüm adayların optimizer bazlı süre özeti
opt = pd.read_csv(R / "optimizer_time_summary.csv")
rows = [f"{'manuel' if r.search=='manual' else 'random'} & {r.optimizer} & {int(r['eğitim_sayısı'])} & {f(r.ort_AP)} & {f(r['ort_süre_s'],2)} & "
        f"{f(r['toplam_süre_s'],1)} & {f(r.ort_en_iyi_epoch,1)} & {f(r.ort_durma_epoch,1)} \\\\" for _, r in opt.iterrows()]
write_table("tabA_opt", r"""\begin{table}[h]
\centering\small
\caption{Optimizer bazında iç eğitim süresi ve epoch özeti (3 dış kat + tam development iç CV; CPU, tek iş parçacığı).}
\label{tab:opt}
\begin{tabular}{llrrrrrr}
\toprule
Arama & Optimizer & Eğitim & Ort. AP & Ort. süre (s) & Toplam (s) & Ort. en iyi ep. & Ort. durma ep. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# Ek: hata analizi
rows = []
for c in ["TP", "FN", "FP", "TN"]:
    r = err_num.loc[c]
    rows.append(f"{c} & {MACROS['t'+c+'MLP']} & {f(r.proba,3)} & {f(r.euribor3m,2)} & {f(r['nr.employed'],1)} & {f(r.campaign,1)} & {f(r.age,1)} & "
                f"{f(ec.loc[('poutcome','success'),c],1)} & {f(ec.loc[('poutcome','nonexistent'),c],1)} & {f(ec.loc[('contact','telephone'),c],1)} & {f(ec.loc[('month','may'),c],1)} \\\\")
write_table("tabB_err", r"""\begin{table}[h]
\centering\small\setlength{\tabcolsep}{3.5pt}
\caption{Hata analizi (birincil MLP, test, eşik 0,50): sayısal sütunlarda medyan, kategorik sütunlarda grup içindeki yüzde.}
\label{tab:err}
\begin{tabular}{lrrrrrrrrrr}
\toprule
Grup & $n$ & $P(y{=}1)$ & euribor3m & nr.employed & campaign & yaş & \%success & \%nonexist. & \%telefon & \%mayıs \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ================================================================= ŞEKİLLER
BLUE, ORANGE, GREEN, GRAY, RED, PURPLE = "#4c78a8", "#f58518", "#54a24b", "#9aa5b1", "#d1495b", "#b279a2"

# Şekil 1 akış şeması
fig, ax = plt.subplots(figsize=(7.2, 3.9)); ax.set_xlim(0, 12); ax.set_ylim(0, 7.2); ax.axis("off")


def box(x, y, w, h, txt, fc="#e8eef6", ec=BLUE, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=.9))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=.8, color="#333"))


box(0.1, 6.2, 3.4, 0.85, "bank-additional.csv (n = 4.119)\nduration çıkarıldı · birebir kopya: 0")
box(4.3, 6.2, 3.3, 0.85, f"Development %80 (n = {MACROS['nDev']})\nEDA · nested CV · nihai eğitim", fc="#e6f2e6", ec=GREEN)
box(8.5, 6.2, 3.4, 0.85, f"Independent Test %20 (n = {MACROS['nTest']})\nKİLİTLİ · yalnız son değerlendirme", fc="#fbe7e7", ec=RED)
arrow(3.5, 6.62, 4.3, 6.62); arrow(7.6, 6.62, 8.5, 6.62)
ax.text(8.05, 6.75, "stratified", ha="center", va="bottom", fontsize=5.5, color="#555")
box(0.1, 4.55, 5.5, 1.2, "OUTER StratifiedKFold(3)\nOuter Train (2/3) | Outer Evaluation (1/3): yalnızca ölçüm\nReferanslar: Dummy, LogisticRegression", fc="#eef3fb")
arrow(5.0, 6.2, 2.85, 5.75)
box(0.1, 2.75, 5.5, 1.4, "INNER StratifiedKFold(3) her Outer Train içinde\n6 MANUEL (M1–M6) + 6 OTOMATİK (R1–R6), aynı iç bölünmeler\n"
    "seçim: iç CV ortalama AP → her arama kendi adayını seçer\n→ Outer Train'de yeniden eğitim", fc="#fff4e0", ec=ORANGE)
arrow(2.85, 4.55, 2.85, 4.15)
box(0.1, 0.3, 5.5, 2.05, "Her eğitim birimi (iç / dış / tam dev eğitim havuzu):\n"
    "├ %85 FIT: imputer · kırpma · scaler · one-hot fit + ağırlık güncelleme\n"
    "└ %15 EARLY-STOP: BCE doğrulama kaybı\n     → EarlyStopping(15, en iyi ağırlıklar)\n     → ReduceLROnPlateau(0,5; 5; min 1e-5)\n"
    "Değerlendirme katında hiçbir şey fit edilmez", fc="#f4f4f4", ec="#777", fs=6.1)
arrow(2.85, 2.75, 2.85, 2.35)
box(6.3, 3.6, 4.4, 1.55, "TAM DEVELOPMENT iç CV(3) × 12 aday\nmanuel kazanan vs otomatik kazanan\n→ daha yüksek iç ortalama AP = nihai\n(önceden tanımlı kural)", fc="#e6f2e6", ec=GREEN)
arrow(6.4, 6.2, 8.0, 5.15)
box(6.3, 1.1, 5.6, 1.85, "Nihai MLP: tam dev (%85 fit / %15 early-stop)\n3 ağırlık-başlangıç seed'i (birincil önceden ilan)\n"
    "→ etiketsiz test_predictions_locked.csv\n→ AYRI GIT COMMIT → sonra metrikler + bootstrap CI", fc="#fbe7e7", ec=RED)
arrow(8.5, 3.6, 8.5, 2.95); arrow(11.3, 6.2, 11.3, 2.95)
ax.text(11.4, 4.4, "yalnız\nözellikler", fontsize=5.5, color="#555", va="center")
fig.savefig(FIG / "fig1_flow.pdf"); plt.close(fig)

# Şekil 2 EDA (yalnızca development)
X_dev, y_dev = ysa.load_development()
D = X_dev.copy(); D["y"] = y_dev
fig = plt.figure(figsize=(7.2, 2.55))
gs = fig.add_gridspec(1, 3, width_ratios=[0.7, 1.6, 1.35], wspace=.45)
ax = fig.add_subplot(gs[0]); cc = y_dev.value_counts().sort_index()
ax.bar(["no", "yes"], cc.values, color=[GRAY, RED])
for i, v in enumerate(cc.values):
    ax.text(i, v, f"{v}\n(%{f(100*v/cc.sum(),1)})", ha="center", va="bottom", fontsize=6.5)
ax.set_ylim(0, cc.max() * 1.25); ax.set_title("(a) Sınıf dağılımı"); ax.set_ylabel("n")
sub = gs[1].subgridspec(1, 4, wspace=.6)
for j, c in enumerate(["campaign", "previous", "age", "euribor3m"]):
    a = fig.add_subplot(sub[j])
    a.boxplot([D.loc[D.y == 0, c], D.loc[D.y == 1, c]], tick_labels=["0", "1"], widths=.55, flierprops={"markersize": 1.5})
    a.set_title(c, fontsize=7); a.tick_params(labelsize=6)
    if j == 0:
        a.text(-0.9, 1.13, "(b) Seçili sayısal özellikler, y'ye göre (betimsel)", transform=a.transAxes, fontsize=8.5)
ax = fig.add_subplot(gs[2])
cols = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed", "prev_contacted"]
short = ["age", "camp", "pdays", "prev", "emp", "cpi", "cci", "eur", "nr.emp", "contact"]
cm_ = corr.loc[cols, cols].to_numpy()
im = ax.imshow(cm_, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(short, rotation=70, fontsize=5.5)
ax.set_yticks(range(len(cols))); ax.set_yticklabels(short, fontsize=5.5)
for i in range(len(cols)):
    for j in range(len(cols)):
        if abs(cm_[i, j]) >= .5 and i != j:
            ax.text(j, i, f(cm_[i, j], 2).replace("0,", ","), ha="center", va="center", fontsize=4.3, color="white" if abs(cm_[i, j]) > .75 else "black")
plt.colorbar(im, ax=ax, fraction=.046, pad=.03).ax.tick_params(labelsize=5.5)
ax.set_title("(c) Pearson korelasyonu (|r| ≥ 0,5 yazılı)")
fig.savefig(FIG / "fig2_eda.pdf"); plt.close(fig)

# Şekil 3 mimari
in_dim = pre_state["n_inputs_after_preprocessing"]; hidden = tuple(fc["hidden"])
layers = [("Girdi", in_dim, f"9 sayısal + 1 bayrak\n+ {MACROS['nOHE']} one-hot")] + \
         [(f"Gizli {i}", h, f"Linear → {MACROS['finalAct']}") for i, h in enumerate(hidden, 1)] + [("Çıkış", 1, "tek logit\nσ(·) → P(y=1)")]
fig, ax = plt.subplots(figsize=(6.2, 1.75)); ax.axis("off")
xs = np.linspace(.1, .9, len(layers))
for i, ((nm, n, desc), x) in enumerate(zip(layers, xs)):
    hgt = .3 + .45 * min(n, 64) / 64
    ax.add_patch(plt.Rectangle((x - .06, .55 - hgt / 2), .12, hgt, fc=["#e8eef6", "#fff4e0", "#fbe7e7"][0 if i == 0 else (2 if i == len(layers) - 1 else 1)], ec="#333", lw=.8))
    ax.text(x, .55, f"{nm}\n{n}", ha="center", va="center", fontsize=8, weight="bold")
    ax.text(x, .02, desc, ha="center", va="center", fontsize=6.5)
    if i < len(layers) - 1:
        ax.annotate("", xy=(xs[i + 1] - .065, .55), xytext=(x + .065, .55), arrowprops=dict(arrowstyle="->", lw=1))
        a_, b_ = n, layers[i + 1][1]
        ax.text((x + xs[i + 1]) / 2, .64, f"{a_}×{b_} + {b_}\n= {a_*b_+b_}", ha="center", fontsize=6.5, color="#333")
ax.set_xlim(0, 1); ax.set_ylim(-.12, 1.0)
fig.savefig(FIG / "fig3_mlp.pdf"); plt.close(fig)

# Şekil 4 eğitim dinamikleri
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
hh0 = hist_inner[(hist_inner.context == "outer0") & (hist_inner.inner_fold == 0)]
for cid, c, ls, lw in [("M1", BLUE, "-", 2.2), ("M2", GREEN, "-", 1), ("M3", RED, "-", 1), ("M6", PURPLE, "--", 1)]:
    h = hh0[hh0.candidate == cid]
    axes[0].plot(h.epoch, h.es_val_loss, color=c, ls=ls, lw=lw, label=cid)
    be = h.loc[h.es_val_loss.idxmin()]; axes[0].scatter(be.epoch, be.es_val_loss, color=c, s=10, zorder=3)
    axes[1].plot(h.epoch, h.lr, color=c, ls=ls, lw=lw, label=cid)
axes[0].set_title("(a) İç early-stop BCE kaybı\n(outer0/inner0; ● en iyi epoch)"); axes[0].set_xlabel("epoch"); axes[0].legend(ncol=2)
axes[0].set_ylim(0.28, 0.45)
axes[1].set_title("(b) Epoch bazlı öğrenme oranı\n(M1 ile M6 en iyi epoch'a dek aynı)"); axes[1].set_yscale("log"); axes[1].set_xlabel("epoch")
prim = final["primary_seed"]; h = final_hist[final_hist.seed == prim]
axes[2].plot(h.epoch, h.train_loss, color=BLUE, ls="--", label="eğitim (fit)")
axes[2].plot(h.epoch, h.es_val_loss, color=BLUE, label="early-stop doğr.")
ax2 = axes[2].twinx(); ax2.step(h.epoch, h.lr, color=ORANGE, where="post", lw=1, label="LR"); ax2.set_yscale("log")
ax2.tick_params(labelsize=6, colors=ORANGE); ax2.grid(False); ax2.spines["right"].set_visible(True)
bep = int(final_det.loc[final_det.seed == prim, "best_epoch"].iloc[0]); axes[2].axvline(bep, color="gray", ls=":", lw=1)
axes[2].set_title(f"(c) Nihai {final['final_candidate']} (seed {prim}); en iyi ep. = {bep}"); axes[2].set_xlabel("epoch")
l1, n1 = axes[2].get_legend_handles_labels(); l2, n2 = ax2.get_legend_handles_labels(); axes[2].legend(l1 + l2, n1 + n2, fontsize=6, loc="lower left")
plt.tight_layout(w_pad=1.2); fig.savefig(FIG / "fig4_training.pdf"); plt.close(fig)

# Şekil 5 manuel vs random
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [2.3, 1]})
ax = axes[0]; order = [c["id"] for c in cands]
ax.bar(order, S_dev.loc[order, "mean"], yerr=S_dev.loc[order, "sd"], color=[BLUE if c[0] == "M" else ORANGE for c in order], alpha=.85,
       capsize=2, error_kw={"lw": .8}, label="tam dev iç CV (ort. ± SD)")
for i, c in enumerate(order):
    v = S_outer_ctx.loc[c].to_numpy(); ax.scatter([i] * 3, v, color="black", s=6, zorder=3, label="dış katların iç CV ort." if i == 0 else None)
ax.set_ylim(.28, .53); ax.set_ylabel("İç CV AP"); ax.legend(loc="upper center", ncol=2, fontsize=6.5)
ax.set_title("(a) 12 adayın iç CV AP değerleri (mavi: manuel, turuncu: random)")
ax = axes[1]
for i, (m, c) in enumerate(zip(METH, [BLUE, ORANGE, GREEN, GRAY])):
    v = outer[outer.method == m].AP.to_numpy()
    ax.scatter([i] * 3, v, color=c, s=14, zorder=3); ax.errorbar(i + .22, v.mean(), yerr=v.std(ddof=1), fmt="D", color="black", ms=3, capsize=2, lw=.8)
ax.set_xticks(range(4)); ax.set_xticklabels(["MLP\nman.", "MLP\nrand.", "Log\nReg", "Dummy"], fontsize=6.5)
ax.set_ylabel("Outer evaluation AP"); ax.set_title("(b) Outer CV AP (● kat, ◆ ort. ± SD)")
plt.tight_layout(w_pad=1.5); fig.savefig(FIG / "fig5_search.pdf"); plt.close(fig)

# Şekil 6 confusion matrix
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve  # noqa: E402
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.2))
for ax, (lab, p) in zip(axes, [(f"MLP ({final['final_candidate']}, seed {prim})", p_mlp), ("LogisticRegression", p_lr)]):
    cmx = confusion_matrix(y_test, (p >= thr).astype(int), labels=[0, 1])
    ax.imshow(cmx, cmap="Blues"); ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cmx[i,j]}\n(%{f(100*cmx[i,j]/cmx[i].sum(),1)})", ha="center", va="center", fontsize=7.5,
                    color="white" if cmx[i, j] > cmx.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["tahmin: no", "tahmin: yes"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["gerçek: no", "gerçek: yes"])
    ax.set_title(lab)
plt.tight_layout(); fig.savefig(FIG / "fig6_cm.pdf"); plt.close(fig)

# Şekil 7 ROC / PR
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
for lab, p, c, k in [(f"MLP ({final['final_candidate']})", p_mlp, RED, "MLP"), ("LogisticRegression", p_lr, BLUE, "LR")]:
    fpr, tpr, _ = roc_curve(y_test, p); pr, rc, _ = precision_recall_curve(y_test, p)
    axes[0].plot(fpr, tpr, color=c, lw=1.1, label=f"{lab}  AUC = {MACROS['tAUC'+k]}")
    axes[1].step(rc, pr, where="post", color=c, lw=1.1, label=f"{lab}  AP = {MACROS['tAP'+k]}")
    kk = p >= thr; tp = (kk & (y_test == 1)).sum()
    axes[0].scatter((kk & (y_test == 0)).sum() / (y_test == 0).sum(), tp / y_test.sum(), color=c, s=14, zorder=3)
    axes[1].scatter(tp / y_test.sum(), tp / kk.sum(), color=c, s=14, zorder=3)
axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=.8, label="rastgele")
axes[1].axhline(y_test.mean(), ls="--", color="gray", lw=.8, label=f"rastgele (pozitif oran {f(y_test.mean(),3)})")
axes[0].set_xlabel("FPR (1 − Specificity)"); axes[0].set_ylabel("TPR (Sensitivity)"); axes[0].set_title("(a) ROC (● eşik 0,50)")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("(b) Precision–Recall (● eşik 0,50)")
axes[0].legend(loc="lower right"); axes[1].legend(loc="upper right")
plt.tight_layout(w_pad=2); fig.savefig(FIG / "fig7_roc_pr.pdf"); plt.close(fig)

# Ek şekil: olasılık dağılımı
fig, ax = plt.subplots(figsize=(4.6, 2.0)); bins = np.linspace(0, 1, 41)
ax.hist(p_mlp[y_test == 0], bins=bins, color=GRAY, alpha=.8, label="gerçek no"); ax.hist(p_mlp[y_test == 1], bins=bins, color=RED, alpha=.75, label="gerçek yes")
ax.axvline(thr, color="black", ls="--", lw=.8, label="eşik 0,50"); ax.set_yscale("log"); ax.set_xlabel("MLP P(y=1)"); ax.set_ylabel("n (log)"); ax.legend()
fig.savefig(FIG / "figB_proba.pdf"); plt.close(fig)

# ================================================================= makrolar
lines = ["% Otomatik üretildi: report/make_report_assets.py — elle düzenlemeyin"]
for k, v in MACROS.items():
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(len(MACROS), "makro yazıldı")
