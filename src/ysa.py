"""
Yapay Sinir Ağları - Yüksek Lisans Ara Sınav Projesi
Ortak yardımcı modül: seed politikası, veri okuma, kat-içi (fold-local) ön işleme,
PyTorch MLP, eğitim döngüsü (early stopping + ReduceLROnPlateau), nested CV ve metrikler.

Tüm notebook'lar bu modülü kullanır; böylece manuel ve otomatik arama, referans
modeller ve nihai model AYNI kod yolundan geçer.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                   OneHotEncoder, RobustScaler, StandardScaler)
from torch import nn

# ---------------------------------------------------------------------------
# 0) Yollar
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bank-additional.csv"
CONFIG_DIR = ROOT / "configs"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"
for _d in (RESULTS_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1) Seed politikası
# ---------------------------------------------------------------------------
STUDENT_NO = "244329066"
BASE_SEED = int(STUDENT_NO[-5:]) + 2026  # 29066 + 2026 = 31092

# Alt seed'ler temel seed'den sabit ofsetlerle (deterministik) türetilir.
SEEDS = {
    "base": BASE_SEED,
    "python": BASE_SEED + 0,
    "numpy": BASE_SEED + 1,
    "torch_init": BASE_SEED + 2,      # ağırlık başlangıcı + mini-batch karıştırma
    "test_split": BASE_SEED + 3,      # %80 development / %20 test
    "outer_cv": BASE_SEED + 4,        # outer StratifiedKFold
    "inner_cv": BASE_SEED + 5,        # inner StratifiedKFold (+ outer kat no)
    "early_stop_split": BASE_SEED + 6,  # inner-train içinden %15 erken durdurma alt kümesi
    "random_search": BASE_SEED + 7,   # otomatik aday örnekleme
    "bootstrap": BASE_SEED + 8,       # test bootstrap CI
}
# Nihai kararlılık kontrolü için önceden belirlenmiş 3 ağırlık-başlangıç seed'i
# (ilki birincil / ana seed).
FINAL_INIT_SEEDS = [SEEDS["torch_init"], SEEDS["torch_init"] + 1000, SEEDS["torch_init"] + 2000]
FULL_DEV_INNER_OFFSET = 100  # tam development iç CV'si için inner seed ofseti


def set_global_seed(seed: int = SEEDS["python"]) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # CPU'da bit-düzeyinde tekrarlanabilirlik için


# ---------------------------------------------------------------------------
# 2) Veri
# ---------------------------------------------------------------------------
TARGET = "y"
DROP_COLS = ["duration"]  # görüşmeden önce bilinmez -> tüm modellerden çıkarılır
NUM_COLS = ["age", "campaign", "pdays", "previous", "emp.var.rate",
            "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
CAT_COLS = ["job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "day_of_week", "poutcome"]
FLAG_COLS = ["prev_contacted"]  # pdays != 999 kuralından türetilir (hedeften bağımsız)
EXPECTED_COLS = NUM_COLS + CAT_COLS + ["duration", TARGET]


def load_raw(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Ham CSV'yi okur (UCI dosyası ';' ayraçlıdır) ve şemayı doğrular."""
    df = pd.read_csv(path, sep=";")
    missing = set(EXPECTED_COLS) - set(df.columns)
    extra = set(df.columns) - set(EXPECTED_COLS)
    assert not missing, f"Eksik sütunlar: {missing}"
    assert not extra, f"Beklenmeyen sütunlar: {extra}"
    assert set(df[TARGET].unique()) == {"yes", "no"}, "Hedef etiketleri yes/no olmalı"
    return df


def prepare_xy(df: pd.DataFrame):
    """duration çıkarılır, hedef 1/0 kodlanır. İndeksler orijinal satır numarasıdır."""
    X = df.drop(columns=DROP_COLS + [TARGET])
    y = (df[TARGET] == "yes").astype(int)
    return X, y


def load_split(path: Path = RESULTS_DIR / "dataset_split.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def load_development():
    """Development (%80) özellik ve etiketleri."""
    df = load_raw()
    split = load_split()
    dev_idx = split.loc[split["split"] == "development", "row_index"].to_numpy()
    X, y = prepare_xy(df)
    return X.loc[dev_idx], y.loc[dev_idx]


def load_test_features():
    """Bağımsız test kümesinin YALNIZCA özellikleri (etiket sütunu yok)."""
    df = load_raw()
    split = load_split()
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    X, _ = prepare_xy(df)
    return X.loc[test_idx]


def load_test_labels():
    """Test etiketleri - yalnızca kilitli tahmin commit'inden SONRA çağrılmalı."""
    assert_locked_predictions_committed()
    df = load_raw()
    split = load_split()
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    _, y = prepare_xy(df)
    return y.loc[test_idx]


# ---------------------------------------------------------------------------
# 3) Kat-içi ön işleme
# ---------------------------------------------------------------------------
def add_domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """Hedeften bağımsız, durumsuz (fit gerektirmeyen) kural:
    pdays = 999 'daha önce temas yok' demektir -> ikili bayrak + pdays'te NaN.
    NaN değeri daha sonra kat-içi median imputation ile doldurulur."""
    X = X.copy()
    X["prev_contacted"] = (X["pdays"] != 999).astype(float)
    X["pdays"] = X["pdays"].where(X["pdays"] != 999, np.nan).astype(float)
    return X


def _domain_feature_names(_, input_features):
    return np.asarray(list(input_features) + ["prev_contacted"], dtype=object)


def unknown_to_nan(X):
    X = pd.DataFrame(X).copy()
    return X.replace("unknown", np.nan)


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Alt/üst yüzdelik eşiklerini YALNIZCA fit verisinden öğrenip kırpar."""

    def __init__(self, lower: float = 1.0, upper: float = 99.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X, self.lower, axis=0)
        self.hi_ = np.nanpercentile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def build_preprocessor(cfg: dict) -> Pipeline:
    """Konfigürasyona göre sızıntısız ön işleme pipeline'ı.
    Bütün öğrenilen parametreler (median, kırpma eşikleri, scaler istatistikleri,
    kategori sözlüğü) pipeline.fit(...) çağrısına verilen alt kümeden öğrenilir."""
    scaler = SCALERS[cfg.get("scaler", "standard")]()
    clip = PercentileClipper(1, 99) if cfg.get("clipping", "none") == "percentile_1_99" else "passthrough"
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", clip),
        ("scale", scaler),
    ])
    cat_steps = []
    if cfg.get("unknown_policy", "category") == "mode":
        cat_steps.append(("unknown_to_nan", FunctionTransformer(unknown_to_nan, feature_names_out="one-to-one")))
    cat_steps += [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    ct = ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("flag", "passthrough", FLAG_COLS),
        ("cat", Pipeline(cat_steps), CAT_COLS),
    ], verbose_feature_names_out=True)
    return Pipeline([
        ("domain", FunctionTransformer(add_domain_features, feature_names_out=_domain_feature_names)),
        ("columns", ct),
    ])


# ---------------------------------------------------------------------------
# 4) PyTorch MLP
# ---------------------------------------------------------------------------
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh}


class MLP(nn.Module):
    """Gizli katmanlar (Linear -> aktivasyon -> Dropout) + tek logit çıkışı."""

    def __init__(self, in_dim: int, hidden=(32,), activation="relu", dropout=0.0):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), ACTIVATIONS[activation]()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))  # tek logit; sigmoid sadece tahminde
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def param_count_formula(in_dim: int, hidden) -> str:
    dims = [in_dim] + list(hidden) + [1]
    parts = [f"({a}×{b}+{b})" for a, b in zip(dims[:-1], dims[1:])]
    total = sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))
    return " + ".join(parts) + f" = {total}"


def make_optimizer(cfg: dict, params):
    name, lr, wd = cfg["optimizer"], cfg["lr"], cfg["weight_decay"]
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr, momentum=cfg.get("momentum", 0.9), weight_decay=wd)
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(name)


def load_training_settings() -> dict:
    with open(CONFIG_DIR / "training_settings.json", encoding="utf-8") as f:
        return json.load(f)


def train_mlp(cfg: dict, X_fit, y_fit, X_es, y_es, seed: int, settings: dict | None = None):
    """MLP'yi X_fit üzerinde eğitir; erken durdurma ve LR scheduler YALNIZCA X_es
    (inner-train içinden ayrılmış %15 alt doğrulama) BCE kaybını izler.
    Dönüş: (en iyi ağırlıklar yüklenmiş model, epoch geçmişi DataFrame, bilgi sözlüğü)."""
    s = settings or load_training_settings()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    Xf = torch.as_tensor(np.asarray(X_fit, dtype=np.float32))
    yf = torch.as_tensor(np.asarray(y_fit, dtype=np.float32))
    Xe = torch.as_tensor(np.asarray(X_es, dtype=np.float32))
    ye = torch.as_tensor(np.asarray(y_es, dtype=np.float32))

    model = MLP(Xf.shape[1], tuple(cfg["hidden"]), cfg["activation"], cfg["dropout"])
    opt = make_optimizer(cfg, model.parameters())
    sched = None
    if cfg.get("scheduler", True):
        sp = s["scheduler"]
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=sp["factor"], patience=sp["patience"], min_lr=sp["min_lr"])
    loss_fn = nn.BCEWithLogitsLoss()

    max_epochs, patience = s["max_epochs"], s["early_stopping_patience"]
    bs, n = int(cfg["batch_size"]), len(Xf)
    best_loss, best_state, best_epoch, wait = np.inf, None, 0, 0
    history, warnings_ = [], []
    stopped_early = False
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        lr_now = opt.param_groups[0]["lr"]
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xf[idx]), yf[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        train_loss = tot / n
        model.eval()
        with torch.no_grad():
            es_loss = loss_fn(model(Xe), ye).item()
        history.append({"epoch": epoch, "train_loss": train_loss, "es_val_loss": es_loss, "lr": lr_now})

        if not np.isfinite(train_loss) or not np.isfinite(es_loss):
            warnings_.append(f"nonfinite_loss@epoch{epoch}")
            break
        if sched is not None:
            sched.step(es_loss)
        if es_loss < best_loss:
            best_loss, best_epoch, wait = es_loss, epoch, 0
            best_state = deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                stopped_early = True
                break

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)  # best weights restore
    if not stopped_early and not warnings_:
        warnings_.append("max_epochs_reached_without_early_stop")
    if best_epoch <= 1:
        warnings_.append("best_epoch_is_1")
    if opt.param_groups[0]["lr"] <= s["scheduler"]["min_lr"] + 1e-12:
        warnings_.append("lr_reached_min_lr")

    info = {
        "best_epoch": best_epoch,
        "stopped_epoch": len(history),
        "best_es_val_loss": best_loss,
        "final_lr": opt.param_groups[0]["lr"],
        "train_time_s": train_time,
        "n_params": count_parameters(model),
        "n_inputs": Xf.shape[1],
        "warnings": ";".join(warnings_),
    }
    return model, pd.DataFrame(history), info


def predict_proba(model: nn.Module, X) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(np.asarray(X, dtype=np.float32)))
    return torch.sigmoid(logits).numpy()


def early_stop_split(y_pool: pd.Series, settings: dict):
    """Havuz içinden %15 stratified early-stop alt kümesi (pozisyonel indeksler)."""
    pos = np.arange(len(y_pool))
    fit_pos, es_pos = train_test_split(
        pos, test_size=settings["early_stop_fraction"], stratify=y_pool.to_numpy(),
        random_state=SEEDS["early_stop_split"])
    return np.sort(fit_pos), np.sort(es_pos)


def run_mlp_unit(cfg: dict, X_pool, y_pool, X_eval, seed: int, settings: dict | None = None):
    """Tek bir eğitim birimi:
      havuz -> (fit %85 | early-stop %15) -> preprocessor.fit(fit) -> MLP eğitimi
      -> X_eval için olasılık. X_eval'de hiçbir şey fit edilmez."""
    s = settings or load_training_settings()
    fit_pos, es_pos = early_stop_split(y_pool, s)
    X_fit, y_fit = X_pool.iloc[fit_pos], y_pool.iloc[fit_pos]
    X_es, y_es = X_pool.iloc[es_pos], y_pool.iloc[es_pos]
    pre = build_preprocessor(cfg).fit(X_fit)  # SADECE fit alt kümesi
    model, hist, info = train_mlp(cfg, pre.transform(X_fit), y_fit, pre.transform(X_es), y_es, seed, s)
    proba = predict_proba(model, pre.transform(X_eval))
    info.update({"n_fit": len(fit_pos), "n_es": len(es_pos), "n_eval": len(X_eval)})
    return proba, hist, info, pre, model


# ---------------------------------------------------------------------------
# 5) Metrikler
# ---------------------------------------------------------------------------
def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "AP": average_precision_score(y_true, proba),
        "ROC_AUC": roc_auc_score(y_true, proba),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Sensitivity": recall_score(y_true, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1": f1_score(y_true, pred, zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, pred),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def pr_auc_trapezoid(y_true, proba) -> float:
    """Trapez yöntemiyle PR eğrisi altındaki alan (AP'den FARKLI bir büyüklüktür)."""
    p, r, _ = precision_recall_curve(y_true, proba)
    return auc(r, p)


def mean_sd(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Örnek standart sapma (ddof=1)."""
    return pd.DataFrame({"mean": df[cols].mean(), "sd": df[cols].std(ddof=1)})


def fmt_mean_sd(series: pd.Series, digits: int = 3) -> str:
    return f"{series.mean():.{digits}f} ± {series.std(ddof=1):.{digits}f}"


# ---------------------------------------------------------------------------
# 6) Referans modeller
# ---------------------------------------------------------------------------
REFERENCE_PREPROCESSING = {"scaler": "standard", "clipping": "none", "unknown_policy": "category"}


def make_reference_models() -> dict:
    return {
        "Dummy (most_frequent)": Pipeline([
            ("pre", build_preprocessor(REFERENCE_PREPROCESSING)),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "LogisticRegression": Pipeline([
            ("pre", build_preprocessor(REFERENCE_PREPROCESSING)),
            ("clf", LogisticRegression(max_iter=5000, C=1.0, solver="lbfgs")),
        ]),
    }


# ---------------------------------------------------------------------------
# 7) Arama ve seçim
# ---------------------------------------------------------------------------
def load_candidates():
    with open(CONFIG_DIR / "manual_candidates.json", encoding="utf-8") as f:
        manual = json.load(f)["candidates"]
    with open(CONFIG_DIR / "random_candidates.json", encoding="utf-8") as f:
        auto = json.load(f)["candidates"]
    return manual, auto


def inner_cv_evaluate(candidates, X_pool, y_pool, inner_seed: int, context: str,
                      settings: dict | None = None, verbose: bool = True):
    """Verilen adayları AYNI inner StratifiedKFold(3) bölünmelerinde değerlendirir.
    Dönüş: kat-bazlı sonuçlar (DataFrame) ve epoch geçmişleri (DataFrame)."""
    s = settings or load_training_settings()
    skf = StratifiedKFold(n_splits=s["inner_folds"], shuffle=True, random_state=inner_seed)
    rows, hists = [], []
    folds = list(skf.split(X_pool, y_pool))
    for cfg in candidates:
        for f, (tr, va) in enumerate(folds):
            proba, hist, info, _, _ = run_mlp_unit(
                cfg, X_pool.iloc[tr], y_pool.iloc[tr], X_pool.iloc[va], SEEDS["torch_init"], s)
            ap = average_precision_score(y_pool.iloc[va], proba)
            rows.append({"context": context, "search": cfg["search"], "candidate": cfg["id"],
                         "inner_fold": f, "AP": ap, **info})
            h = hist.copy()
            h.insert(0, "inner_fold", f)
            h.insert(0, "candidate", cfg["id"])
            h.insert(0, "context", context)
            hists.append(h)
            if verbose:
                print(f"  [{context}] {cfg['id']} inner{f}: AP={ap:.4f} best_ep={info['best_epoch']} "
                      f"stop={info['stopped_epoch']} t={info['train_time_s']:.1f}s {info['warnings']}")
    return pd.DataFrame(rows), pd.concat(hists, ignore_index=True)


def summarize_inner(fold_df: pd.DataFrame) -> pd.DataFrame:
    g = fold_df.groupby(["context", "search", "candidate"], sort=False)
    out = g.agg(mean_AP=("AP", "mean"), sd_AP=("AP", lambda x: x.std(ddof=1)),
                mean_best_epoch=("best_epoch", "mean"), mean_stopped_epoch=("stopped_epoch", "mean"),
                total_time_s=("train_time_s", "sum"), n_params=("n_params", "first"),
                warnings=("warnings", lambda x: "|".join(sorted({w for w in x if w}))))
    return out.reset_index()


def select_best(summary: pd.DataFrame, search: str) -> str:
    """Önceden tanımlı kural: en yüksek iç CV mean AP; eşitlikte daha küçük SD;
    yine eşitlikte aday listesindeki ilk sıra."""
    sub = summary[summary["search"] == search].copy()
    sub["order"] = range(len(sub))
    sub = sub.sort_values(["mean_AP", "sd_AP", "order"], ascending=[False, True, True])
    return sub.iloc[0]["candidate"]


# ---------------------------------------------------------------------------
# 8) Kilitli test tahmini kontrolü (git)
# ---------------------------------------------------------------------------
LOCKED_PRED_PATH = RESULTS_DIR / "test_predictions_locked.csv"


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def locked_predictions_commit():
    """Kilitli tahmin dosyası git'e commit edildi ve değiştirilmediyse commit bilgisini döndürür."""
    rel = str(LOCKED_PRED_PATH.relative_to(ROOT))
    if not LOCKED_PRED_PATH.exists():
        return None
    log = _git("log", "-1", "--format=%H|%ci|%s", "--", rel)
    if log.returncode != 0 or not log.stdout.strip():
        return None
    dirty = _git("status", "--porcelain", "--", rel).stdout.strip()
    if dirty:
        return None
    h, date, msg = log.stdout.strip().split("|", 2)
    return {"commit": h, "date": date, "message": msg}


def assert_locked_predictions_committed():
    if os.environ.get("YSA_SKIP_LOCK_CHECK") == "1":
        print("UYARI: kilit kontrolü ortam değişkeniyle atlandı (yalnızca git'siz ortamlar için).")
        return
    info = locked_predictions_commit()
    if info is None:
        raise RuntimeError(
            "Test etiketleri okunamaz: results/test_predictions_locked.csv henüz ayrı bir git "
            "commit'i ile kaydedilmemiş (veya commit sonrası değiştirilmiş). Önce kilit commit'ini atın.")
    print(f"Kilitli tahmin commit'i doğrulandı: {info['commit'][:10]} ({info['date']}) - {info['message']}")
