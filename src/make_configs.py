"""
Arama uzayını, 6 manuel (M1-M6) ve 6 otomatik (R1-R6) adayı ve eğitim ayarlarını
configs/ klasörüne yazar. Bu betik nested CV başlamadan ÖNCE bir kez çalıştırılır ve
çıktıları ayrı bir commit ile repository'ye kaydedilir (ön-kayıt / pre-registration).

Kullanım:  python src/make_configs.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ysa import CONFIG_DIR, SEEDS, FINAL_INIT_SEEDS, BASE_SEED  # noqa: E402

CONFIG_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- eğitim ayarları
training_settings = {
    "max_epochs": 150,
    "early_stopping_patience": 15,
    "early_stopping_monitor": "BCE loss on 15% stratified early-stop subset of the training pool (mode=min)",
    "early_stop_fraction": 0.15,
    "restore_best_weights": True,
    "scheduler": {"name": "ReduceLROnPlateau", "mode": "min", "factor": 0.5, "patience": 5,
                  "min_lr": 1e-5, "threshold": 1e-4, "threshold_mode": "rel"},
    "loss": "BCEWithLogitsLoss (tek logit; olasılık = sigmoid(logit))",
    "outer_folds": 3,
    "inner_folds": 3,
    "hp_selection_metric": "inner CV mean average_precision_score (AP)",
    "selection_rule": "max mean AP; ties -> smaller SD; ties -> candidate order",
    "final_method_rule": "full-development inner CV: the procedure (manual vs random) whose selected "
                         "candidate has the higher mean AP becomes the primary final method",
    "classification_threshold": 0.5,
    "threshold_search": False,
    "seeds": SEEDS,
    "final_init_seeds": FINAL_INIT_SEEDS,
    "primary_final_seed": FINAL_INIT_SEEDS[0],
    "base_seed_rule": f"son 5 hane (29066) + 2026 = {BASE_SEED}",
}

# ---------------------------------------------------------------- manuel adaylar
M1 = {"optimizer": "AdamW", "hidden": [32], "activation": "relu", "lr": 1e-3, "weight_decay": 1e-4,
      "batch_size": 64, "dropout": 0.0, "scaler": "standard", "clipping": "none",
      "scheduler": True, "momentum": None, "unknown_policy": "category"}


def variant(code, purpose, **changes):
    c = dict(M1)
    c.update(changes)
    if c["optimizer"] == "SGD" and c["momentum"] is None:
        c["momentum"] = 0.9
    return {"id": code, "search": "manual", "purpose": purpose, **c}


manual = [
    variant("M1", "Temel manuel konfigürasyon"),
    variant("M2", "Optimizer etkisi (AdamW -> Adam)", optimizer="Adam"),
    variant("M3", "Optimizer etkisi (AdamW -> SGD+Momentum 0.9)", optimizer="SGD", momentum=0.9),
    variant("M4", "Ölçekleme etkisi (Standard -> MinMax)", scaler="minmax"),
    variant("M5", "Mimari etkisi ((32,) -> (64,32))", hidden=[64, 32]),
    variant("M6", "Learning-rate-drop etkisi (scheduler kapalı)", scheduler=False),
]

# ---------------------------------------------------------------- arama uzayı
search_space = {
    "optimizer": ["SGD", "Adam", "AdamW"],
    "candidates_per_optimizer": 2,
    "hidden": [[16], [32], [64], [64, 32], [128, 64]],
    "activation": ["relu", "tanh"],
    "lr_log_uniform": {"Adam": [1e-4, 1e-2], "AdamW": [1e-4, 1e-2], "SGD": [1e-3, 1e-1]},
    "weight_decay": [0.0, 1e-5, 1e-4, 1e-3],
    "batch_size": [32, 64, 128],
    "scaler": ["standard", "minmax", "robust"],
    "dropout": [0.0, 0.2],
    "clipping": ["none", "percentile_1_99"],
    "fixed": {"scheduler": True, "momentum_SGD": 0.9, "unknown_policy": "category",
              "max_epochs": 150, "early_stopping_patience": 15},
    "sampler": "numpy.random.default_rng(seed) ile açık örnekleme; LR log-ölçekte uniform",
    "seed": SEEDS["random_search"],
}

rng = np.random.default_rng(SEEDS["random_search"])
auto, k = [], 1
for opt in search_space["optimizer"]:
    for _ in range(search_space["candidates_per_optimizer"]):
        lo, hi = search_space["lr_log_uniform"][opt]
        lr = float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
        cfg = {
            "id": f"R{k}", "search": "random", "purpose": f"Random search ({opt})",
            "optimizer": opt,
            "hidden": search_space["hidden"][rng.integers(len(search_space["hidden"]))],
            "activation": search_space["activation"][rng.integers(2)],
            "lr": float(f"{lr:.3g}"),
            "weight_decay": search_space["weight_decay"][rng.integers(4)],
            "batch_size": int(search_space["batch_size"][rng.integers(3)]),
            "dropout": search_space["dropout"][rng.integers(2)],
            "scaler": search_space["scaler"][rng.integers(3)],
            "clipping": search_space["clipping"][rng.integers(2)],
            "scheduler": True,
            "momentum": 0.9 if opt == "SGD" else None,
            "unknown_policy": "category",
        }
        auto.append(cfg)
        k += 1


def dump(name, obj):
    with open(CONFIG_DIR / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print("yazıldı:", CONFIG_DIR / name)


dump("training_settings.json", training_settings)
dump("manual_candidates.json", {"common_defaults": "batch=64, dropout=0, ReLU, WD=1e-4, early stopping açık",
                                "candidates": manual})
dump("search_space.json", search_space)
dump("random_candidates.json", {"note": "nested CV başlamadan önce üretilmiş ve sabitlenmiştir",
                                "candidates": auto})
for c in manual + auto:
    print({k: c[k] for k in ("id", "optimizer", "hidden", "activation", "lr", "weight_decay",
                             "batch_size", "dropout", "scaler", "clipping", "scheduler")})
