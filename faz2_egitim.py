"""Faz 2: IMDb -> Metacritic çapraz alan duygu sınıflandırması.

Kullanım: python main.py  (Faz 1 çıktıları yoksa)
         python faz2_egitim.py
Model seçimi yalnız IMDb doğrulama macro-F1 ile yapılır. İki test kümesi
model seçildikten sonra değerlendirilir; hedef alan eğitimde kullanılmaz.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "faz1_ciktilar"
OUT = ROOT / "faz2_ciktilar"
SEED = 42
NAMES = ["Logistic Regression", "Linear SVM", "Random Forest"]
LABELS = [0, 1]  # negative, positive
FILES = {"train": "imdb_train.csv", "val": "imdb_val.csv",
         "IMDb test": "imdb_test.csv", "Metacritic test": "metacritic_hedef_test.csv"}


def oku(ad):
    df = pd.read_csv(DATA / FILES[ad], usecols=["text", "label"], keep_default_na=False)
    if not df.label.isin(["negative", "positive"]).all() or df.text.eq("").any():
        raise ValueError(f"Geçersiz etiket veya boş metin: {ad}")
    return df


def etiket(df):
    return df.label.map({"negative": 0, "positive": 1}).to_numpy(dtype=np.int8)


def metrik(y, pred):
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, labels=LABELS, average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(p.mean()), "recall_macro": float(r.mean()),
        "f1_macro": float(f.mean()),
        "precision_negative": float(p[0]), "recall_negative": float(r[0]),
        "f1_negative": float(f[0]), "precision_positive": float(p[1]),
        "recall_positive": float(r[1]), "f1_positive": float(f[1]),
        "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]), "TP": int(cm[1, 1]), "n": len(y),
    }


def adaylar(jobs):
    return {
        "Logistic Regression": [
            LogisticRegression(C=c, penalty="l2", solver="liblinear",
                               max_iter=1000, random_state=SEED) for c in [0.5, 1.0, 2.0]],
        "Linear SVM": [
            LinearSVC(C=c, loss="squared_hinge", penalty="l2", dual="auto",
                      max_iter=5000, random_state=SEED) for c in [0.1, 0.5, 1.0]],
        "Random Forest": [
            RandomForestClassifier(n_estimators=100, max_depth=depth,
                                   min_samples_leaf=2, max_features="sqrt",
                                   criterion="gini", n_jobs=jobs, random_state=SEED)
            for depth in [30, 60]],
    }


def sec_ve_egit(Xtr, ytr, Xval, yval, jobs):
    valid, best = [], {}
    for name, candidates in adaylar(jobs).items():
        best_score = -1.0
        for model in candidates:
            params = model.get_params()
            son = {k: params[k] for k in
                   ("C", "max_iter", "solver", "penalty", "loss", "dual",
                    "n_estimators", "max_depth", "min_samples_leaf", "criterion",
                    "max_features", "random_state", "n_jobs") if k in params}
            print(f"Eğitim: {name} {son}", flush=True)
            t = time.perf_counter()
            model.fit(Xtr, ytr)
            duration = time.perf_counter() - t
            m = metrik(yval, model.predict(Xval))
            row = {"model": name, "parameters": json.dumps(son, ensure_ascii=False),
                   "fit_seconds": duration, **m}
            valid.append(row)
            pd.DataFrame(valid).to_csv(OUT / "validation_results.csv", index=False)
            print(f"  Doğrulama macro-F1: {m['f1_macro']:.4f}, eğitim: {duration:.1f} sn", flush=True)
            if m["f1_macro"] > best_score:
                best_score = m["f1_macro"]
                best[name] = (model, row)
    return best


def ornekler(df, domain, name, y, pred):
    rng = np.random.default_rng(SEED)
    rows = []
    for real, guess in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        idx = np.flatnonzero((y == real) & (pred == guess))
        idx = rng.choice(idx, size=min(len(idx), 3), replace=False)
        for i in idx:
            rows.append({"domain": domain, "model": name,
                         "row_index": int(i), "true": ["negative", "positive"][real],
                         "predicted": ["negative", "positive"][guess],
                         "example": df.text.iloc[i][:450]})
    return rows


def ciz(results):
    models = NAMES
    domains = ["IMDb test", "Metacritic test"]
    colors = ["#245c9b", "#e38234"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, label in zip(axes, ["accuracy", "f1_macro"], ["Accuracy", "Macro F1"]):
        x = np.arange(len(models))
        for j, (domain, color) in enumerate(zip(domains, colors)):
            values = [float(results.loc[(results.model == name) & (results.domain == domain), metric].iloc[0])
                      for name in models]
            bars = ax.bar(x + (j - .5)*.35, values, width=.35, color=color, label=domain)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_xticks(x, ["Logistic\nRegression", "Linear\nSVM", "Random\nForest"])
        ax.set_ylim(0, 1.13)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Kaynak ve hedef alan test başarıları")
    fig.tight_layout(rect=(0, .07, 1, .96))
    fig.savefig(OUT / "01_accuracy_macro_f1.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    for j, domain in enumerate(domains):
        for i, name in enumerate(models):
            ax = axes[j, i]
            row = results[(results.model == name) & (results.domain == domain)].iloc[0]
            cm = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)
            norm = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{cm[a,b]:,}\n{norm[a,b]:.1%}",
                            ha="center", va="center", color="white" if norm[a,b] > .55 else "black",
                            fontsize=10)
            ax.set_xticks([0, 1], ["Negatif", "Pozitif"])
            ax.set_yticks([0, 1], ["Negatif", "Pozitif"])
            ax.set_xlabel("Tahmin")
            ax.set_ylabel("Gerçek")
            ax.set_title(f"{name}\n{domain}", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "02_confusion_matrices.png", dpi=220)
    plt.close(fig)

    piv = results.pivot(index="model", columns="domain", values="f1_macro").loc[models]
    drops = (piv["IMDb test"] - piv["Metacritic test"]) * 100
    pd.DataFrame({"model": drops.index, "imdb_f1_macro": piv["IMDb test"].values,
                  "metacritic_f1_macro": piv["Metacritic test"].values,
                  "drop_percentage_points": drops.values}).to_csv(OUT / "domain_gap.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.7))
    bars = ax.barh(models, drops, color="#a94f3d")
    ax.bar_label(bars, labels=[f"{x:+.2f}" for x in drops], padding=4)
    ax.set_xlim(min(0, float(drops.min())-3), max(5, float(drops.max())+5))
    ax.invert_yaxis()
    ax.set_xlabel("IMDb macro-F1 − Metacritic macro-F1 (yüzde puan)")
    ax.set_title("Alan değişimiyle macro-F1 farkı")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "03_domain_gap.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(models))
    target = results[results.domain == "Metacritic test"].set_index("model").loc[models]
    for j, (metric, label, color) in enumerate([
        ("recall_negative", "Negatif recall", "#a94f3d"),
        ("recall_positive", "Pozitif recall", "#287f72")]):
        bars = ax.bar(x+(j-.5)*.35, target[metric], width=.35, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x, models)
    ax.set_ylim(0, 1.15)
    ax.set_title("Metacritic: sınıf bazında duyarlılık")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "04_target_class_recall.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--save-models", action="store_true",
                        help="Eğitilmiş modeller ve TF-IDF nesnesini ayrıca kaydet.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    train, val = oku("train"), oku("val")
    assert not train.text.duplicated().any() and not val.text.duplicated().any()
    assert not set(train.text) & set(val.text), "IMDb eğitim/doğrulama çakışması"
    ytr, yval = etiket(train), etiket(val)
    print("TF-IDF yalnız IMDb eğitim kümesine uyduruluyor...", flush=True)
    tfidf = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2,
                            sublinear_tf=True, lowercase=True, dtype=np.float32,
                            norm="l2")
    Xtr = tfidf.fit_transform(train.text)
    Xval = tfidf.transform(val.text)
    print(f"Eğitim TF-IDF matrisi: {Xtr.shape}", flush=True)
    best = sec_ve_egit(Xtr, ytr, Xval, yval, args.jobs)
    if args.save_models:
        model_dir = OUT / "models"
        model_dir.mkdir(exist_ok=True)
        dump(tfidf, model_dir / "tfidf.joblib", compress=3)
        for name, (model, _) in best.items():
            dump(model, model_dir / (name.lower().replace(" ", "_") + ".joblib"), compress=3)
    known = set(train.text) | set(val.text)
    stats = {k: {"n": len(d), "classes": d.label.value_counts().to_dict()}
             for k, d in [("train", train), ("val", val)]}
    del Xtr, Xval, train, val
    rows, errors, baseline = [], [], []
    test_text = None
    overlaps = {}
    for domain in ["IMDb test", "Metacritic test"]:
        print(f"Test: {domain}", flush=True)
        df = oku(domain)
        overlap = df.text.isin(known)
        overlaps[domain] = int(overlap.sum())
        if overlap.any():
            raise ValueError(f"{domain}: train/val ile {overlap.sum()} birebir metin çakışması; inceleyin.")
        if domain == "IMDb test":
            test_text = set(df.text)
        else:
            overlaps["IMDb test / Metacritic test"] = int(df.text.isin(test_text).sum())
        y = etiket(df)
        stats[domain] = {"n": len(df), "classes": df.label.value_counts().to_dict()}
        predictions = {name: [] for name in NAMES}
        for i in range(0, len(df), 10000):
            X = tfidf.transform(df.text.iloc[i:i+10000])
            for name, (model, _) in best.items():
                predictions[name].append(model.predict(X))
            if i % 50000 == 0:
                print(f"  {min(i+10000, len(df)):,}/{len(df):,}", flush=True)
        for name in NAMES:
            pred = np.concatenate(predictions[name])
            m = metrik(y, pred)
            rows.append({"model": name, "domain": domain, **m})
            errors.extend(ornekler(df, domain, name, y, pred))
            print(f"  {name}: accuracy {m['accuracy']:.4f}, macro-F1 {m['f1_macro']:.4f}", flush=True)
        baseline.append({"domain": domain, "strategy": "always_positive", **metrik(y, np.ones_like(y))})
        pd.DataFrame(rows).to_csv(OUT / "test_results.csv", index=False)
        del df, predictions
    results = pd.DataFrame(rows)
    ciz(results)
    pd.DataFrame(errors).to_csv(OUT / "prediction_examples.csv", index=False)
    pd.DataFrame(baseline).to_csv(OUT / "positive_baseline.csv", index=False)
    config = {
        "seed": SEED, "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__, "numpy": np.__version__,
        "tfidf": {"max_features": 30000, "actual_features": len(tfidf.vocabulary_),
                  "ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True,
                  "lowercase": True, "norm": "l2", "dtype": "float32",
                  "token_pattern": tfidf.token_pattern},
        "selection": "IMDb validation macro F1; no retraining on validation or target",
        "class_labels": {"0": "negative", "1": "positive"},
        "datasets": stats, "exact_text_overlap": overlaps,
        "selected_models": {name: {"parameters": model.get_params(),
                                    "validation_macro_f1": row["f1_macro"], "fit_seconds": row["fit_seconds"]}
                            for name, (model, row) in best.items()},
        "total_seconds": time.perf_counter()-t0,
    }
    (OUT / "experiment_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print(f"Tamamlandı: {OUT} ({config['total_seconds']:.1f} sn)", flush=True)


if __name__ == "__main__":
    main()
