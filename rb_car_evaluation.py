"""
Rule-Based AI Experiments: Car Evaluation Dataset
Compares two rule-based classifiers:
  1. A hand-crafted expert system: v1 (fixed rules) and v2 (same domain logic,
     thresholds calibrated on training data only)
  2. An induced decision list (CN2-style sequential covering with beam search)

AI USE: This was written with the help of a youtube video.

Usage:
    1. Download car.data from the UCI repository
       (https://archive.ics.uci.edu/dataset/19/car+evaluation)
       and place it next to this script (or pass --data path/to/car.data).
    2. pip install pandas numpy scikit-learn matplotlib
    3. python rb_car_evaluation.py
Outputs are saved to the ./results folder.
"""

import argparse
import itertools
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

SEED = 42
COLUMNS = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
CLASSES = ["unacc", "acc", "good", "vgood"] #ordered worst -> best
FEATURES = COLUMNS[:-1]

#Data loading
def load_data(path):
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df = df.apply(lambda s: s.str.strip())
    assert df.isna().sum().sum() == 0, "Unexpected missing values"
    return df

#Algorithm 1: Hand-crafted expert system
#Rules are written from domain reasoning ONLY (what makes a car acceptable to a buyer), not tuned on test data. Rules are fired in priority order; the first
#rule whose condition is true decides the class (a "decision list" structure).
#Ordinal scores convert categorical levels into numbers so rules stay readable.
COST = {"vhigh": 0, "high": 1, "med": 2, "low": 3} #higher = cheaper
SIZE = {"small": 0, "med": 1, "big": 2}
SAFE = {"low": 0, "med": 1, "high": 2}
PERS = {"2": 0, "4": 1, "more": 2}

class ExpertSystem:
    name = "Expert system v1"

    def __init__(self):
        self.rules = [
            ("R1", "safety is low -> unacc (unsafe cars are never acceptable)",
             lambda r: SAFE[r.safety] == 0, "unacc"),
            ("R2", "capacity is 2 persons -> unacc (too small for family use)",
             lambda r: PERS[r.persons] == 0, "unacc"),
            ("R3", "buying + maintenance cost score <= 1 -> unacc (too expensive)",
             lambda r: COST[r.buying] + COST[r.maint] <= 1, "unacc"),
            ("R4", "safety high, >=4 persons, boot big, cost score >= 5 -> vgood",
             lambda r: SAFE[r.safety] == 2 and PERS[r.persons] >= 1
             and SIZE[r.lug_boot] == 2 and COST[r.buying] + COST[r.maint] >= 5, "vgood"),
            ("R5", "safety high, >=4 persons, boot not small, cost score >= 4 -> good",
             lambda r: SAFE[r.safety] == 2 and PERS[r.persons] >= 1
             and SIZE[r.lug_boot] >= 1 and COST[r.buying] + COST[r.maint] >= 4, "good"),
            ("R6", "cost score >= 2 -> acc (safe, roomy and affordable enough)",
             lambda r: COST[r.buying] + COST[r.maint] >= 2, "acc"),
        ]
        self.default = "unacc"
        self.fired = {}

    def fit(self, X, y=None): #no learning: rules are fixed in advance
        return self

    def predict(self, X):
        preds = []
        for r in X.itertuples(index=False):
            label = self.default
            for rid, _, cond, cls in self.rules:
                if cond(r):
                    label = cls
                    self.fired[rid] = self.fired.get(rid, 0) + 1
                    break
            else:
                self.fired["default"] = self.fired.get("default", 0) + 1
            preds.append(label)
        return np.array(preds)

    def describe(self):
        lines = [f"{rid}: {txt}" for rid, txt, _, _ in self.rules]
        lines.append(f"DEFAULT: {self.default}")
        return "\n".join(lines)

    @property
    def n_rules(self):
        return len(self.rules) + 1

#Algorithm 1b: Expert system v2 (knowledge-based structure, calibrated thresholds)
#Refinement of v1 using the same domain reasoning, but organised the way the dataset's own decision problem is structured: PRICE (buying + maintenance),
#COMFORT (doors + capacity + boot) and SAFETY are scored separately and then combined. The rule STRUCTURE is fixed by domain knowledge; only six numeric
#thresholds are calibrated, by exhaustive search on the TRAINING data only (maximising macro-F1). The test data is never used, so there is no leakage.
DOORS = {"2": 0, "3": 1, "4": 2, "5more": 2}

class ExpertSystemV2:
    name = "Expert system v2"

    GRID = {"p_min": [1, 2], "c_vg": [3, 4, 5, 6], "p_vg": [3, 4, 5, 6],
            "c_g": [2, 3, 4, 5, 6], "p_g": [2, 3, 4, 5, 6], "s_g": [1, 2]}
    # rule index -> class code (indices into CLASSES): R1-R3 unacc, R4 vgood, R5 good, R6 acc
    RULE_TO_CLASS = np.array([0, 0, 0, 0, 3, 2, 1])

    def __init__(self):
        self.params = {"p_min": 1, "c_vg": 5, "p_vg": 5, "c_g": 4, "p_g": 4, "s_g": 2}
        self.fired = {}

    @staticmethod
    def features(X):
        price = X["buying"].map(COST).values + X["maint"].map(COST).values
        comfort = (X["doors"].map(DOORS).values + X["lug_boot"].map(SIZE).values
                   + X["persons"].map(PERS).values)
        return {"price": price, "comfort": comfort,
                "safety": X["safety"].map(SAFE).values,
                "persons": X["persons"].map(PERS).values}

    @staticmethod
    def rule_index(f, p):
        """Return which rule (1-6) decides each record; rules fire in priority order."""
        idx = np.full(len(f["price"]), 6)                     # R6: acc
        good = (f["safety"] >= p["s_g"]) & (f["comfort"] >= p["c_g"]) & (f["price"] >= p["p_g"])
        vgood = (f["safety"] == 2) & (f["comfort"] >= p["c_vg"]) & (f["price"] >= p["p_vg"])
        idx[good] = 5
        idx[vgood] = 4
        idx[f["price"] <= p["p_min"]] = 3
        idx[f["persons"] == 0] = 2
        idx[f["safety"] == 0] = 1
        return idx

    @staticmethod
    def _macro_f1(y, pred):
        f1s = []
        for k in range(4):
            tp = ((pred == k) & (y == k)).sum()
            fp = ((pred == k) & (y != k)).sum()
            fn = ((pred != k) & (y == k)).sum()
            f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        return float(np.mean(f1s))

    def fit(self, X, y):
        f = self.features(X)
        y_codes = np.asarray(pd.Series(np.asarray(y)).map({c: i for i, c in enumerate(CLASSES)}))
        best, best_p = -1.0, dict(self.params)
        keys = list(self.GRID)
        for combo in itertools.product(*[self.GRID[k] for k in keys]):
            p = dict(zip(keys, combo))
            pred = self.RULE_TO_CLASS[self.rule_index(f, p)]
            score = self._macro_f1(y_codes, pred)
            if score > best:
                best, best_p = score, p
        self.params, self.train_macro_f1 = best_p, best
        return self

    def predict(self, X):
        idx = self.rule_index(self.features(X), self.params)
        for r, n in zip(*np.unique(idx, return_counts=True)):
            self.fired[f"R{r}"] = self.fired.get(f"R{r}", 0) + int(n)
        return np.array(CLASSES, dtype=object)[self.RULE_TO_CLASS[idx]]

    def describe(self):
        p = self.params
        return "\n".join([
            "(price score = buying + maintenance, 0-6, higher = cheaper;",
            " comfort score = doors + boot + capacity, 0-6; safety low/med/high = 0/1/2)",
            "R1: safety is low -> unacc",
            "R2: capacity is 2 persons -> unacc",
            f"R3: price score <= {p['p_min']} -> unacc",
            f"R4: safety high, comfort >= {p['c_vg']}, price >= {p['p_vg']} -> vgood",
            f"R5: safety >= {'high' if p['s_g'] == 2 else 'med'}, comfort >= {p['c_g']}, "
            f"price >= {p['p_g']} -> good",
            "R6: otherwise -> acc",
            "DEFAULT: unacc (not reached)"])

    n_rules = 7

def training_analysis(X_tr, y_tr, path):
    """Exploratory tables from the TRAINING data only, used to justify v2's structure."""
    f = ExpertSystemV2.features(X_tr.reset_index(drop=True))
    y = pd.Series(np.asarray(y_tr))
    ok = (f["safety"] > 0) & (f["persons"] > 0) #cases surviving R1 and R2
    parts = [
        "Training data: class by PRICE score (safety > low, capacity > 2)",
        pd.crosstab(f["price"][ok], y[ok]).reindex(columns=CLASSES, fill_value=0).to_string(),
        "\nTraining data: class by COMFORT score (safety = high, capacity > 2)",
        pd.crosstab(f["comfort"][ok & (f["safety"] == 2)], y[ok & (f["safety"] == 2)])
        .reindex(columns=CLASSES, fill_value=0).to_string(),
        "\nTraining data: class by SAFETY (capacity > 2)",
        pd.crosstab(f["safety"][f["persons"] > 0], y[f["persons"] > 0])
        .reindex(columns=CLASSES, fill_value=0).to_string()]
    text = "\n".join(parts)
    with open(path, "w") as fh:
        fh.write(text)
    print("=== Training-data analysis (informs expert system v2) ===\n" + text + "\n")

#Algorithm 2: Induced decision list (CN2-style sequential covering)
#Learn one rule at a time: beam search over conjunctions of (attribute = value) tests, scoring each by the Laplace estimate (correct+1)/(covered+k), which
#penalises rules that are accurate only because they cover very few examples.
#The best rule predicts the majority class of the examples it covers; those examples are removed and the process repeats (sequential covering).
class CN2DecisionList:
    name = "Induced decision list (CN2-style)"

    def __init__(self, beam_width=5, max_conditions=4, min_coverage=5, min_laplace=0.6):
        self.beam_width = beam_width
        self.max_conditions = max_conditions
        self.min_coverage = min_coverage
        self.min_laplace = min_laplace
        self.rules = [] #list of (conditions, class, covered, correct)
        self.default = None

    def _mask(self, X, conds):
        m = np.ones(len(X), dtype=bool)
        for a, v in conds:
            m &= (X[a].values == v)
        return m

    def _score(self, y_arr, mask, k):
        covered = mask.sum()
        if covered == 0:
            return 0.0, None, 0, 0
        vals, counts = np.unique(y_arr[mask], return_counts=True)
        best = counts.argmax()
        return (counts[best] + 1) / (covered + k), vals[best], int(covered), int(counts[best])

    def _find_rule(self, X, y_arr, k):
        literals = [(a, v) for a in FEATURES for v in sorted(X[a].unique())]
        beam, best = [()], None #best = (score, conds, cls, cov, cor)
        for _ in range(self.max_conditions):
            candidates = {}
            for conds in beam:
                used = {a for a, _ in conds}
                for lit in literals:
                    if lit[0] in used:
                        continue
                    new = tuple(sorted(conds + (lit,)))
                    if new in candidates:
                        continue
                    score, cls, cov, cor = self._score(y_arr, self._mask(X, new), k)
                    if cov >= self.min_coverage:
                        candidates[new] = (score, cls, cov, cor)
            if not candidates:
                break
            ranked = sorted(candidates.items(), key=lambda kv: (-kv[1][0], -kv[1][2]))
            beam = [c for c, _ in ranked[:self.beam_width]]
            top_conds, (s, cls, cov, cor) = ranked[0]
            if best is None or s > best[0]:
                best = (s, top_conds, cls, cov, cor)
        return best

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        y_arr = np.asarray(y)
        k = len(np.unique(y_arr))
        remaining = np.ones(len(X), dtype=bool)
        self.rules = []
        while remaining.sum() >= self.min_coverage:
            Xr, yr = X[remaining].reset_index(drop=True), y_arr[remaining]
            found = self._find_rule(Xr, yr, k)
            if found is None or found[0] < self.min_laplace:
                break
            _, conds, cls, cov, cor = found
            self.rules.append((conds, cls, cov, cor))
            remaining &= ~self._mask(X, conds)
        vals, counts = np.unique(y_arr[remaining] if remaining.any() else y_arr,
                                 return_counts=True)
        self.default = vals[counts.argmax()]
        return self

    def predict(self, X):
        X = X.reset_index(drop=True)
        preds = np.full(len(X), self.default, dtype=object)
        unassigned = np.ones(len(X), dtype=bool)
        for conds, cls, _, _ in self.rules:
            m = self._mask(X, conds) & unassigned
            preds[m] = cls
            unassigned &= ~m
        return preds

    def describe(self):
        lines = []
        for i, (conds, cls, cov, cor) in enumerate(self.rules, 1):
            txt = " AND ".join(f"{a}={v}" for a, v in conds)
            lines.append(f"R{i}: IF {txt} THEN {cls}   [covers {cov}, correct {cor}]")
        lines.append(f"DEFAULT: {self.default}")
        return "\n".join(lines)

    @property
    def n_rules(self):
        return len(self.rules) + 1

#Baseline (sanity check only)
class MajorityBaseline:
    name = "Majority-class baseline"

    def fit(self, X, y):
        vals, counts = np.unique(np.asarray(y), return_counts=True)
        self.label = vals[counts.argmax()]
        return self

    def predict(self, X):
        return np.full(len(X), self.label, dtype=object)

    n_rules = 1

#Evaluation helpers
def evaluate(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES,
                                                 zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=CLASSES, average="macro",
                                 zero_division=0),
            "per_class": pd.DataFrame({"precision": p, "recall": r, "f1": f}, index=CLASSES)}

def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(CLASSES); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)

def plot_comparison(cv, out_dir):
    """Save two charts from the cross-validation results (labels match the report tables)."""
    order = ["Majority-class baseline", "Expert system v1", "Expert system v2",
             "Induced decision list (CN2-style)"]
    labels = ["Baseline", "Expert v1", "Expert v2", "Induced list"]
    agg = cv.groupby("model")[["accuracy", "macro_f1"] + [f"recall_{c}" for c in CLASSES]]
    mean, std = agg.mean().loc[order], agg.std().loc[order]

    #Chart 1: accuracy and macro-F1
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.38
    xs = np.arange(len(order))
    for k, (col, name) in enumerate([("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]):
        ax.bar(xs + (k - 0.5) * w, mean[col], w, yerr=std[col], capsize=3, label=name)
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score (mean +/- SD, 10 folds)")
    ax.set_title("Accuracy and macro-F1 by model")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "comparison_accuracy_f1.png"), dpi=200)
    plt.close(fig)

    #Chart 2: per-class recall (excluding baseline)
    models = order[1:]
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.26
    xs = np.arange(len(CLASSES))
    for k, m in enumerate(models):
        vals = [mean.loc[m, f"recall_{c}"] for c in CLASSES]
        errs = [std.loc[m, f"recall_{c}"] for c in CLASSES]
        ax.bar(xs + (k - 1) * w, vals, w, yerr=errs, capsize=3, label=labels[k + 1])
    ax.set_xticks(xs); ax.set_xticklabels(CLASSES)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Recall (mean +/- SD, 10 folds)")
    ax.set_title("Per-class recall by model")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "comparison_recall_by_class.png"), dpi=200)
    plt.close(fig)


def make_models():
    return [MajorityBaseline(), ExpertSystem(), ExpertSystemV2(), CN2DecisionList()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/car.data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_data(args.data)
    X, y = df[FEATURES], df["class"]
    print(f"Loaded {len(df)} records.\nClass distribution:\n{y.value_counts()}\n")

    #Hold-out evaluation (70/30 stratified)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y,
                                              random_state=SEED)
    training_analysis(X_tr, y_tr, os.path.join(args.out, "training_analysis.txt"))
    summary, report_txt = [], []
    for model in make_models():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        res = evaluate(y_te, pred)
        summary.append({"model": model.name, "rules": model.n_rules,
                        "accuracy": res["accuracy"], "macro_f1": res["macro_f1"]})
        block = (f"=== {model.name} (hold-out test set, n={len(y_te)}) ===\n"
                 f"{classification_report(y_te, pred, labels=CLASSES, zero_division=0)}")
        print(block)
        report_txt.append(block)
        if hasattr(model, "describe"):
            desc = f"--- Rules: {model.name} ---\n{model.describe()}\n"
            print(desc); report_txt.append(desc)
        if hasattr(model, "fired"):
            print("Rule firing counts on test set:", model.fired, "\n")
        fname = model.name.split(" (")[0].lower().replace(" ", "_").replace("-", "_")
        plot_confusion(y_te, pred, model.name, os.path.join(args.out, f"cm_{fname}.png"))

    pd.DataFrame(summary).round(4).to_csv(os.path.join(args.out, "holdout_summary.csv"),
                                          index=False)
    with open(os.path.join(args.out, "holdout_report.txt"), "w") as f:
        f.write("\n".join(report_txt))

    #10-fold stratified cross-validation
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        for model in make_models():
            model.fit(X.iloc[tr], y.iloc[tr])
            res = evaluate(y.iloc[te], model.predict(X.iloc[te]))
            row = {"fold": fold, "model": model.name, "accuracy": res["accuracy"],
                   "macro_f1": res["macro_f1"], "rules": model.n_rules}
            for c in CLASSES:
                row[f"recall_{c}"] = res["per_class"].loc[c, "recall"]
            rows.append(row)
    cv = pd.DataFrame(rows)
    cv_summary = cv.drop(columns="fold").groupby("model").agg(["mean", "std"]).round(4)
    cv.to_csv(os.path.join(args.out, "cv_folds.csv"), index=False)
    cv_summary.to_csv(os.path.join(args.out, "cv_summary.csv"))
    plot_comparison(cv, args.out)
    print("=== 10-fold cross-validation (mean, std) ===")
    print(cv_summary[["accuracy", "macro_f1", "rules"]].to_string())
    print("\nPer-class recall (mean):")
    print(cv.groupby("model")[[f"recall_{c}" for c in CLASSES]].mean().round(3).to_string())

    #Rules induced from the full dataset (for the interpretability discussion)
    full = CN2DecisionList().fit(X, y)
    with open(os.path.join(args.out, "induced_rules_full_data.txt"), "w") as f:
        f.write(full.describe())
    print(f"\nFull-data induced rule list has {full.n_rules} rules "
          f"(saved to {args.out}/induced_rules_full_data.txt)")

if __name__ == "__main__":
    main()
