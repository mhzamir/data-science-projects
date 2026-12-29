"""
Premier League match outcome prediction (H / D / A).

Prediction time: BEFORE kickoff. Every feature uses only matches played
strictly before the match being predicted (rolling form, Elo updated
sequentially, rest days). No leakage: the current match's score, shots,
etc. are never used as features.

Data: football-data.co.uk Premier League CSVs (E0.csv per season),
downloaded live. https://football-data.co.uk/englandm.php
Inspiration: Mariana Antaya's Premier League prediction project and
AI Product House course (original implementation here; no code copied).

Run:  python analysis.py
Writes outputs/metrics.json, outputs/*.csv, outputs/*.png
"""
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

# season code -> label. 2026/27 is the current, partial season (if present).
SEASONS = {
    "2021": "2020/21", "2122": "2021/22", "2223": "2022/23",
    "2324": "2023/24", "2425": "2024/25", "2526": "2025/26",
    "2627": "2026/27",
}
BASE = "https://football-data.co.uk/mmz4281/{code}/E0.csv"
CLASSES = ["H", "D", "A"]  # fixed order everywhere


def download() -> pd.DataFrame:
    frames = []
    for code, label in SEASONS.items():
        r = requests.get(BASE.format(code=code), timeout=60)
        if r.status_code != 200 or len(r.content) < 500:
            print(f"{label}: not available (HTTP {r.status_code}), skipping")
            continue
        df = pd.read_csv(io.BytesIO(r.content), encoding="latin-1")
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTR"])
        df["season"] = label
        frames.append(df)
        print(f"{label}: {len(df)} matches")
    data = pd.concat(frames, ignore_index=True)
    data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, errors="coerce")
    data = data.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    return data


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Sequential pass: features from prior matches only, then update state."""
    elo = {}          # team -> Elo rating (start 1500, K=20, home edge 60)
    history = {}      # team -> list of (points, gf, ga)
    last_played = {}  # team -> date
    rows = []

    def team_feats(team, date):
        hist = history.get(team, [])[-5:]
        if hist:
            pts = np.mean([h[0] for h in hist])
            gf = np.mean([h[1] for h in hist])
            ga = np.mean([h[2] for h in hist])
        else:
            pts, gf, ga = 1.0, 1.2, 1.2  # neutral priors for new teams
        rest = (date - last_played[team]).days if team in last_played else 7
        return pts, gf, ga, min(rest, 21), len(history.get(team, []))

    for _, m in data.iterrows():
        home, away, date = m["HomeTeam"], m["AwayTeam"], m["Date"]
        eh, ea = elo.get(home, 1500.0), elo.get(away, 1500.0)
        hp, hgf, hga, hrest, hn = team_feats(home, date)
        ap, agf, aga, arest, an = team_feats(away, date)
        row = {
            "Date": date, "season": m["season"], "HomeTeam": home,
            "AwayTeam": away, "FTR": m["FTR"],
            "elo_diff": (eh + 60) - ea,          # includes home advantage
            "elo_home": eh, "elo_away": ea,
            "form_pts_diff": hp - ap,
            "gf_diff": hgf - agf, "ga_diff": hga - aga,
            "attack_vs_defence": (hgf - aga) - (agf - hga),
            "rest_diff": hrest - arest,
            "home_form_pts": hp, "away_form_pts": ap,
            "min_prior_matches": min(hn, an),
        }
        # Bookmaker odds (pre-match, so no leakage) - benchmark only,
        # NOT a model feature. Prefer market-average, fall back to Bet365.
        for prefix in ("Avg", "B365"):
            cols = [f"{prefix}H", f"{prefix}D", f"{prefix}A"]
            if all(c in m and pd.notna(m[c]) and m[c] > 1 for c in cols):
                inv = np.array([1 / m[c] for c in cols], dtype=float)
                row["odds_h"], row["odds_d"], row["odds_a"] = inv / inv.sum()
                break
        rows.append(row)

        # --- update state AFTER recording features (leakage rule) ---
        hg, ag = m["FTHG"], m["FTAG"]
        score_h = 1.0 if m["FTR"] == "H" else 0.5 if m["FTR"] == "D" else 0.0
        expected_h = 1 / (1 + 10 ** (-(((eh + 60) - ea) / 400)))
        elo[home] = eh + 20 * (score_h - expected_h)
        elo[away] = ea + 20 * ((1 - score_h) - (1 - expected_h))
        pts_h = 3 if m["FTR"] == "H" else 1 if m["FTR"] == "D" else 0
        pts_a = 3 if m["FTR"] == "A" else 1 if m["FTR"] == "D" else 0
        history.setdefault(home, []).append((pts_h, hg, ag))
        history.setdefault(away, []).append((pts_a, ag, hg))
        last_played[home] = last_played[away] = date

    return pd.DataFrame(rows), elo


FEATURES = ["elo_diff", "form_pts_diff", "gf_diff", "ga_diff",
            "attack_vs_defence", "rest_diff", "home_form_pts", "away_form_pts"]


def brier(y_true, proba):
    onehot = np.zeros_like(proba)
    for i, y in enumerate(y_true):
        onehot[i, CLASSES.index(y)] = 1
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def evaluate(name, y_true, proba):
    pred = [CLASSES[i] for i in proba.argmax(axis=1)]
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        # manual log loss: sklearn's log_loss assumes lexicographic label
        # order, which would mismatch our H/D/A probability columns.
        "log_loss": round(float(-np.mean([
            np.log(max(proba[i, CLASSES.index(y)], 1e-15))
            for i, y in enumerate(y_true)])), 4),
        "brier": round(brier(list(y_true), proba), 4),
    }, pred


def main():
    data = download()
    feats, final_elo = build_features(data)
    # Require some history so rolling features are meaningful.
    feats = feats[feats["min_prior_matches"] >= 3].reset_index(drop=True)

    seasons = sorted(feats["season"].unique())
    # Test = latest COMPLETE season (380 matches); current partial season,
    # if any, is reported separately and never trained on for the test.
    counts = feats.groupby("season").size()
    complete = [s for s in seasons if counts[s] >= 350]
    test_season = complete[-1]
    train = feats[feats["season"] < test_season]
    test = feats[feats["season"] == test_season]
    current = feats[feats["season"] > test_season]
    print(f"train {len(train)} ({train['season'].min()}..{train['season'].max()}), "
          f"test {len(test)} ({test_season}), current partial {len(current)}")

    Xtr, ytr = train[FEATURES], train["FTR"]
    Xte, yte = test[FEATURES], test["FTR"]

    results, preds = [], {}

    # Baseline 1: always home (probabilities = train class rates, shifted)
    rates = ytr.value_counts(normalize=True).reindex(CLASSES).fillna(0).values
    proba_home = np.tile([0.98, 0.01, 0.01], (len(test), 1))
    r, p = evaluate("Always home", yte, proba_home); results.append(r); preds["Always home"] = p

    # Baseline 2: bookmaker implied probabilities (overround removed)
    if {"odds_h", "odds_d", "odds_a"} <= set(test.columns):
        odds = test[["odds_h", "odds_d", "odds_a"]]
        mask = odds.notna().all(axis=1)
        r, p = evaluate("Bookmaker odds (implied)", yte[mask], odds[mask].values)
        r["n"] = int(mask.sum()); results.append(r); preds["Bookmaker odds (implied)"] = p

    # Models
    models = {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, random_state=42, n_jobs=-1),
    }
    probas = {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        proba = np.zeros((len(test), 3))
        for j, c in enumerate(model.classes_):
            proba[:, CLASSES.index(c)] = model.predict_proba(Xte)[:, j]
        probas[name] = proba
        r, p = evaluate(name, yte, proba); results.append(r); preds[name] = p

    # Elo-only logistic (how far does one number get you?)
    elo_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    elo_model.fit(train[["elo_diff"]], ytr)
    proba = np.zeros((len(test), 3))
    for j, c in enumerate(elo_model.classes_):
        proba[:, CLASSES.index(c)] = elo_model.predict_proba(test[["elo_diff"]])[:, j]
    r, p = evaluate("Elo only (logistic)", yte, proba); results.append(r)
    preds["Elo only (logistic)"] = p

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    res_df.to_csv(OUT / "model_comparison.csv", index=False)

    # Confusion + per-class recall for logistic regression
    cm = confusion_matrix(yte, preds["Logistic regression"], labels=CLASSES)
    pd.DataFrame(cm, index=[f"actual {c}" for c in CLASSES],
                 columns=[f"pred {c}" for c in CLASSES]).to_csv(OUT / "confusion_logistic.csv")
    recall = {c: round(float(cm[i, i] / cm[i].sum()), 4) for i, c in enumerate(CLASSES)}

    # Test predictions file (auditable, match by match)
    out_pred = test[["Date", "HomeTeam", "AwayTeam", "FTR"]].copy()
    out_pred[["p_home", "p_draw", "p_away"]] = probas["Logistic regression"].round(4)
    out_pred["predicted"] = preds["Logistic regression"]
    out_pred.to_csv(OUT / "test_predictions.csv", index=False)

    # --- Charts ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_df = res_df[res_df["model"] != "Always home"].sort_values("log_loss")
    ax.barh(plot_df["model"], plot_df["log_loss"], color="#3b6ea5")
    ax.set_xlabel(f"Log loss on {test_season} (lower is better)")
    ax.set_title("Premier League H/D/A prediction: model comparison")
    for i, v in enumerate(plot_df["log_loss"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center")
    fig.tight_layout(); fig.savefig(OUT / "model_comparison.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), [f"pred {c}" for c in CLASSES])
    ax.set_yticks(range(3), [f"actual {c}" for c in CLASSES])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_title(f"Logistic regression confusion, {test_season}")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close(fig)

    outcome_rates = (feats.groupby("season")["FTR"].value_counts(normalize=True)
                     .unstack().reindex(columns=CLASSES))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c, style in zip(CLASSES, ["o-", "s-", "^-"]):
        ax.plot(outcome_rates.index, outcome_rates[c] * 100, style, label=c)
    ax.set_ylabel("% of matches"); ax.legend(title="Result")
    ax.set_title("Home / draw / away rates by season")
    fig.tight_layout(); fig.savefig(OUT / "outcome_rates_by_season.png", dpi=150); plt.close(fig)

    pd.DataFrame(sorted(final_elo.items(), key=lambda kv: -kv[1]),
                 columns=["team", "elo_after_latest_match"]).round(1).to_csv(
        OUT / "current_elo.csv", index=False)

    metrics = {
        "source": "football-data.co.uk E0.csv per season",
        "seasons_downloaded": {s: int((data["season"] == s).sum()) for s in sorted(data["season"].unique())},
        "total_matches": int(len(data)),
        "matches_after_history_filter": int(len(feats)),
        "train_seasons": sorted(train["season"].unique().tolist()),
        "train_n": int(len(train)),
        "test_season": test_season, "test_n": int(len(test)),
        "current_partial_season_n": int(len(current)),
        "test_outcome_rates": {c: round(float((yte == c).mean()), 4) for c in CLASSES},
        "results": results,
        "logistic_recall_by_class": recall,
        "logistic_confusion_matrix": cm.tolist(),
        "features": FEATURES,
        "leakage_rule": "features computed from prior matches only; state updated after each match",
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
