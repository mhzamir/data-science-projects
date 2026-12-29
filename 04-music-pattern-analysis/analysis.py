"""Music Pattern Analysis: Spotify Tracks Dataset (114k tracks, 125 genres).

Data: Kaggle 'Spotify Tracks Dataset' by Maharshi Pandya, mirrored on
Hugging Face (maharshipandya/spotify-tracks-dataset, dataset.csv) so it
downloads without a Kaggle login. Audio features from Spotify Web API.
Questions: what distinguishes genres, what audio features track popularity,
and what natural clusters exist in the catalogue?
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]


def main():
    df = pd.read_csv(URL)
    raw_rows = len(df)
    df = df.drop_duplicates(subset=["track_id"]).dropna(subset=FEATURES + ["popularity", "track_genre"])
    genre_pop = df.groupby("track_genre")["popularity"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    genre_audio = df.groupby("track_genre")[FEATURES].mean()
    corr = df[FEATURES + ["popularity"]].corr()["popularity"].drop("popularity").sort_values()

    Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df["popularity"],
                                          test_size=.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=250, min_samples_leaf=3, n_jobs=-1, random_state=42)
    rf.fit(Xtr, ytr); pred = rf.predict(Xte)
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)

    scaler = StandardScaler()
    km = KMeans(n_clusters=5, n_init=10, random_state=42)
    df["cluster"] = km.fit_predict(scaler.fit_transform(df[FEATURES]))
    profile = df.groupby("cluster").agg(
        tracks=("track_id", "count"), popularity=("popularity", "mean"),
        danceability=("danceability", "mean"), energy=("energy", "mean"),
        acousticness=("acousticness", "mean"), valence=("valence", "mean"),
        tempo=("tempo", "mean")).round(3)

    metrics = {
        "raw_rows": int(raw_rows), "unique_tracks_analysed": int(len(df)),
        "genres": int(df["track_genre"].nunique()),
        "mean_popularity": round(float(df["popularity"].mean()), 1),
        "most_popular_genres_mean": {k: round(float(v), 1) for k, v in genre_pop["mean"].head(5).items()},
        "least_popular_genres_mean": {k: round(float(v), 1) for k, v in genre_pop["mean"].tail(5).items()},
        "popularity_correlations": {k: round(float(v), 3) for k, v in corr.items()},
        "popularity_model_random_forest": {
            "r2": round(float(r2_score(yte, pred)), 3),
            "mae_popularity_points": round(float(mean_absolute_error(yte, pred)), 2),
            "top_features": {k: round(float(v), 3) for k, v in imp.head(5).items()}},
        "kmeans_clusters": profile.reset_index().to_dict("records"),
        "explicit_share_pct": round(float(100 * df["explicit"].astype(str).isin(["True", "true"]).mean()), 1),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    genre_pop.round(2).to_csv(OUT / "genre_popularity.csv")
    genre_audio.round(3).to_csv(OUT / "genre_audio_profiles.csv")
    profile.to_csv(OUT / "cluster_profiles.csv")

    fig, ax = plt.subplots(figsize=(9, 5))
    top = genre_pop.head(12)["mean"].sort_values()
    top.plot.barh(ax=ax); ax.set(title="Genres with highest mean popularity", xlabel="Mean popularity (0-100)")
    fig.tight_layout(); fig.savefig(OUT / "genre_popularity.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    sample = df.sample(4000, random_state=42)
    sc = ax.scatter(sample["valence"], sample["energy"], c=sample["popularity"],
                    s=6, alpha=.5, cmap="viridis")
    ax.set(title="Mood map: valence vs energy (colour = popularity)",
           xlabel="Valence (positiveness)", ylabel="Energy"); fig.colorbar(sc, ax=ax)
    fig.tight_layout(); fig.savefig(OUT / "valence_energy.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    corr.plot.barh(ax=ax); ax.set(title="Correlation of audio features with popularity")
    fig.tight_layout(); fig.savefig(OUT / "popularity_correlations.png", dpi=150); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
