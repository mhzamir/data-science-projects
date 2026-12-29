# 4. Music Pattern Analysis — Spotify Tracks

## Question
What do 114,000 Spotify tracks say about genre, sound, and popularity?
Can audio features alone predict how popular a track is — and what natural
"sound clusters" exist in the catalogue?

## Dataset (real, no login)
**Spotify Tracks Dataset** (Maharshi Pandya, Kaggle): 114,000 tracks across
~125 genre labels with Spotify Web API audio features (danceability, energy,
valence, acousticness, tempo, loudness, etc.) and a 0–100 popularity score.
Kaggle requires a login, so `analysis.py` downloads the identical
`dataset.csv` from its public Hugging Face mirror:
https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
Original: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
Audio features are Spotify's; reuse under the dataset's terms.

After de-duplicating by `track_id` (the same track appears under multiple
genre labels): **89,741 unique tracks, 113 genres** analysed. Mean
popularity 33.2; 8.6% of tracks are explicit.

## Methods
1. Genre profiles: mean popularity and mean audio features per genre.
2. Popularity prediction: random forest regressor on 10 audio features,
   80/20 split — how much of popularity is "in the sound"?
3. K-Means clustering (k = 5) on standardised audio features to find
   sound families that cut across genre labels.

## Results
- **Most popular genres (mean popularity):** k-pop **59.4**, pop-film 59.1,
  metal 56.4, chill 53.7, latino 51.8.
  **Least:** iranian 2.2, romance 3.5, jazz 9.8, latin 9.9,
  detroit-techno 11.1. (Genre labels overlap and catalogue sampling is
  uneven — read these as catalogue composition, not world taste.)
- **Audio features barely correlate with popularity** one-by-one:
  loudness +0.07, danceability +0.06, instrumentalness −0.13 (the
  strongest signal: vocals help), everything else near zero.
- **Random forest popularity model: R² = 0.246, MAE 13.7 points.**
  Sound explains about a quarter of popularity variance; the rest is
  artist fame, marketing, playlists, and timing — none of which are in
  the audio. Top features: acousticness, duration, danceability, valence,
  speechiness.
- **Five sound clusters** (see `outputs/cluster_profiles.csv`):
  - *Upbeat dance-pop* — 34,237 tracks, danceability 0.69, valence 0.69,
    highest mean popularity (34.2).
  - *High-energy dark* — 26,496 tracks, energy 0.81, valence 0.31,
    tempo 135 BPM (metal/EDM-like).
  - *Mellow acoustic* — 20,701 tracks, acousticness 0.67, energy 0.39.
  - *Quiet/sad acoustic* — 7,203 tracks, energy 0.20, valence 0.18.
  - *Small oddball cluster* — 1,104 tracks, acoustic yet energetic,
    lowest popularity (25.0).

![Genre popularity](outputs/genre_popularity.png)
![Valence vs energy](outputs/valence_energy.png)
![Popularity correlations](outputs/popularity_correlations.png)

## Discussion
The honest headline is a limit: you cannot hear a hit reliably from audio
features. R² ≈ 0.25 is useful for recommendation-style ranking (similar
sound, similar audience) but useless as an A&R crystal ball. The genre
popularity ranking also says more about how the dataset was sampled
(1,000 tracks per genre label, duplicates across labels) and Spotify's
popularity algorithm (recent streams weighted) than about musical quality —
jazz at 9.8 does not mean nobody listens to jazz. The clusters are the
most reusable output: five interpretable sound families that a playlist
or recommendation feature could use directly.

## Limitations
- Popularity is a snapshot score from collection time; it moves.
- Genre labels are noisy and overlapping; de-duplication keeps one label.
- No artist, release-date, playlist, or marketing variables — the very
  things that likely drive the other ~75% of popularity.
- Audio features are Spotify's proprietary estimates, not ground truth.

## Takeaways
1. Vocals, loudness, and danceability tilt popular; instrumental tracks
   face a headwind (−0.13 correlation).
2. Sound predicts ~25% of popularity — model the business, not just the audio.
3. Five sound clusters summarise 89,741 tracks better than 113 genre labels.

## Run
```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
