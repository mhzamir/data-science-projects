# 4. Music Pattern Analysis: Spotify Tracks

The sound of a song explains only about a quarter of how popular it gets. The rest is fame, marketing, playlists, and timing.

## The question

What do 114,000 Spotify tracks say about genre, sound, and popularity? Can the sound alone predict how popular a track is? And what natural groups of songs sound alike, across genre labels?

## The data

We used the **Spotify Tracks Dataset** by Maharshi Pandya, from Kaggle. It has 114,000 tracks across about 125 genre labels. Each track has Spotify audio features. Those include danceability, energy, valence, acousticness, tempo, and loudness. Each track also has a popularity score from 0 to 100.

Kaggle needs a login. So `analysis.py` downloads the same `dataset.csv` file from a public Hugging Face copy: https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset. The original is here: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset. The audio features are Spotify's. Reuse them under the data set's terms.

The same track can appear under more than one genre label. So we removed duplicates by `track_id`. That left **89,741 unique tracks** and **113 genres** to study. Mean popularity was 33.2. And 8.6% of tracks were explicit.

## What we did

First, we made a profile for each genre. We found mean popularity and mean audio features for each one.

Then we tried to predict popularity. We used a random forest with 10 audio features. We split the data 80/20. The question was simple. How much of popularity is in the sound?

Then we grouped songs by sound. We used K-Means clustering with k = 5. We scaled the audio features first. The goal was to find sound families that cut across genre labels.

## What we found

Here are the most popular genres by mean popularity. K-pop scored **59.4**. Pop-film scored 59.1. Metal scored 56.4. Chill scored 53.7. Latino scored 51.8.

Here are the least popular. Iranian scored 2.2. Romance scored 3.5. Jazz scored 9.8. Latin scored 9.9. Detroit-techno scored 11.1.

Read those with care. Genre labels overlap. And the catalogue was not sampled evenly. So these numbers say more about what is in the catalogue than about world taste.

On their own, audio features barely move with popularity. Loudness was +0.07. Danceability was +0.06. Instrumentalness was -0.13. That last one is the strongest signal. It means vocals help. Everything else was near zero.

The random forest popularity model scored **R² = 0.246**. Its average error was **MAE 13.7 points**. So sound explains about a quarter of the differences in popularity. The rest is artist fame, marketing, playlists, and timing. None of that is in the audio. The top features were acousticness, duration, danceability, valence, and speechiness.

We found **five sound groups**. You can see them in `outputs/cluster_profiles.csv`.

- *Upbeat dance-pop.* 34,237 tracks. Danceability 0.69. Valence 0.69. It had the highest mean popularity, at 34.2.
- *High-energy dark.* 26,496 tracks. Energy 0.81. Valence 0.31. Tempo 135 BPM. Think metal and EDM.
- *Mellow acoustic.* 20,701 tracks. Acousticness 0.67. Energy 0.39.
- *Quiet/sad acoustic.* 7,203 tracks. Energy 0.20. Valence 0.18.
- *Small oddball group.* 1,104 tracks. Acoustic, yet full of energy. It had the lowest popularity, at 25.0.

![Genre popularity](outputs/genre_popularity.png)
![Valence vs energy](outputs/valence_energy.png)
![Popularity correlations](outputs/popularity_correlations.png)

## What this means

The honest headline is a limit. You cannot hear a hit reliably from audio features.

An R² of about 0.25 is still useful for some jobs. It can help rank songs that sound alike for a similar audience. But it is useless as a crystal ball for signing artists.

The genre ranking also needs care. It says more about how the data was sampled than about music quality. The sample took 1,000 tracks per genre label. Tracks also repeat across labels. And Spotify's popularity score gives more weight to recent streams. So jazz at 9.8 does not mean nobody listens to jazz.

The groups are the most reusable part. Five clear sound families sum up the catalogue well. A playlist tool or a recommendation tool could use them right away.

## What this project cannot prove

Popularity is a snapshot score from when the data was collected. It moves over time.

Genre labels are messy and overlap. When we removed duplicates, we kept one label per track.

We have no artist data. We have no release date, playlist, or marketing data. Those are likely the things that drive the other 75% or so of popularity.

The audio features are Spotify's own estimates. They are not ground truth.

## Main lessons

1. Vocals, loudness, and danceability tilt toward popular. Instrumental tracks face a headwind. That link was -0.13.
2. Sound predicts about 25% of popularity. So model the business, not just the audio.
3. Five sound groups sum up 89,741 tracks better than 113 genre labels do.

## How to run it

```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
