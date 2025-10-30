# Music Recommender (SpotifyFeatures.csv)

Small content-based music recommender using audio features from `SpotifyFeatures.csv`.

Setup
1. Create a Python environment (recommended Python 3.9+).
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the Streamlit UI

```powershell
streamlit run app.py
```

Quick smoke test

```powershell
python test_run.py
```

How it works
- `recommender.py` loads `SpotifyFeatures.csv`, scales audio features, and builds a nearest-neighbors index using cosine distance.
- `app.py` is a Streamlit app: search by track, artist, or genre and get top-N similar tracks.

Next steps / improvements
- Add fuzzy matching, better UI, caching of built index, and expose Spotify preview links when track IDs are present.
- Add unit tests and packaging.
