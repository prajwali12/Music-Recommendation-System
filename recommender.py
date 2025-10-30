import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


class Recommender:
    """Simple content-based recommender using audio features and nearest neighbors.

    Inputs:
      - csv_path: path to SpotifyFeatures.csv
      - features: list of numeric feature column names to use

    Outputs:
      - methods that return a pandas.DataFrame of recommended tracks with similarity scores

    Error modes:
      - raises ValueError when track/artist/genre not found
    """

    def __init__(self, csv_path="SpotifyFeatures.csv", features=None, nn_neighbors=50):
        self.csv_path = csv_path
        # chosen features (numeric audio features)
        self.features = features or [
            "acousticness",
            "danceability",
            "energy",
            "instrumentalness",
            "liveness",
            "loudness",
            "speechiness",
            "tempo",
            "valence",
        ]
        self.nn_neighbors = nn_neighbors
        self.df = None
        self.scaler = None
        self.nn = None
        self.feature_matrix = None
        self._load_and_build()

    def _load_and_build(self):
        df = pd.read_csv(self.csv_path)

        # Basic cleaning: ensure features exist and are numeric
        for f in self.features:
            if f not in df.columns:
                raise ValueError(f"Feature column '{f}' not found in CSV")

        df_clean = df.copy()
        # Coerce numeric columns
        df_clean[self.features] = df_clean[self.features].apply(pd.to_numeric, errors="coerce")

        # Drop rows with missing feature values
        df_clean = df_clean.dropna(subset=self.features).reset_index(drop=True)

        # Build feature matrix and scale
        scaler = StandardScaler()
        X = scaler.fit_transform(df_clean[self.features].values)

        # Build nearest-neighbors index (cosine similarity)
        nn = NearestNeighbors(n_neighbors=min(self.nn_neighbors, len(df_clean)), metric="cosine")
        nn.fit(X)

        self.df = df_clean
        self.scaler = scaler
        self.feature_matrix = X
        self.nn = nn

    def _find_first_track_index(self, track_name, artist=None):
        q = str(track_name).strip().lower()
        cand = self.df[self.df["track_name"].str.lower().str.contains(q, na=False)]
        if artist is not None and len(cand) > 0:
            a = str(artist).strip().lower()
            cand2 = cand[cand["artist_name"].str.lower().str.contains(a, na=False)]
            if len(cand2) > 0:
                return cand2.index[0]
        if len(cand) > 0:
            return cand.index[0]
        return None

    def recommend_by_track(self, track_name, artist=None, n=10):
        """Recommend tracks similar to a given track name (optional artist to disambiguate).

        Returns a DataFrame of top-N recommendations (excluding the query track) with a similarity score (0-1).
        """
        idx = self._find_first_track_index(track_name, artist=artist)
        if idx is None:
            raise ValueError(f"Track '{track_name}' not found (artist={artist})")

        # Query using the scaled features
        qvec = self.feature_matrix[int(idx)].reshape(1, -1)
        k = min(n + 1, self.feature_matrix.shape[0])
        distances, indices = self.nn.kneighbors(qvec, n_neighbors=k)

        distances = distances[0]
        indices = indices[0]

        # convert cosine distance to similarity
        similarities = 1 - distances

        # drop the first result if it's the track itself (distance 0)
        results = []
        for sim, i in zip(similarities, indices):
            if int(i) == int(idx):
                continue
            row = self.df.loc[int(i)].copy()
            row["similarity"] = float(sim)
            results.append(row)
            if len(results) >= n:
                break

        return pd.DataFrame(results).reset_index(drop=True)

    def recommend_by_artist(self, artist_name, n=10):
        """Recommend tracks similar to the average audio-profile of an artist's tracks."""
        a = str(artist_name).strip().lower()
        subset = self.df[self.df["artist_name"].str.lower().str.contains(a, na=False)]
        if subset.empty:
            raise ValueError(f"Artist '{artist_name}' not found")
        centroid = subset[self.features].mean().values.reshape(1, -1)
        centroid_scaled = self.scaler.transform(centroid)
        k = min(n, self.feature_matrix.shape[0])
        distances, indices = self.nn.kneighbors(centroid_scaled, n_neighbors=k)
        similarities = 1 - distances[0]
        rows = []
        for sim, i in zip(similarities, indices[0]):
            row = self.df.loc[int(i)].copy()
            row["similarity"] = float(sim)
            rows.append(row)
        return pd.DataFrame(rows).reset_index(drop=True)

    def recommend_by_genre(self, genre, n=10):
        g = str(genre).strip().lower()
        subset = self.df[self.df["genre"].str.lower().str.contains(g, na=False)]
        if subset.empty:
            raise ValueError(f"Genre '{genre}' not found")
        centroid = subset[self.features].mean().values.reshape(1, -1)
        centroid_scaled = self.scaler.transform(centroid)
        k = min(n, self.feature_matrix.shape[0])
        distances, indices = self.nn.kneighbors(centroid_scaled, n_neighbors=k)
        similarities = 1 - distances[0]
        rows = []
        for sim, i in zip(similarities, indices[0]):
            row = self.df.loc[int(i)].copy()
            row["similarity"] = float(sim)
            rows.append(row)
        return pd.DataFrame(rows).reset_index(drop=True)


if __name__ == "__main__":
    print("Run 'test_run.py' to see a small smoke test of the recommender")
