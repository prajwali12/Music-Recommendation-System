from recommender import Recommender


def smoke_test():
    r = Recommender(csv_path="SpotifyFeatures.csv")
    # Use a known Weeknd track from dataset
    try:
        df = r.recommend_by_track("Attention", artist="The Weeknd", n=5)
        print("Recommendations for The Weeknd - Attention:\n", df[["artist_name", "track_name", "similarity"]])
    except Exception as e:
        print("Smoke test failed:", e)


if __name__ == "__main__":
    smoke_test()
