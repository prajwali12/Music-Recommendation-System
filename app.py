import streamlit as st
from recommender import Recommender
import pandas as pd


@st.cache_data
def get_recommender():
    return Recommender(csv_path="SpotifyFeatures.csv")


def main():
    st.title("Music Recommender — Find songs like The Weeknd")

    rec = get_recommender()

    mode = st.radio("Search by", ["Track name", "Artist", "Genre"])

    if mode == "Track name":
        track = st.text_input("Track name (partial allowed)")
        artist = st.text_input("Artist (optional)")
        n = st.slider("Number of recommendations", 1, 30, 10)
        if st.button("Recommend") and track:
            try:
                df = rec.recommend_by_track(track, artist=artist if artist else None, n=n)
                st.write(f"Top {len(df)} recommendations for '{track}'")
                st.dataframe(df[["artist_name", "track_name", "genre", "popularity", "similarity"]])
            except Exception as e:
                st.error(str(e))

    elif mode == "Artist":
        artist = st.text_input("Artist name (partial allowed)")
        n = st.slider("Number of recommendations", 1, 30, 10)
        if st.button("Recommend") and artist:
            try:
                df = rec.recommend_by_artist(artist, n=n)
                st.write(f"Top {len(df)} recommendations for artist '{artist}'")
                st.dataframe(df[["artist_name", "track_name", "genre", "popularity", "similarity"]])
            except Exception as e:
                st.error(str(e))

    else:
        genre = st.text_input("Genre (partial allowed)")
        n = st.slider("Number of recommendations", 1, 30, 10)
        if st.button("Recommend") and genre:
            try:
                df = rec.recommend_by_genre(genre, n=n)
                st.write(f"Top {len(df)} recommendations for genre '{genre}'")
                st.dataframe(df[["artist_name", "track_name", "genre", "popularity", "similarity"]])
            except Exception as e:
                st.error(str(e))


if __name__ == "__main__":
    main()
