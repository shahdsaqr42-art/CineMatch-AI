
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

# Load saved model and data
model = tf.keras.models.load_model("hybrid_movie_recommender.keras")

with open("recommendation_artifacts.pkl", "rb") as f:
    artifacts = pickle.load(f)

user2idx = artifacts["user2idx"]
movie2idx = artifacts["movie2idx"]
genre_cols = artifacts["genre_cols"]
genre_matrix = artifacts["genre_matrix"]
movies = artifacts["movies"]
ratings = artifacts["ratings"]

idx2user = {v: k for k, v in user2idx.items()}

# Page configuration
st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #101018;
    color: white;
}
h1 {
    color: #E8B86D;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #B8B8C8;
    font-size: 18px;
}
.movie-card {
    background: #20202D;
    padding: 18px;
    border-radius: 14px;
    margin-bottom: 12px;
    border: 1px solid #39394A;
}
.rating {
    color: #E8B86D;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🎬 CineMatch AI")
st.markdown(
    '<p class="subtitle">Your Taste. Your Movies. Powered by Deep Learning.</p>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("Find Movies Made for You")

user_ids = sorted(user2idx.keys())

selected_user = st.selectbox(
    "Select User ID",
    user_ids
)

def recommend_movies(user_id, top_n=10):

    user_idx = user2idx[user_id]

    watched = set(
        ratings.loc[
            ratings["user_id"] == user_id,
            "movie_id"
        ]
    )

    candidates = movies[
        ~movies["movie_id"].isin(watched)
    ].copy()

    candidates["movie_idx"] = candidates["movie_id"].map(movie2idx)

    candidates = candidates.dropna(subset=["movie_idx"])

    if candidates.empty:
        return pd.DataFrame()

    indices = candidates["movie_idx"].values.astype("int32")

    inputs = {
        "user_input": np.full(
            len(indices), user_idx, dtype="int32"
        ),
        "movie_input": indices,
        "genre_input": genre_matrix[indices]
    }

    scores = model.predict(inputs, verbose=0).flatten()

    candidates["predicted_rating"] = np.clip(scores, 1, 5)

    return candidates.sort_values(
        "predicted_rating",
        ascending=False
    ).head(top_n)

if st.button("✨ Get My Recommendations", use_container_width=True):

    with st.spinner("Finding movies you may love..."):

        recommendations = recommend_movies(selected_user)

    if recommendations.empty:
        st.warning("No recommendations available.")
    else:
        st.success("Your personalized recommendations are ready!")

        cols = st.columns(2)

        for i, (_, movie) in enumerate(recommendations.iterrows()):

            genres = [
                genre.replace("genre_", "")
                for genre in genre_cols
                if movie[genre] == 1
            ]

            with cols[i % 2]:
                st.markdown(
                    f"""
                    <div class="movie-card">
                        <h3>{movie['title']}</h3>
                        <p>{', '.join(genres) if genres else 'Movie'}</p>
                        <p class="rating">
                            ⭐ Predicted Rating:
                            {movie['predicted_rating']:.2f}/5
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

st.divider()

st.caption(
    "CineMatch AI | Hybrid Deep Learning Movie Recommendation System"
)
