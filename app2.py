# =========================
# IMPORT LIBRARIES
# =========================
import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Anime Recommender",
    page_icon="🎌",
    layout="wide"
)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("anime.csv")

    # Clean data
    df = df.drop_duplicates(subset="name")
    df = df.reset_index(drop=True)

    # Fill missing values
    df["genre"] = df["genre"].fillna("")
    df["type"] = df["type"].fillna("")

    # Create combined features
    df["combined_features"] = df["genre"] + " " + df["type"]

    return df

anime = load_data()

# =========================
# CREATE TF-IDF
# =========================
@st.cache_resource
def create_tfidf(data):
    tfidf = TfidfVectorizer(stop_words="english")
    matrix = tfidf.fit_transform(data["combined_features"])
    return matrix

tfidf_matrix = create_tfidf(anime)

# =========================
# CREATE INDEX
# =========================
indices = pd.Series(anime.index, index=anime["name"]).drop_duplicates()

# =========================
# FETCH POSTER
# =========================
def fetch_poster(name):
    try:
        url = f"https://api.jikan.moe/v4/anime?q={name}&limit=1"
        data = requests.get(url).json()
        return data['data'][0]['images']['jpg']['image_url']
    except:
        return "https://via.placeholder.com/300x400?text=No+Image"

# =========================
# RECOMMEND FUNCTION
# =========================
def recommend(title):
    if title not in indices:
        return pd.DataFrame()

    idx = indices[title]

    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    sim_scores = list(enumerate(sim_scores))

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:9]

    anime_indices = [i[0] for i in sim_scores]

    return anime.iloc[anime_indices]

# =========================
# CLEAN DROPDOWN
# =========================
anime_sorted = anime.sort_values(by="members", ascending=False)
anime_list = anime_sorted["name"].dropna().unique()[:2000]

# =========================
# CSS (NETFLIX STYLE)
# =========================
st.markdown("""
<style>

/* Background */
.main {
    background: linear-gradient(135deg, #020617, #0f172a);
}

/* Title */
h1 {
    font-size: 65px !important;
    text-align: center;
    color: #ff4b6e;
}

/* Subtitle */
p {
    text-align: center;
    font-size: 20px;
    color: #e2e8f0;
}

/* Dropdown */
.stSelectbox label {
    font-size: 24px !important;
    color: white !important;
}

/* Button */
.stButton>button {
    width: 100%;
    height: 55px;
    font-size: 20px;
    background: linear-gradient(90deg,#ff4b6e,#ff758c);
    color: white;
    border-radius: 10px;
    border: none;
}

/* Card */
.card {
    background: #111827;
    padding: 10px;
    border-radius: 10px;
    text-align: center;
    box-shadow: 0px 0px 10px rgba(255,75,110,0.4);
}

/* Image */
img {
    border-radius: 8px;
}

/* Footer */
.footer {
    text-align: center;
    font-size: 18px;
    color: white;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# TITLE
# =========================
st.title("🎌 Anime Recommendation System")
st.markdown("Find anime similar to your favorite ones")

# =========================
# DROPDOWN
# =========================
selected_anime = st.selectbox(
    "🎬 Select Your Favorite Anime",
    anime_list
)

# =========================
# BUTTON
# =========================
if st.button("Get Recommendations 🔥"):

    results = recommend(selected_anime)

    if results.empty:
        st.error("No recommendations found.")
    else:
        st.markdown("## 🎯 Recommended Anime")

        cols = st.columns(4)

        for i, row in results.iterrows():
            with cols[i % 4]:
                poster = fetch_poster(row['name'])

                st.markdown(f"""
                <div class="card">
                    <img src="{poster}" width="100%" style="height:250px; object-fit:cover;">
                    <h4 style="color:white;">{row['name']}</h4>
                    <p style="color:lightgray;">
                    ⭐ {row.get('rating', 'N/A')} <br>
                    🎬 {row.get('type', 'N/A')}
                    </p>
                </div>
                """, unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.markdown("""
<hr>
<div class="footer">
✨ Developed by <b>Aatequa Ansari</b>
</div>
""", unsafe_allow_html=True)
