import streamlit as st
from rag.rag_pipeline import recommend_musics

st.set_page_config(
    page_title="Music Recommender",
    page_icon="📖",
    layout="centered"
)

st.title("Music Recommendation System")
st.write("Ask anything and get music recommendations")

query = st.text_input("Enter your book preference or question:")

if st.button("Recommend"):
    with st.spinner("Searching musics..."):
        result = recommend_musics(query)
    st.markdown("### ✅ Recommendations")
    st.write(result)

