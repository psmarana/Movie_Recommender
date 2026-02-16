import streamlit as st
from project.recommend.recommend import recommend_movies, user_sequences, movies
# from src.utils import get_path

st.title("Movie Recommendation System")

user_id = st.number_input("Enter User ID:", min_value=1, step=1)

if st.button("Get Recommendations"):
    recs = recommend_movies(user_id, user_sequences, movies, top_k=10)
    st.write("Recommended Movies:")
    for r in recs:
        st.write(f"- {r}")
