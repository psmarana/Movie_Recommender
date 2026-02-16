from fastapi import FastAPI
from project.recommend.recommend import recommend_movies, user_sequences, movies

app = FastAPI()

@app.get("/recommend/{user_id}")
def recommend(user_id: int):
    recs = recommend_movies(user_id, user_sequences, movies, top_k=10)
    return {"user_id": user_id, "recommendations": recs}
