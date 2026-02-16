import torch
import pandas as pd
from project.model.model import BERT4Rec
import argparse
from project.model.data_load import load_data
from pathlib import Path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load data
ratings, movies, user_sequences, movie_vocab, mask_token, unique_genres, unique_tags = load_data()

# Load model
model = BERT4Rec(
    num_movies=len(movies),
    genre_dim=len(unique_genres),
    tag_dim=len(unique_tags),
    max_len=50,
    hidden_size=128
)

def recommend_movies(user_id, user_sequences, movies, top_k=10):
    if user_id not in user_sequences:
        return ["No history for this user"]

    seq = user_sequences[user_id][-50:]
    input_ids = torch.tensor([seq], device=device)
    genre_vecs = torch.stack(movies.loc[seq, 'genre_vec'].tolist()).unsqueeze(0).to(device)
    tag_vecs = torch.stack(movies.loc[seq, 'tag_vec'].tolist()).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_ids, genre_vecs, tag_vecs)
        preds = torch.topk(logits[:, -1, :], k=top_k, dim=-1).indices.squeeze().cpu().numpy()

    recommended = movies[movies['movie_idx'].isin(preds)]['title'].tolist()
    return recommended

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Movie Recommendation CLI")
    parser.add_argument("user_id", type=int, help="User ID to get recommendations for")
    parser.add_argument("--top_k", type=int, default=10, help="Number of recommendations")
    parser.add_argument("-p", "--path", type=str, help="Path to the file you want to load")
   
    args = parser.parse_args()
    if args.path:
        model_path = args.path
    else:
        ROOT = Path(__file__).resolve().parents[3]
        model_path = ROOT/"models"/"bert4rec.pt"

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    recs = recommend_movies(args.user_id, user_sequences, movies, top_k=args.top_k)
    print(f"Recommendations for user {args.user_id}:")
    for r in recs:
        print(f"- {r}")
