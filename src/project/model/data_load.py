import pandas as pd
import torch
from torch.utils.data import Dataset
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
def load_data():
    ratings = pd.read_csv(ROOT/"data"/ "ml-latest-small"/ "ratings.csv")
    movies = pd.read_csv(ROOT/"data"/ "ml-latest-small"/ "movies.csv")
    tags = pd.read_csv(ROOT/"data"/ "ml-latest-small"/ "tags.csv")

    movie_vocab = {mid: idx for idx, mid in enumerate(movies['movieId'].unique())}
    movies['movie_idx'] = movies['movieId'].map(movie_vocab)

    ratings = ratings[ratings['rating'] >= 3]
    ratings = ratings.sort_values(['userId', 'timestamp'])
    ratings['movie_idx'] = ratings['movieId'].map(movie_vocab)
    tags['movie_idx'] = tags['movieId'].map(movie_vocab)

    user_sequences = defaultdict(list)
    for row in ratings.itertuples():
        user_sequences[row.userId].append(row.movie_idx)

    # Genres
    unique_genres = set(g for gs in movies['genres'] for g in gs.split('|'))
    genre2idx = {g: i for i, g in enumerate(unique_genres)}

    def encode_genres(genres_str):
        vec = torch.zeros(len(unique_genres))
        for g in genres_str.split('|'):
            vec[genre2idx[g]] = 1
        return vec

    movies['genre_vec'] = movies['genres'].apply(encode_genres)

    # Tags
    unique_tags = tags['tag'].unique()
    tag2idx = {t: i for i, t in enumerate(unique_tags)}
    movie_tags = tags.groupby('movie_idx')['tag'].apply(list).to_dict()

    def encode_tags(movie_idx):
        vec = torch.zeros(len(unique_tags))
        if movie_idx in movie_tags:
            for t in movie_tags[movie_idx]:
                vec[tag2idx[t]] = 1
        return vec

    movies['tag_vec'] = movies['movie_idx'].apply(encode_tags)

    mask_token = len(movie_vocab)

    return ratings, movies, user_sequences, movie_vocab, mask_token, unique_genres, unique_tags


class MovieDataset(Dataset):
    def __init__(self, sequences, movies, movie_vocab, mask_token, unique_genres, unique_tags, max_len=50):
        self.data = []
        self.movies = movies
        self.movie_vocab = movie_vocab
        self.mask_token = mask_token
        self.unique_genres = unique_genres
        self.unique_tags = unique_tags
        self.max_len = max_len

        for seq in sequences.values():
            if len(seq) > 1:
                self.data.append(seq[-max_len:])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = self.data[idx]
        # input_ids = [self.movie_vocab[m] for m in seq]
        input_ids = seq.copy()
        labels = input_ids.copy()
        genre_vecs = torch.stack(self.movies.loc[seq, 'genre_vec'].tolist())
        tag_vecs = torch.stack(self.movies.loc[seq, 'tag_vec'].tolist())

        # Masking
        for i in range(len(input_ids)):
            if torch.rand(1).item() < 0.15:
                input_ids[i] = self.mask_token
                labels[i] = -100

        # Padding
        pad_len = self.max_len - len(input_ids)
        input_ids = input_ids + [0] * pad_len
        labels = labels + [-100] * pad_len
        genre_pad = torch.zeros(pad_len, len(self.unique_genres))
        tag_pad = torch.zeros(pad_len, len(self.unique_tags))
        genre_vecs = torch.cat([genre_vecs, genre_pad], dim=0)
        tag_vecs = torch.cat([tag_vecs, tag_pad], dim=0)

        return torch.tensor(input_ids), torch.tensor(labels), genre_vecs, tag_vecs
