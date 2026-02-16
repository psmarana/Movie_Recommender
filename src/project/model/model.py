import torch
import torch.nn as nn
from transformers import BertConfig, BertModel

class MovieEmbedding(nn.Module):
    def __init__(self, num_movies, genre_dim, tag_dim, emb_dim=128, dropout=0.2):
        super().__init__()
        self.id_emb = nn.Embedding(num_movies+1, emb_dim)
        self.genre_proj = nn.Linear(genre_dim, emb_dim)
        self.tag_proj = nn.Linear(tag_dim, emb_dim)
        self.norm = nn.LayerNorm(emb_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, movie_ids, genre_vecs, tag_vecs):
        id_emb = self.id_emb(movie_ids)
        genre_emb = self.genre_proj(genre_vecs.float())
        tag_emb = self.tag_proj(tag_vecs.float())
        fused = id_emb + genre_emb + tag_emb
        fused = self.norm(fused)
        return self.dropout(fused)


class BERT4Rec(nn.Module):
    def __init__(self, num_movies, genre_dim, tag_dim, max_len=50, hidden_size=128):
        super().__init__()
        self.movie_emb = MovieEmbedding(num_movies, genre_dim, tag_dim, hidden_size)
        config = BertConfig(
            vocab_size=num_movies+1,
            hidden_size=hidden_size,
            num_attention_heads=4,
            num_hidden_layers=2,
            max_position_embeddings=max_len
        )
        self.bert = BertModel(config)
        self.fc = nn.Linear(hidden_size, num_movies+1)

    def forward(self, movie_ids, genre_vecs, tag_vecs):
        embeddings = self.movie_emb(movie_ids, genre_vecs, tag_vecs)
        outputs = self.bert(inputs_embeds=embeddings)
        hidden_states = outputs.last_hidden_state
        logits = self.fc(hidden_states)
        return logits
