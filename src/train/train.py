import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from project.model.data_load import load_data, MovieDataset
from project.model.model import BERT4Rec
from train.eval import hit_rate, ndcg, recall, mean_avg_precision
from pathlib import Path


# Load data
ratings, movies, user_sequences, movie_vocab, mask_token, unique_genres, unique_tags = load_data()

# Chronological split
seq_with_time = []
for uid, seq in user_sequences.items():
    if len(seq) > 1:
        last_time = ratings[ratings['movie_idx'].isin(seq)]['timestamp'].max()
        seq_with_time.append((seq, last_time))
seq_with_time.sort(key=lambda x: x[1])

split_idx = int(0.8 * len(seq_with_time))
train_seqs = {i: s for i, (s, _) in enumerate(seq_with_time[:split_idx])}
test_seqs  = {i: s for i, (s, _) in enumerate(seq_with_time[split_idx:])}

train_dataset = MovieDataset(train_seqs, movies, movie_vocab, mask_token, unique_genres, unique_tags)
test_dataset  = MovieDataset(test_seqs, movies, movie_vocab, mask_token, unique_genres, unique_tags)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BERT4Rec(num_movies=len(movie_vocab),
                 genre_dim=len(unique_genres),
                 tag_dim=len(unique_tags)).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
best_loss = float("inf")

num_epoch = 9
save_folder = "models"
save_filename = "bert4rec.pt"
DEFAULT_PATH = Path(__file__).resolve().parents[2]/"models"

# Training loop
for epoch in range(num_epoch):
    model.train()
    total_loss = 0
    for input_ids, labels, genre_vecs, tag_vecs in train_loader:
        input_ids, labels = input_ids.to(device), labels.to(device)
        genre_vecs, tag_vecs = genre_vecs.to(device), tag_vecs.to(device)
        logits = model(input_ids, genre_vecs, tag_vecs)
        # loss = F.cross_entropy
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Train Loss: {total_loss/len(train_loader):.4f}")

    # Evaluation
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for input_ids, labels, genre_vecs, tag_vecs in test_loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            genre_vecs, tag_vecs = genre_vecs.to(device), tag_vecs.to(device)
            logits = model(input_ids, genre_vecs, tag_vecs)
            preds = torch.topk(logits, k=10, dim=-1).indices.cpu().numpy()
            targets = labels.cpu().numpy()
            # Collect last-item predictions
            all_preds.extend([list(p[-1]) for p in preds])
            all_targets.extend([t[-1] for t in targets])

    hr = hit_rate(all_preds, all_targets, k=10)
    ndcg_score = ndcg(all_preds, all_targets, k=10)
    recall_score = recall(all_preds, all_targets, k=10)
    map_score = mean_avg_precision(all_preds, all_targets, k=10)

    print(f"Test HR@10: {hr:.4f}, NDCG@10: {ndcg_score:.4f}, Recall@10: {recall_score:.4f}, MAP@10: {map_score:.4f}")

    if total_loss/len(train_loader) < best_loss:
      best_loss = total_loss/len(train_loader)
      best_epoch = epoch + 1
      checkpoint_name = f"bert4rec-checkpoint-{best_epoch}.pt"
      checkpoint_path = DEFAULT_PATH/save_filename
      torch.save(model.state_dict(), checkpoint_path)
      print(f"Saved new best model at epoch {best_epoch} with loss={best_loss:.4f} → {checkpoint_name}")
