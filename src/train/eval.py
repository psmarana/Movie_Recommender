import numpy as np

def hit_rate(preds, targets, k=10):
    hits = sum(1 for p, t in zip(preds, targets) if t in p[:k])
    return hits / len(targets)

def ndcg(preds, targets, k=10):
    ndcg_score = 0
    for p, t in zip(preds, targets):
        if t in p[:k]:
            rank = p.index(t) + 1
            ndcg_score += 1 / np.log2(rank + 1)
    return ndcg_score / len(targets)

def recall(preds, targets, k=10):
    recall_score = sum(1 for p, t in zip(preds, targets) if t in p[:k])
    return recall_score / len(targets)

def mean_avg_precision(preds, targets, k=10):
    ap_sum = 0
    for p, t in zip(preds, targets):
        if t in p[:k]:
            rank = p.index(t) + 1
            ap_sum += 1 / rank
    return ap_sum / len(targets)
