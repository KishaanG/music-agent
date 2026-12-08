import sys

import numpy as np

from model import BayesianLogisticRegression, buildFeatureMatrix
from profiles import readProfile, pastRatingSongs

# Default Parameters
K = 5
N_REPEATS = 10
N_PERMUTATIONS = 200
SEED = 0

def run_k_fold_on_profile(profile_name, k=K, n_repeats=N_REPEATS, n_permutations=N_PERMUTATIONS, seed=SEED):
    X, y, playlists = _get_data(profile_name)
    rng = np.random.default_rng(seed)

    print(f"{profile_name}: {len(y)} rated songs, {int(y.sum())} likes ({y.mean():.0%})")
    for p in np.unique(playlists):
        m = playlists == p
        print(f"{p}: {int(y[m].sum())} likes, {int(m.sum() - y[m].sum())} dislikes")

    runs = [_k_fold(X, y, k, rng.integers(1e9)) for _ in range(n_repeats)]
    f1 = np.mean([_f1_score(y, (prob >= 0.5).astype(int)) for prob in runs])
    base_f1 = _f1_score(y, np.ones(len(y), dtype=int))
    auc = np.mean([_playlist_auc(y, prob, playlists) for prob in runs])
    loss = np.mean([_log_loss(y, prob) for prob in runs])
    base_loss = _log_loss(y, np.full(len(y), y.mean()))

    null = np.array([
        _playlist_auc(yp, _k_fold(X, yp, k, rng.integers(1e9)), playlists)
        for yp in (_shuffle_within(y, playlists, rng) for _ in range(n_permutations))
    ])
    p_value = (np.sum(null >= auc) + 1) / (n_permutations + 1)

    print(f"  F1       {f1:.3f}   (always-like baseline: {base_f1:.3f})")
    print(f"  log loss {loss:.3f}   (predict base rate: {base_loss:.3f})")
    print(f"  within-playlist AUC {auc:.3f}, shuffled {null.mean():.3f} "
          f"(95th pct {np.percentile(null, 95):.3f}), p = {p_value:.3f}")
    print("  model beats chance" if p_value < 0.05 else "  can't tell it apart from chance yet")

def _get_data(profile_name):
    profile = readProfile(profile_name)
    if profile is None:
        raise ValueError(f"No profile found with name {profile_name!r}")
    songs, labels = pastRatingSongs(profile)
    X, song_ids, _ = buildFeatureMatrix(songs)
    y = np.array([labels[id] for id in song_ids])
    playlists = np.array([profile["ratings"][id]["playlist_id"] for id in song_ids])
    return X, y, playlists

def _k_fold(X, y, k, seed):
    n, d = X.shape
    if n < k:
        raise ValueError(f"Need at least k={k} rated songs, got {n}")

    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    prob = np.zeros(n)

    for i in range(k):
        val_idx= folds[i]
        trn_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        cov = np.eye(d)
        cov[0, 0] = 10.0
        model = BayesianLogisticRegression(np.zeros(d), cov)
        model.update(X[trn_idx], y[trn_idx])
        p, _ = model.predict(X[val_idx])
        prob[val_idx] = np.asarray(p).ravel()
    
    return prob

def _f1_score(yval, yhat):
    tp = np.sum((yval == 1) & (yhat == 1))
    fp = np.sum((yval == 0) & (yhat == 1))
    fn = np.sum((yval == 1) & (yhat == 0))
    precision = 0.0 if tp + fp == 0 else tp / (tp + fp)
    recall = 0.0 if tp + fn == 0 else tp / (tp + fn)
    return 0.0 if precision + recall == 0 else 2 * ((precision * recall) / (precision + recall))

def _shuffle_within(y, playlists, rng):
    yc = y.copy()
    for p in np.unique(playlists):
        idx = np.where(playlists == p)[0]
        yc[idx] = rng.permutation(y[idx])
    return yc

def _playlist_auc(y, prob, playlists):
    total, weight = 0.0, 0
    for p in np.unique(playlists):
        m = playlists == p
        pairs = np.sum(y[m] == 1) * np.sum(y[m] == 0)
        if pairs:
            total += _auc(y[m], prob[m]) * pairs
            weight += pairs
    return total / weight if weight else float("nan")

def _auc(y, prob):
    diff = prob[y == 1][:, None] - prob[y == 0][None, :]
    return np.mean(diff > 0) + 0.5 * np.mean(diff == 0)

def _log_loss(y, prob, eps=1e-12):
    prob = np.clip(prob, eps, 1 - eps)
    return -np.mean(y * np.log(prob) + (1-y) * np.log(1-prob))

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        names = sys.argv[1:]
        for name in names:
            run_k_fold_on_profile(name)
            print()