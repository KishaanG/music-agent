import sys

import numpy as np

from file_reading import getFeatureData
from model import BayesianLogisticRegression, buildFeatureMatrix, playlistPriorMean, artistScores
from profiles import readProfile, pastRatingSongs
from song_rating import PRIOR_STRENGTH

# Default Parameters
K = 5
N_REPEATS = 10
N_PERMUTATIONS = 200
SEED = 0

# Playlists each person rated every song of, so the app did not choose which songs were rated
FULL_POOLS = {
    "kishaan": ["PLbo7ydKeznHw", "PLJ0znSXEBYxM", "sample-playlist", "REGpart2"],
    "michael": ["PLc8bf9yHHCuw"],
}

def run_k_fold_on_profile(profile_name, k=K, n_repeats=N_REPEATS, n_permutations=N_PERMUTATIONS, seed=SEED, only_playlists=None):
    X, y, playlists, song_ids, songs, prior_mean = _get_data(profile_name, only_playlists)
    rng = np.random.default_rng(seed)

    print(f"{profile_name}: {len(y)} rated songs, {int(y.sum())} likes ({y.mean():.0%})")
    for p in np.unique(playlists):
        m = playlists == p
        print(f"{p}: {int(y[m].sum())} likes, {int(m.sum() - y[m].sum())} dislikes")

    runs = [_k_fold(X, y, song_ids, songs, prior_mean, k, rng.integers(1e9)) for _ in range(n_repeats)]
    recall, precision = np.nanmean([_recall_precision(y, prob >= 0.5) for prob in runs], axis=0)
    auc = np.mean([_playlist_auc(y, prob, playlists) for prob in runs])
    loss = np.mean([_log_loss(y, prob) for prob in runs])
    base_loss = _log_loss(y, np.full(len(y), y.mean()))

    null = np.array([
        _playlist_auc(yp, _k_fold(X, yp, song_ids, songs, prior_mean, k, rng.integers(1e9)), playlists)
        for yp in (_shuffle_within(y, playlists, rng) for _ in range(n_permutations))
    ])
    p_value = (np.sum(null >= auc) + 1) / (n_permutations + 1)

    print(f"  predict a like when p >= 0.5: recall {recall:.3f}, precision {precision:.3f} "
          f"(always-like precision: {y.mean():.3f})")
    print(f"  log loss {loss:.3f}   (predict base rate: {base_loss:.3f})")
    print(f"  within-playlist AUC {auc:.3f}, shuffled {null.mean():.3f} "
          f"(95th pct {np.percentile(null, 95):.3f}), p = {p_value:.3f}")
    print("  model beats chance" if p_value < 0.05 else "  can't tell it apart from chance yet")

def _get_data(profile_name, only_playlists=None):
    profile = readProfile(profile_name)
    if profile is None:
        raise ValueError(f"No profile found with name {profile_name!r}")
    songs, labels = pastRatingSongs(profile)
    if only_playlists is not None:
        songs, labels = _keep_playlists(profile, songs, labels, only_playlists)

    own_id = _own_playlist_id(profile)
    own_songs = {}
    if own_id is None:
        print(f"{profile_name}: no own playlist on record, so the prior is flat")
    else:
        try:
            own_songs = getFeatureData(own_id)["song_data"]
        except FileNotFoundError:
            raise ValueError(f"{profile_name}'s own playlist {own_id} has no feature file in feature_data") from None

    # like the app: scale features over the own playlist and the rated songs together,
    # and lean the prior toward songs that look like the own playlist
    all_songs = {**own_songs, **songs}
    X_all, all_ids, _ = buildFeatureMatrix(all_songs)
    prior_mean = playlistPriorMean(X_all, all_ids, own_songs.keys(), PRIOR_STRENGTH)

    song_ids = []
    rated_rows = []
    for row, id in enumerate(all_ids):
        if id in songs:
            song_ids.append(id)
            rated_rows.append(row)

    X = X_all[rated_rows]
    y = np.array([labels[id] for id in song_ids])
    playlists = np.array([profile["ratings"][id]["playlist_id"] for id in song_ids])
    return X, y, playlists, song_ids, songs, prior_mean

# The own playlist is the one the person rated against on the Label page.
def _own_playlist_id(profile):
    own_ids = set(profile.get("label_sessions", {}).values())
    if len(own_ids) > 1:
        raise ValueError(f"{profile['name']} has more than one own playlist: {sorted(own_ids)}")
    if not own_ids:
        return None
    return list(own_ids)[0]

# Keep only the ratings from the given playlists, before the features are scaled and the prior is built
def _keep_playlists(profile, songs, labels, keep):
    kept_songs = {}
    kept_labels = {}
    for id in songs:
        if profile["ratings"][id]["playlist_id"] in keep:
            kept_songs[id] = songs[id]
            kept_labels[id] = labels[id]
    return kept_songs, kept_labels

def _k_fold(X, y, song_ids, songs, prior_mean, k, seed):
    n = X.shape[0]
    if n < k:
        raise ValueError(f"Need at least k={k} rated songs, got {n}")

    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    prob = np.zeros(n)
    fold_prior = np.append(prior_mean, 0.0)  # no prior lean on the artist score, same as the app

    for i in range(k):
        val_idx = folds[i]
        trn_idx = np.concatenate([folds[j] for j in range(k) if j != i])

        # artist score from the training folds only, so a test song's own rating can't leak in
        training_ratings = {song_ids[j]: y[j] == 1 for j in trn_idx}
        X_fold = np.column_stack([X, artistScores(song_ids, songs, training_ratings)])

        model = BayesianLogisticRegression(fold_prior, np.eye(len(fold_prior)))
        model.update(X_fold[trn_idx], y[trn_idx])
        p, _ = model.predict(X_fold[val_idx])
        prob[val_idx] = np.asarray(p).ravel()

    return prob

def _recall_precision(yval, predicted_like):
    tp = np.sum((yval == 1) & predicted_like)
    recall = tp / np.sum(yval == 1)
    precision = np.nan if np.sum(predicted_like) == 0 else tp / np.sum(predicted_like)
    return recall, precision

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
    names = sys.argv[1:]
    full_pools = "--full-pools" in names
    if full_pools:
        names.remove("--full-pools")
    for name in names:
        if full_pools:
            run_k_fold_on_profile(name, only_playlists=FULL_POOLS[name])
        else:
            run_k_fold_on_profile(name)
        print()