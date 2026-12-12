# Blind test: pick saves the model's top 15 and 15 random unrated songs, score runs a one-sided Fisher's exact test on the likes.
import json
import sys

import numpy as np
from scipy.stats import fisher_exact

import profiles
from file_reading import getFeatureData
from song_rating import SongRating

GROUP_SIZE = 15


def pick(rater, own_id, other_id, seed, record_path):
    own_songs = getFeatureData(own_id)["song_data"]
    predictions = SongRating(getFeatureData(own_id), getFeatureData(other_id), rater).getFinalPredictions()
    if predictions is None:
        raise ValueError(f"{rater} needs more ratings before the model can predict")
    rated = profiles.ratedSongs(profiles.readProfile(rater))

    unrated = []
    for id in predictions:
        if id not in own_songs and id not in rated:
            unrated.append(id)
    unrated.sort(key=lambda id: predictions[id]["probability"], reverse=True)

    top_ids = unrated[:GROUP_SIZE]
    random_ids = np.random.default_rng(seed).choice(unrated[GROUP_SIZE:], GROUP_SIZE, replace=False).tolist()

    songs = {}
    for group, ids in [("top", top_ids), ("random", random_ids)]:
        for id in ids:
            songs[id] = {"group": group, "predicted": round(predictions[id]["probability"], 4),
                         "artist": predictions[id]["artist"], "title": predictions[id]["title"]}
    with open(record_path, "w", encoding="utf-8") as file:
        json.dump({"songs": songs}, file, indent=2, ensure_ascii=False)


def score(record_path, blind_profile_name):
    with open(record_path, "r", encoding="utf-8") as file:
        songs = json.load(file)["songs"]
    ratings = profiles.ratedSongs(profiles.readProfile(blind_profile_name))

    likes = {"top": 0, "random": 0}
    for id, song in songs.items():
        if ratings[id]:
            likes[song["group"]] += 1

    table = [[likes["top"], GROUP_SIZE - likes["top"]], [likes["random"], GROUP_SIZE - likes["random"]]]
    p_value = fisher_exact(table, alternative="greater").pvalue
    print(f"liked {likes['top']} of the top {GROUP_SIZE} and {likes['random']} of the random {GROUP_SIZE}")
    print(f"one-sided Fisher's exact test: p = {p_value:.3f}, {'PASS' if p_value < 0.05 else 'FAIL'}")


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6])
    if sys.argv[1] == "score":
        score(sys.argv[2], sys.argv[3])
