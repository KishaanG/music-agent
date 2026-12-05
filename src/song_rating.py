import numpy as np

import profiles
from file_reading import getFeatureData, uploadResults
from model import merge_playlists, buildFeatureMatrix, playlistPriorMean, artistScores, BayesianLogisticRegression

PRIOR_STRENGTH = 1.0
MINIMUM_RATINGS = 30  # how far the prior leans toward the rater's own playlist (0 = flat prior)

class SongRating():
    # p_fd: Playlist Feature Data Object
    # op_fd: Other Playlist Feature Data Object
    def __init__(self, p_fd, op_fd, rater_name=None, rng=None):
        self._rng = rng if rng is not None else np.random.default_rng()
        self._songs = [p_fd["song_data"], op_fd["song_data"]]
        self._playlist_data = [p_fd["playlist_data"], op_fd["playlist_data"]]
        self._rater_name = rater_name
        profile = profiles.readProfile(rater_name) if rater_name is not None else None

        self.merged_playlist = merge_playlists(self._songs[0], self._songs[1])
        self._all_songs = {**self.merged_playlist, **self._pastOnlySongs(profile)}
        self._X_base, self._song_ids_all, base_names = buildFeatureMatrix(self._all_songs)
        self._feature_names = base_names + ["artist_score"]
        self._song_ids = self._song_ids_all[:len(self.merged_playlist)]
        base_prior = playlistPriorMean(self._X_base[:len(self._song_ids)], self._song_ids, p_fd["song_data"].keys(), PRIOR_STRENGTH)
        self._prior_mean = np.append(base_prior, 0.0)
        self._ratings = dict(profiles.ratedSongs(profile)) if profile is not None else {}

        self._songs_to_rate = [ x for x in self._song_ids if x not in list(p_fd["song_data"].keys()) ]
        self._song_ratings = { x: True for x in self._song_ids if x in list(p_fd["song_data"].keys())}
        self._current_song = None

        self._progress = {
            "total": len(self._songs[1].keys()),
            "rated": 0,
            "percentage": 0.0
        }

        self._skipAlreadyRated()
        self._model, self._X = self._fitted(self._ratings)
        self._thompsonSampling()

    def _pastOnlySongs(self, profile):
        if profile is None:
            return {}
        past_songs, _ = profiles.pastRatingSongs(profile)
        return {id: song for id, song in past_songs.items() if id not in self.merged_playlist}

    def _fitted(self, ratings):
        X_all = np.column_stack([self._X_base, artistScores(self._song_ids_all, self._all_songs, ratings)])
        model = BayesianLogisticRegression(self._prior_mean, np.eye(len(self._prior_mean)))
        rows = [i for i, id in enumerate(self._song_ids_all) if id in ratings]
        if rows:
            model.update(X_all[rows], [1.0 if ratings[self._song_ids_all[i]] else 0.0 for i in rows])
        return model, X_all[:len(self._song_ids)]

    def _skipAlreadyRated(self):
        already_rated = {id: bool(self._ratings[id]) for id in self._songs_to_rate if id in self._ratings}
        if not already_rated:
            return
        self._songs_to_rate = [id for id in self._songs_to_rate if id not in already_rated]
        self._song_ratings = {**self._song_ratings, **already_rated}
        self._updateProgress()

    def current(self):
        return self._current_song

    def allRatingsCompleted(self):
        return self._progress["total"] - self._progress["rated"] == 0

    def minimumRatingsCompleted(self):
        return self._progress["rated"] >= min(MINIMUM_RATINGS, self._progress["total"])

    def ratingCompleted(self, id):
        return id not in self._songs_to_rate

    def rate(self, like, level=None):
        if type(like) is not bool:
            raise TypeError(f"rate(like={like}): like must be a boolean")
        song = self._current_song
        if song not in self._song_ids:
            raise ValueError(f"song(id={song}) is not in Song ID list.")
        ratings = {**self._ratings, song: like}
        model, X = self._fitted(ratings)
        if self._rater_name is not None:
            profiles.addRating(self._rater_name, song, like, self._playlist_data[1]["playlist_id"], "compare", level=level)

        self._ratings, self._model, self._X = ratings, model, X
        self._songs_to_rate.remove(song)
        self._song_ratings[song] = like
        self._updateProgress()
        self._thompsonSampling()

    def getPlaylistData(self):
        return self._playlist_data
    
    def getProgress(self):
        return self._progress

    def getSongRatings(self):
        return self._song_ratings

    # Progress as a number from 0 to 1, for comparing (getProgress is text for display)
    def getProgressValue(self):
        return self._progress

    def getFinalPredictions(self):
        if not self.minimumRatingsCompleted():
            return None
        pred, std = self._model.predict(self._X)
        return {
            song_id: {
                "artist": self.merged_playlist[song_id]["artist"], 
                "title": self.merged_playlist[song_id]["title"], 
                "probability": p.item(),
                "confidence": c,
                self._playlist_data[0]["owner_name"]: self._song_ratings.get(song_id)
            } 
            for song_id, p, c in zip(self._song_ids, pred, std)
        }

    def _updateProgress(self):
        total = self._progress["total"]
        rated = total - len(self._songs_to_rate)
        self._progress["rated"] = rated
        self._progress["percentage"] = f"{(rated / total):.2f}"

    def _thompsonSampling(self):
        unrated = set(self._songs_to_rate)
        scores = self._X @ self._model.sampleWeights(self._rng)
        scores = np.where([id in unrated for id in self._song_ids], scores, -np.inf)
        best_idx = int(np.argmax(scores))
        self._current_song = self._song_ids[best_idx] if np.isfinite(scores[best_idx]) else None

class Comparison():
    def getID(p1_id, p2_id, name1=None, name2=None):
        if name1 is None and name2 is None:
            return f"c_{p1_id}+{p2_id}"
        return f"c_{p1_id}+{p2_id}+{(name1 or '').lower()}+{(name2 or '').lower()}"

    def __init__(self, p1_id, p2_id, name1=None, name2=None):
        self.id = Comparison.getID(p1_id, p2_id, name1, name2)
        self._names = (name1, name2)

        p1_fd = getFeatureData(p1_id)
        p2_fd = getFeatureData(p2_id)

        # 0: p1, 1: p2
        self._sr = [SongRating(p1_fd, p2_fd, name1), SongRating(p2_fd, p1_fd, name2)]

        self._current = None
        if not self.done():
            self._next()

    def done(self):
        return self._sr[0].minimumRatingsCompleted() and self._sr[1].minimumRatingsCompleted()

    def getResults(self):
        if not self.done():
            return None
        p1 = self._sr[0].getFinalPredictions()
        p2 = self._sr[1].getFinalPredictions()

        results = {}
        for id in p1:
            prob = p1[id]["probability"] * p2[id]["probability"]
            results[id] = {
                "artist": p1[id]["artist"],
                "title": p1[id]["title"],
                "probability": prob,
                "percentage": f"{(prob*100):.2f}"
            }
        results = sorted(
            results.items(), 
            key=lambda item: (
                -item[1]["probability"],
                item[1]["artist"].lower(),
                item[1]["title"].lower()
            )
        )
        return { 
            "playlist_data": {
                pd["playlist_id"]: {
                    "playlist_title": pd["playlist_title"],
                    "owner": pd["owner_name"]
                }
                for pd in (self._sr[0].getPlaylistData())
            }, 
            "results": results
        }

    def playlistCandidates(self):
        merged = self._sr[0].merged_playlist
        ratings = [sr.getSongRatings() for sr in self._sr]
        predictions = [sr.getFinalPredictions() or {} for sr in self._sr]
        return merged, ratings, predictions

    def exportResults(self):
        uploadResults(self.getResults(), self.id)

    def rate(self, like, level=None):
        if type(like) is not bool:
            raise TypeError(f"rateSong(like={like}): like must be a boolean")
        if self._current is None:
            raise RuntimeError("There is no song to rate in this comparison.")
        self._sr[self.getCurrentRater()].rate(like, level)
        self._next()
    
    def current(self):
        return self._current

    def currentSongData(self):
        if self._current is None:
            return None
        return self._sr[self.getCurrentRater()].merged_playlist[self._current["song"]]

    def getCurrentOwner(self):
        return self._current["owner"]

    def getCurrentRater(self):
        return self._current["rater"]

    def getDisplayData(self):
        data = []
        for x, name in zip(self._sr, self._names):
            playlist_data = x.getPlaylistData()[0]
            rater_name = name if name is not None else playlist_data.get("owner_name")
            data.append({**playlist_data, "progress": x.getProgress(), "rater_name": rater_name})
        return data

    def _needsRatings(self, i):
        return not self._sr[i].minimumRatingsCompleted() and not self._sr[i].allRatingsCompleted()

    def _whosNext(self):
        rater = self._current["rater"] if self._current else 0
        if self._sr[rater].allRatingsCompleted() or (not self._needsRatings(rater) and self._needsRatings(1 - rater)):
            rater = 1 - rater
        return 1 - rater, rater

    def _next(self):
        if self._current is not None and self._current["song"] not in self._sr[self._current["rater"]].getSongRatings():
            raise RuntimeError("Rate current song before getting next one.")
        idx_o, idx_r = self._whosNext()
        song = self._sr[idx_r].current()
        self._current = None if song is None else { "owner": idx_o, "rater": idx_r, "song": song }

if __name__ == "__main__":
    c = Comparison("PLJfwxBnQ4A6Q", "PLG5F1QgQ7kSY")
    while not c.done():
        c.rate(True)
    c.exportResults()