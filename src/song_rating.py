import numpy as np

from file_reading import getFeatureData, uploadResults
from model import merge_playlists, buildFeatureMatrix, BayesianLogisticRegression

class SongRating():
    # p_fd: Playlist Feature Data Object
    # op_fd: Other Playlist Feature Data Object
    def __init__(self, p_fd, op_fd):
        self._songs = [p_fd["song_data"], op_fd["song_data"]]
        self._playlist_data = [p_fd["playlist_data"], op_fd["playlist_data"]]

        self.merged_playlist = merge_playlists(self._songs[0], self._songs[1])
        self._X, self._song_ids, self._feature_names = buildFeatureMatrix(self.merged_playlist)

        d = self._X.shape[1]
        self._model = BayesianLogisticRegression(np.zeros(d), np.eye(d))

        self._init_uncertainty = self._get_mean_uncertainty()
        self._songs_to_rate = [ x for x in self._song_ids if x not in list(p_fd["song_data"].keys()) ]
        self._current_song = None
        self._progress = 0.0

        self._thompsonSampling()

    def current(self):
        return self._current_song

    def allRatingsCompleted(self):
        return len(self._songs_to_rate) <= 0 or self._progress >= 1

    def ratingCompleted(self, id):
        return id not in self._songs_to_rate

    def rate(self, like):
        if type(like) is not bool:
            raise TypeError(f"rate(like={like}): like must be a boolean")
        if self._current_song not in self._song_ids:
            raise ValueError(f"song(id={self._current_song}) is not in Song ID list.")
        idx = self._song_ids.index(self._current_song)           
            
        self._model.update(self._X[[idx]], like)
        self._songs_to_rate.remove(self._current_song)
        self._updateProgress()
        self._thompsonSampling()

    def getPlaylistData(self):
        return self._playlist_data
    
    def getProgress(self):
        return f"{(self._progress * 100):.2f}"

    def getFinalPredictions(self):
        if not self.allRatingsCompleted():
            return None
        pred, _ = self._model.predict(self._X)
        return {
            song_id: {
                "artist": self.merged_playlist[song_id]["artist"], 
                "title": self.merged_playlist[song_id]["title"], 
                "probability": p.item()
            } 
            for song_id, p in zip(self._song_ids, pred)
        }

    def _get_mean_uncertainty(self):
        _, std = self._model.predict(self._X)
        return np.mean(std).item()

    def _updateProgress(self):
        self._progress = 1 - (self._get_mean_uncertainty() / self._init_uncertainty)

    def _thompsonSampling(self):
        w = self._model.sampleWeights()
        scores = self._X @ w

        for i, id in enumerate(self._song_ids):
            if id not in self._songs_to_rate:
                scores[i] = -np.inf

        best_idx = np.argmax(scores)
        if scores[best_idx] == -np.inf:
            self._current_song = None
        else:
            self._current_song = self._song_ids[best_idx]

class Comparison():
    def getID(p1_id, p2_id):
        return f"c_{p1_id}+{p2_id}"

    def __init__(self, p1_id, p2_id):
        self.id = Comparison.getID(p1_id, p2_id)

        p1_fd = getFeatureData(p1_id)
        p2_fd = getFeatureData(p2_id)

        # 0: p1, 1: p2
        self._sr = [SongRating(p1_fd, p2_fd), SongRating(p2_fd, p1_fd)]
        
        self._current = None
        self._next()

    def done(self):
        return self._sr[0].allRatingsCompleted() and self._sr[1].allRatingsCompleted()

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
                "percentage": f"{prob:.2f}"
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

    def exportResults(self):
        uploadResults(self.getResults(), self.id)

    def rate(self, like):
        if type(like) is not bool:
            raise TypeError(f"rateSong(like={like}): like must be a boolean")
        self._sr[self.getCurrentOwner()].rate(like)
        self._current = None
        if not self.done():
            self._next()
    
    def current(self):
        return self._current

    def getCurrentOwner(self):
        return self._current["owner"]

    def getDisplayData(self):
        data = []
        for i, x in enumerate(self._sr):
            data.append(x.getPlaylistData()[0])
            data[i]["progress"] = x.getProgress()
        return data

    # Returns tuple of indexes for _sr: (<owner_idx>, <rater_idx>)
    def _whosNext(self):
        for i, x in enumerate(self._sr):
            if x.allRatingsCompleted():
                return 1 - i, i
        idx = 0 if (self._sr[0].getProgress() <= self._sr[1].getProgress()) else 1
        return idx, 1 - idx

    def _next(self):
        if self._current is not None:
            raise RuntimeError("Rate current song before getting next one.")
        idx_o, idx_r = self._whosNext()
        self._current = {
            "owner": idx_o,
            "rater": idx_r,
            "song": self._sr[idx_o].current()
        }

if __name__ == "__main__":
    c = Comparison("PLJfwxBnQ4A6Q", "PLG5F1QgQ7kSY")
    while not c.done():
        c.rate(True)
    c.exportResults()