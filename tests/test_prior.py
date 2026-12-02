"""Tests for using A's playlist as the prior. Run with: python -m unittest discover -s tests"""

import sys
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import model  # noqa: E402
from song_rating import SongRating  # noqa: E402


def fakeSong(video_id, tempo, genres):
    return {"video_id": video_id, "title": f"title {video_id}", "artist": "artist", "tempo": tempo, "genres": genres}


def fakePlaylist(playlist_id, songs):
    return {
        "playlist_data": {"playlist_id": playlist_id, "playlist_title": playlist_id, "owner_name": playlist_id},
        "song_data": {song["video_id"]: song for song in songs},
    }


class PlaylistPriorMeanTest(unittest.TestCase):
    def setUp(self):
        # columns: bias, numeric, genre
        self.X = np.array([
            [1.0, 1.0, 1.0],
            [1.0, 3.0, 1.0],
            [1.0, -2.0, 0.0],
            [1.0, -2.0, 0.0],
        ])
        self.song_ids = ["a1", "a2", "b1", "b2"]

    def test_is_difference_between_liked_mean_and_other_mean(self):
        prior = model.playlistPriorMean(self.X, self.song_ids, ["a1", "a2"], alpha=1.0)
        expected = self.X[:2].mean(axis=0) - self.X[2:].mean(axis=0)
        expected[0] = 0.0
        np.testing.assert_allclose(prior, expected)

    def test_strength_does_not_depend_on_playlist_sizes(self):
        X_small = np.array([[1.0, 1.0], [1.0, -1.0]])
        X_big = np.array([[1.0, 1.0]] * 10 + [[1.0, -1.0]])  # liked playlist is 10x bigger
        small = model.playlistPriorMean(X_small, ["a0", "b0"], ["a0"], alpha=1.0)
        big = model.playlistPriorMean(X_big, [f"a{i}" for i in range(10)] + ["b0"], [f"a{i}" for i in range(10)], alpha=1.0)
        np.testing.assert_allclose(small, big)

    def test_bias_stays_zero(self):
        prior = model.playlistPriorMean(self.X, self.song_ids, ["a1", "a2"], alpha=1.0)
        self.assertEqual(prior[0], 0.0)

    def test_alpha_scales_the_prior(self):
        one = model.playlistPriorMean(self.X, self.song_ids, ["a1", "a2"], alpha=1.0)
        two = model.playlistPriorMean(self.X, self.song_ids, ["a1", "a2"], alpha=2.0)
        np.testing.assert_allclose(two, 2 * one)

    def test_alpha_zero_gives_flat_prior(self):
        prior = model.playlistPriorMean(self.X, self.song_ids, ["a1", "a2"], alpha=0.0)
        np.testing.assert_allclose(prior, np.zeros(3))

    def test_genre_shared_equally_gets_no_weight(self):
        X = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])  # both songs have the genre
        prior = model.playlistPriorMean(X, ["a1", "b1"], ["a1"], alpha=1.0)
        self.assertAlmostEqual(prior[2], 0.0)

    def test_ignores_liked_ids_not_in_pool(self):
        with_extra = model.playlistPriorMean(self.X, self.song_ids, ["a1", "a2", "missing"], alpha=1.0)
        without = model.playlistPriorMean(self.X, self.song_ids, ["a1", "a2"], alpha=1.0)
        np.testing.assert_allclose(with_extra, without)

    def test_does_not_modify_X(self):
        before = self.X.copy()
        model.playlistPriorMean(self.X, self.song_ids, ["a1", "a2"], alpha=1.0)
        np.testing.assert_array_equal(self.X, before)

    def test_flat_prior_when_no_liked_songs_in_pool(self):
        prior = model.playlistPriorMean(self.X, self.song_ids, ["missing"], alpha=1.0)
        np.testing.assert_allclose(prior, np.zeros(3))

    def test_flat_prior_when_every_song_is_liked(self):
        prior = model.playlistPriorMean(self.X, self.song_ids, self.song_ids, alpha=1.0)
        np.testing.assert_allclose(prior, np.zeros(3))

    def test_raises_on_negative_alpha(self):
        with self.assertRaises(ValueError):
            model.playlistPriorMean(self.X, self.song_ids, ["a1"], alpha=-1.0)


class SongRatingPriorTest(unittest.TestCase):
    def setUp(self):
        playlist_a = fakePlaylist("A", [
            fakeSong("a1", 170, ["drum and bass"]),
            fakeSong("a2", 175, ["drum and bass"]),
            fakeSong("a3", 172, ["drum and bass"]),
        ])
        playlist_b = fakePlaylist("B", [
            fakeSong("b_similar", 173, ["drum and bass"]),
            fakeSong("b_different", 70, ["folk"]),
            fakeSong("b_other", 80, ["folk"]),
        ])
        self.rating = SongRating(playlist_a, playlist_b)

    def test_prior_covariance_is_unchanged(self):
        d = len(self.rating._feature_names)
        np.testing.assert_allclose(self.rating._model.priorCov, np.eye(d))

    def test_prior_mean_uses_playlist_a(self):
        self.assertFalse(np.allclose(self.rating._model.priorMean, 0.0))
        self.assertEqual(self.rating._model.priorMean[0], 0.0)

    def test_before_any_rating_a_like_song_beats_unlike_song(self):
        probs, _ = self.rating._model.predict(self.rating._X)
        ids = self.rating._song_ids
        self.assertGreater(probs[ids.index("b_similar")], 0.5)
        self.assertLess(probs[ids.index("b_different")], 0.5)

    def test_only_b_songs_are_rated(self):
        self.assertEqual(sorted(self.rating._songs_to_rate), ["b_different", "b_other", "b_similar"])


if __name__ == "__main__":
    unittest.main()
