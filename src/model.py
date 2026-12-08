import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

def merge_playlists(songsA, songsB):
	result = {}
	for id, song in songsA.items():
		result[id] = {**song, "owner": "A"}
	for id, song in songsB.items():
		owner = "B"
		if id in result: owner = "Both"
		result[id] = {**song, "owner": owner}
	return result

# Audio features from AudioFeatures.getFeatures(), all numeric
# Tempo, beat strength, time to peak and the bass features were dropped, they made no measurable difference to accuracy
AUDIO_COLUMNS = [
	# "tempo",
	# "beat_strength",
	"integrated_loudness",
	"loudness_range",
	"main_frequency",
	"main_frequency_range",
	# "time_to_peak",
	"volume_mean",
	"volume_std",
	# "bass_volume_mean",
	# "bass_volume_std",
	# "bass_difference",
]

def getYear(song):
	date = song.get("release_date")
	if date is None:
		date = song.get("upload_date")
	if date is None:
		return np.nan
	return float(date[:4]) # return just the year

def getViews(song):
	views = song.get("view_count")
	if views is None:
		return np.nan
	else:
		return np.log1p(views)  # log so bigger view counts don't dominate

def numericFeatures(song):
	row = []
	for column in AUDIO_COLUMNS:
		value = song.get(column)
		if value is None:
			row.append(np.nan)
		else:
			row.append(float(value))

	row.append(getViews(song))
	row.append(getYear(song))
	return row


def getAllGenres(songs):
	all_genres = set()
	for song in songs.values():
		all_genres.update(song.get("genres", []))
	return sorted(all_genres) # return all the genres represented in all the songs provided


def genreFeatures(song, all_genres):
	song_genres = song.get("genres", [])
	row = []
	for genre in all_genres:
		if genre in song_genres:
			row.append(1.0)
		else:
			row.append(0.0)
	return row # return 1 if genre is in the song, 0 if not


def buildFeatureMatrix(songs):
	if not songs: raise ValueError("No songs")
	
	song_ids = list(songs.keys())
	all_genres = getAllGenres(songs)

	number_rows = []
	genre_rows = []
	for id in song_ids:
		number_rows.append(numericFeatures(songs[id])) # 1 list per song
		genre_rows.append(genreFeatures(songs[id], all_genres))
	numbers = np.array(number_rows) # lists of lists (vertical array)
	genres = np.array(genre_rows)
	
	mean = np.nanmean(numbers, axis=0)
	std = np.nanstd(numbers, axis=0)
	std = np.where(std == 0, 1, std) # avoid divide by 0 error
	numbers = np.nan_to_num((numbers - mean) / std)
	
	bias = np.ones((len(song_ids), 1))

	X = np.hstack([bias, numbers, genres])
	feature_names = ["bias"] + AUDIO_COLUMNS + ["log_view_count", "release_year"] + all_genres
	return X, song_ids, feature_names

ARTIST_PSEUDO_COUNT = 2.0
ARTIST_SEPARATORS = re.compile(r",|&|\(|\)|\bfeat\b\.?|\bft\b\.?|\bfeaturing\b|\sx\s", re.IGNORECASE)

def artistNames(song):
	return {name.strip().lower() for name in ARTIST_SEPARATORS.split(song.get("artist") or "") if name.strip()}

def artistScores(song_ids, songs, ratings, pseudo_count=ARTIST_PSEUDO_COUNT):
	known = {id: bool(like) for id, like in ratings.items() if id in songs}
	if not known:
		return np.zeros(len(song_ids))
	base_rate = np.mean(list(known.values()))
	if base_rate in (0.0, 1.0):
		return np.zeros(len(song_ids))
	rated_by_artist = {}
	for id in known:
		for name in artistNames(songs[id]):
			rated_by_artist.setdefault(name, set()).add(id)
	scores = []
	for id in song_ids:
		others = set().union(*(rated_by_artist.get(name, set()) for name in artistNames(songs[id]))) - {id}
		likes = sum(known[other] for other in others)
		rate = (likes + pseudo_count * base_rate) / (len(others) + pseudo_count)
		scores.append(logit(rate) - logit(base_rate))
	return np.array(scores)

# Prior mean that leans toward songs that look like the user's own playlist.
# Only the mean moves, not the covariance, so each rating still counts as much as it would with a flat prior.
def playlistPriorMean(X, song_ids, liked_ids, alpha=1.0):
	if not np.isfinite(alpha) or alpha < 0:
		raise ValueError(f"alpha must be a finite number >= 0, got {alpha}")
	liked = set(liked_ids)
	liked_rows = [i for i, id in enumerate(song_ids) if id in liked]
	other_rows = [i for i, id in enumerate(song_ids) if id not in liked]
	if not liked_rows or not other_rows:
		return np.zeros(X.shape[1])  # nothing to compare against, so fall back to a flat prior

	direction = X[liked_rows].mean(axis=0) - X[other_rows].mean(axis=0)  # how the liked songs differ from the rest
	direction[0] = 0.0  # leave the bias alone, so it doesn't predict that every song is liked
	return alpha * direction

class BayesianLogisticRegression:
	def __init__(self, _priorMean, _priorCov):
		_priorMean = np.array(_priorMean, dtype=float)
		_priorCov = np.array(_priorCov, dtype=float)
		n_features = len(_priorMean)
		if _priorMean.ndim != 1 or _priorCov.shape != (n_features, n_features):
			raise ValueError(f"priorCov must have shape ({n_features}, {n_features}) to match priorMean")
		if not np.allclose(_priorCov, _priorCov.T):
			raise ValueError("priorCov must be symmetric")
		try:
			np.linalg.cholesky(_priorCov)  # errors if any variance is <= 0
		except np.linalg.LinAlgError:
			raise ValueError("priorCov must be positive definite (all variances > 0)") from None
		self.priorCov = _priorCov
		self.priorMean = _priorMean
		self.priorPrecision = np.linalg.inv(_priorCov)  # like 1 / variance: big = confident
		self.postMean = _priorMean.copy()
		self.postCov = _priorCov.copy()
		self.X_seen = np.empty((0,len(_priorMean)))
		self.y_seen = np.empty(0)

	def loss(self, w):
		z = self.X_seen @ w
		negLogLikelihood = np.sum(np.logaddexp(0, z) - self.y_seen * z)  # how badly w explains the ratings
		diff = w - self.priorMean
		negLogPrior = 0.5 * diff @ self.priorPrecision @ diff  # penalty for moving away from the prior
		return negLogLikelihood + negLogPrior

	def gradient(self, w):
		probs = expit(self.X_seen @ w)
		return self.X_seen.T @ (probs - self.y_seen) + self.priorPrecision @ (w - self.priorMean)

	def hessian(self, w):
		probs = expit(self.X_seen @ w)
		curvature = probs * (1 - probs)
		return (self.X_seen.T * curvature) @ self.X_seen + self.priorPrecision  # how sharply the loss curves

	def validateRatings(self, X, y):
		X = np.atleast_2d(np.asarray(X, dtype=float))
		y = np.atleast_1d(np.asarray(y, dtype=float))
		n_features = len(self.priorMean)
		if X.ndim != 2 or X.shape[1] != n_features:
			raise ValueError(f"X must have shape (n_songs, {n_features}), got {X.shape}")
		if y.ndim != 1 or len(y) != len(X):
			raise ValueError(f"y must have one rating per song: {len(X)} songs, {y.shape} ratings")
		if not np.all(np.isfinite(X)):
			raise ValueError("X contains NaN or inf; fill missing features first")
		if not np.all(np.isin(y, [0.0, 1.0])):
			raise ValueError("y must be 0 (dislike) or 1 (like)")
		return X, y

	def update(self, X, y):
		X, y = self.validateRatings(X, y)
		old_X, old_y = self.X_seen, self.y_seen
		self.X_seen = np.vstack([old_X, X])
		self.y_seen = np.concatenate([old_y, y])

		try:
			result = minimize(self.loss, self.postMean, jac=self.gradient, hess=self.hessian, method="trust-exact")  # finds the w with the lowest loss
			if not result.success:
				raise RuntimeError(f"posterior fit did not converge: {result.message}")
			postCov = np.linalg.inv(self.hessian(result.x))  # sharp curve = small uncertainty
		except Exception:
			self.X_seen, self.y_seen = old_X, old_y  # undo, so a failed update changes nothing
			raise

		self.postMean = result.x
		self.postCov = (postCov + postCov.T) / 2  # rounding can make it slightly unsymmetric

	def predict(self, X):
		X = np.atleast_2d(np.asarray(X, dtype=float))
		logitMean = X @ self.postMean
		logitVar = np.einsum("ij,jk,ik->i", X, self.postCov, X)  # x^T postCov x for every song
		logitVar = np.maximum(logitVar, 0)
		probs = expit(logitMean / np.sqrt(1 + np.pi * logitVar / 8))  # more uncertainty pulls p toward 0.5
		return probs, np.sqrt(logitVar) # probabilities of liking each song, and the uncertainty in those probabilities

	def sampleWeights(self, rng=None):
		if rng is None:
			rng = np.random.default_rng()
		return rng.multivariate_normal(self.postMean, self.postCov)  # one random guess at the user's taste
