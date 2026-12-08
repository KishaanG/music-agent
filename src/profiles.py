import json
import logging
import os
import re
import threading
import sys
from datetime import datetime, timezone

from file_reading import PROFILES_FOLDER, getFeatureData

NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
NAME_MAX_LENGTH = 40
SOURCES = ("compare", "label")

_logger = logging.getLogger(__name__)
_locks = {}
_locks_guard = threading.Lock()


def isValidName(name):
    return isinstance(name, str) and bool(NAME_PATTERN.match(name))


def suggestName(owner_name):
    return re.sub(r"[^A-Za-z0-9_-]", "", owner_name or "")[:NAME_MAX_LENGTH]


def profilePath(name):
    if not isValidName(name):
        raise ValueError(f"Not a valid profile name: {name!r}")
    return os.path.join(PROFILES_FOLDER, f"{name.lower()}.json")


def newProfile(name):
    profilePath(name)
    return {"name": name, "ratings": {}, "label_sessions": {}}


def readProfile(name):
    path = profilePath(name)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


LEVELS = ("love", "ok")


def withRating(profile, song_id, like, playlist_id, source, rated_at=None, level=None):
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    if level is not None and (level not in LEVELS or not like):
        raise ValueError(f"level must be one of {LEVELS} and only on a like, got {level!r}")
    if song_id in profile["ratings"]:
        return profile
    entry = {"like": bool(like), "playlist_id": playlist_id, "source": source,
             "rated_at": rated_at or datetime.now(timezone.utc).isoformat()}
    if level is not None:
        entry = {**entry, "level": level}
    return {**profile, "ratings": {**profile["ratings"], song_id: entry}}


def withLabelSession(profile, pool_id, own_id):
    return {**profile, "label_sessions": {**profile["label_sessions"], pool_id: own_id}}


def writeProfile(profile):
    os.makedirs(PROFILES_FOLDER, exist_ok=True)
    path = profilePath(profile["name"])
    temp_path = f"{path}.{threading.get_ident()}.tmp"
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(profile, file, indent=2, ensure_ascii=False)
    os.replace(temp_path, path)


def _lockFor(name):
    with _locks_guard:
        return _locks.setdefault(name.lower(), threading.Lock())


def _update(name, change):
    with _lockFor(name):
        updated = change(readProfile(name) or newProfile(name))
        writeProfile(updated)
        return updated


def addRating(name, song_id, like, playlist_id, source, level=None):
    return _update(name, lambda profile: withRating(profile, song_id, like, playlist_id, source, level=level))


def addLabelSession(name, pool_id, own_id):
    return _update(name, lambda profile: withLabelSession(profile, pool_id, own_id))


def ratedSongs(profile):
    return {song_id: entry["like"] for song_id, entry in profile["ratings"].items()}


def _playlistSongs(cache, playlist_id):
    if playlist_id not in cache:
        try:
            cache[playlist_id] = getFeatureData(playlist_id)["song_data"]
        except (OSError, ValueError, KeyError) as error:
            _logger.warning("Playlist %s is unavailable for past ratings: %s", playlist_id, error)
            cache[playlist_id] = {}
    return cache[playlist_id]


def pastRatingSongs(profile):
    cache, songs, labels, skipped = {}, {}, {}, 0
    for song_id, entry in profile["ratings"].items():
        song = _playlistSongs(cache, entry["playlist_id"]).get(song_id)
        if song is None:
            skipped += 1
            continue
        songs[song_id] = song
        labels[song_id] = 1.0 if entry["like"] else 0.0
    if skipped:
        _logger.warning("Skipped %d of %s's past ratings whose song features are missing", skipped, profile["name"])
    return songs, labels

def getGenreLikes(name):
    profile = readProfile(name)
    if profile is None:
        raise ValueError(f"No profile named {name!r}")
    songs, labels = pastRatingSongs(profile)

    rated, liked = {}, {}
    for song_id, like in labels.items():
        for genre in songs[song_id].get("genres") or ["(no genre)"]:
            rated[genre] = rated.get(genre, 0) + 1
            if like == 1.0:
                liked[genre] = liked.get(genre, 0) + 1

    return {
        genre: {"liked": liked.get(genre, 0), "rated": rated[genre],
                "like_rate": liked.get(genre, 0) / rated[genre]}
        for genre in sorted(rated, key=lambda g: (-liked.get(g, 0), -rated[g]))
    }

def printGenreLikes(name):
    print(name)
    for genre, c in getGenreLikes(name).items():
        print(f"  {genre:<24} {c['liked']:>3} / {c['rated']:<3} {c['like_rate']:.0%}")

def getLikedSongs(name):
    profile = readProfile(name)
    if profile is None:
        raise ValueError(f"No profile named {name!r}")
    songs, labels = pastRatingSongs(profile)
    return [
        {
            "id": song_id,
            "title": songs[song_id].get("title"),
            "artist": songs[song_id].get("artist"),
            "level": profile["ratings"][song_id].get("level"),  # "love", "ok", or None
        }
        for song_id, like in labels.items() if like == 1.0
    ]

def printLikedSongs(name):
    print(name)
    for s in getLikedSongs(name):
        level = s["level"] or "like"
        print(f" ({level}) {s['title']}")

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        names = sys.argv[1:]
        for name in names:
            printLikedSongs(name)
            printGenreLikes(name)
            print()