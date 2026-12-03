import json
import logging
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, wait

from yt_dlp import YoutubeDL

from file_reading import LABELS_FOLDER, TEMPORARY_AUDIO_FOLDER

SNIPPET_FOLDER = os.path.join(TEMPORARY_AUDIO_FOLDER, "snippets")
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
UNFINISHED_SUFFIXES = (".part", ".ytdl", ".tmp")
DOWNLOAD_WORKERS = 2
DOWNLOAD_TIMEOUT_SECONDS = 90

_logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS)
_in_flight = {}
_lock = threading.Lock()

SNIPPET_SECONDS = 30
SNIPPET_START_FRACTION = 0.35
DEFAULT_SNIPPET_START = 30
PERSON_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def isValidPersonName(name):
    return isinstance(name, str) and bool(PERSON_PATTERN.match(name))


def labelPath(person):
    return os.path.join(LABELS_FOLDER, f"{person}.json")


def newLabels(person, own_playlist, pool_playlist):
    return {"person": person, "own_playlist": own_playlist, "pool_playlist": pool_playlist, "ratings": {}}


def readLabels(person):
    path = labelPath(person)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def writeLabels(labels):
    os.makedirs(LABELS_FOLDER, exist_ok=True)
    path = labelPath(labels["person"])
    temp_path = f"{path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(labels, file, indent=2, ensure_ascii=False)
    os.replace(temp_path, path)


def withRating(labels, song_id, like):
    return {**labels, "ratings": {**labels["ratings"], song_id: bool(like)}}


def ratingQueue(person, pool_playlist, pool_songs, own_songs):
    candidates = sorted(id for id in pool_songs if id not in own_songs)
    return random.Random(f"{person}:{pool_playlist}").sample(candidates, len(candidates))


def nextSong(queue, ratings):
    return next((id for id in queue if id not in ratings), None)


def snippetWindow(duration_seconds):
    if not duration_seconds:
        return DEFAULT_SNIPPET_START, DEFAULT_SNIPPET_START + SNIPPET_SECONDS
    start = max(0, min(int(duration_seconds * SNIPPET_START_FRACTION), duration_seconds - SNIPPET_SECONDS))
    return start, min(duration_seconds, start + SNIPPET_SECONDS)


def isValidVideoId(video_id):
    return isinstance(video_id, str) and bool(VIDEO_ID_PATTERN.match(video_id))


def downloadAudio(video_id):
    os.makedirs(SNIPPET_FOLDER, exist_ok=True)
    options = {
        "format": "bestaudio[ext=m4a]/bestaudio",
        "outtmpl": os.path.join(SNIPPET_FOLDER, "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    with YoutubeDL(options) as ydl:
        ydl.download([f"https://www.youtube.com/watch?v={video_id}"])


def cachedSnippet(video_id):
    if not os.path.isdir(SNIPPET_FOLDER):
        return None
    for name in os.listdir(SNIPPET_FOLDER):
        if name.startswith(f"{video_id}.") and not name.endswith(UNFINISHED_SUFFIXES):
            return os.path.join(SNIPPET_FOLDER, name)
    return None


def _downloadAndForget(video_id):
    try:
        downloadAudio(video_id)
    finally:
        with _lock:
            _in_flight.pop(video_id, None)


def prefetchSnippet(video_id):
    if not isValidVideoId(video_id):
        raise ValueError(f"Not a YouTube video id: {video_id!r}")
    with _lock:
        if cachedSnippet(video_id):
            return None
        if video_id not in _in_flight:
            _in_flight[video_id] = _executor.submit(_downloadAndForget, video_id)
        return _in_flight[video_id]


def ensureSnippet(video_id):
    download = prefetchSnippet(video_id)
    if download is not None:
        download.result(timeout=DOWNLOAD_TIMEOUT_SECONDS)
    path = cachedSnippet(video_id)
    if path is None:
        raise FileNotFoundError(f"Audio for {video_id} did not download")
    return path


def removeSnippet(video_id):
    path = cachedSnippet(video_id)
    if path is None:
        return
    try:
        os.remove(path)
    except OSError as error:
        _logger.warning("Could not delete snippet %s: %s", path, error)


def waitForDownloads():
    with _lock:
        pending = list(_in_flight.values())
    wait(pending, timeout=DOWNLOAD_TIMEOUT_SECONDS)
