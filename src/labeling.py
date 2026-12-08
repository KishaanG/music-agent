import hashlib
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
from yt_dlp import YoutubeDL

import profiles
from file_reading import TEMPORARY_AUDIO_FOLDER, getCookies

SNIPPET_FOLDER = os.path.join(TEMPORARY_AUDIO_FOLDER, "snippets")
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
UNFINISHED_SUFFIXES = (".part", ".ytdl", ".tmp")
DOWNLOAD_WORKERS = 2
DOWNLOAD_TIMEOUT_SECONDS = 90
COOKIES_LOCATION = getCookies

_logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS)
_in_flight = {}
_lock = threading.Lock()

SNIPPET_SECONDS = 30
SNIPPET_START_FRACTION = 0.35
DEFAULT_SNIPPET_START = 30


def isValidPersonName(name):
    return profiles.isValidName(name)


def labelCandidates(pool_songs, own_songs):
    return sorted(id for id in pool_songs if id not in own_songs)


def labelRng(person, pool_playlist, rating_count):
    digest = hashlib.sha256(f"{person.lower()}:{pool_playlist}:{rating_count}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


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
    if COOKIES_LOCATION is not None:
        options["cookies"] = COOKIES_LOCATION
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
