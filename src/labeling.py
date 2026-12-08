import hashlib
from urllib.parse import quote

import numpy as np

import profiles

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


# YouTube player link that plays just the snippet; nothing is downloaded, the browser streams it
def embedUrl(video_id, start, end):
    safe_id = quote(str(video_id), safe="")
    return f"https://www.youtube.com/embed/{safe_id}?start={int(start)}&end={int(end)}&autoplay=1&rel=0"
