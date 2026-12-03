DEFAULT_SIZE = 60
YOUTUBE_LINK_LIMIT = 50
GUESS_THRESHOLD = 0.5
STATUS_ORDER = {"shared": 0, "liked": 1, "predicted": 2}
JUDGE_OF_OWNER = {"A": 1, "B": 0}


def _entry(song_id, song, status, chance):
    return {"id": song_id, "title": song.get("title") or "", "artist": song.get("artist") or "",
            "owner": song.get("owner"), "status": status, "chance": chance}


def _rankKey(e):
    return STATUS_ORDER[e["status"]], -e["chance"], e["artist"].lower(), e["title"].lower()


def rankedOrder(entries):
    return sorted(entries, key=_rankKey)


def _entryFor(song_id, song, ratings, predictions):
    judge = JUDGE_OF_OWNER.get(song.get("owner"))
    if judge is None:
        return _entry(song_id, song, "shared", 1.0)
    rating = ratings[judge].get(song_id)
    if rating is False:
        return None
    if rating is True:
        return _entry(song_id, song, "liked", 1.0)
    chance = predictions[judge].get(song_id, {}).get("probability")
    return None if chance is None else _entry(song_id, song, "predicted", chance)


def rankedSongs(merged, ratings, predictions):
    entries = [_entryFor(song_id, song, ratings, predictions) for song_id, song in merged.items()]
    return rankedOrder(e for e in entries if e)


def balancedPlaylist(ranked, size):
    shared = [e for e in ranked if e["owner"] == "Both"][:size]
    remaining = size - len(shared)
    side_a, side_b = ([e for e in ranked if e["owner"] == owner] for owner in ("A", "B"))
    take_a = min(len(side_a), max(remaining - len(side_b), (remaining + 1) // 2))
    take_b = min(len(side_b), remaining - take_a)
    return rankedOrder(shared + side_a[:take_a] + side_b[:take_b])


MODES = ("best", "balanced")


def chooseMode(requested):
    return requested if requested in MODES else "best"


def pickPlaylist(ranked, size, mode):
    if mode == "balanced":
        return balancedPlaylist(ranked, size)
    return ranked[:size]


def chooseSize(requested, rated_counts, available):
    limit = min(available, max(DEFAULT_SIZE, 2 * min(rated_counts)))
    try:
        size = int(requested)
    except (TypeError, ValueError):
        size = DEFAULT_SIZE
    return max(1, min(size, limit)), limit


def firstGuessIndex(entries):
    return next((i for i, e in enumerate(entries) if e["status"] == "predicted" and e["chance"] < GUESS_THRESHOLD), None)


def youtubeLinks(entries):
    ids = [e["id"] for e in entries]
    return [f"https://www.youtube.com/watch_videos?video_ids={','.join(ids[i:i + YOUTUBE_LINK_LIMIT])}"
            for i in range(0, len(ids), YOUTUBE_LINK_LIMIT)]
