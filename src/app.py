import logging
import os

from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file, abort

import youtube_features as yf
from extract_features import SongFeature, isTooLong, formatDuration, MAX_SONG_SECONDS
from file_reading import playlistAlreadyAnalyzed, getFilenames, createFolders, getFeatureData, getPlaylistNames
from song_rating import Comparison, SongRating
import labeling
import profiles
import combined_playlist

app = Flask(__name__)

YOUTUBE_URL_PREFIX = "https://www.youtube.com/playlist?list="

createFolders()

def renderIndex(**kwargs):
    return render_template("index.html", files=list(enumerate(getFilenames())), playlist_names=getPlaylistNames(), **kwargs)

# The long songs the user has to confirm, in the shape the confirmation card shows them
def describeLongSongs(song_data):
    return [
        {
            "id": id,
            "title": song.get("title"),
            "artist": song.get("artist"),
            "url": song.get("url"),
            "length": formatDuration(song.get("duration_seconds"))
        }
        for id, song in song_data.items() if isTooLong(song)
    ]

analysis_progress = {}

def progressReporter(playlist_id, title):
    def report(progress):
        analysis_progress[playlist_id] = { "playlist_id": playlist_id, "title": title, **progress }
    return report

def getComparisonFromPlaylistIDs(p1, p2, name1=None, name2=None):
    comp_id = Comparison.getID(p1, p2, name1, name2)
    if comp_id not in comparisons:
        comp = Comparison(p1, p2, name1, name2)
        comparisons[comp_id] = comp
    return comp_id

RATER_NAME_ERROR = "Use a name with only letters, numbers, - or _ (up to 40 characters)."
SAME_RATER_NAME_ERROR = "Use two different names."

def renderNameStep(playlists, names=None, error=None):
    name_step = []
    for i, playlist_id in enumerate(playlists):
        playlist_data = getFeatureData(playlist_id)["playlist_data"]
        suggested = names[i] if names else profiles.suggestName(playlist_data.get("owner_name"))
        name_step.append({ "playlist_id": playlist_id, "title": playlist_data.get("playlist_title"), "suggested": suggested })
    return renderIndex(name_step=name_step, error=error)

def raterNamesError(names):
    if not all(profiles.isValidName(name) for name in names):
        return RATER_NAME_ERROR
    if names[0].lower() == names[1].lower():
        return SAME_RATER_NAME_ERROR
    return None

@app.route("/", methods=["GET"])
def index():
    return renderIndex()

@app.route("/", methods=["POST"])
def indexPOST():
    def processURL(url):
        if not url.startswith(YOUTUBE_URL_PREFIX):
            return renderIndex(error="Invalid YouTube Playlist URL\n")
    
        id = url.removeprefix(YOUTUBE_URL_PREFIX).split("&")[0]
        if playlistAlreadyAnalyzed(id):
            return renderIndex(error=f"Playlist with id ({id}) has already been analyzed.")
        
        try:
            metadata = yf.extractPlaylistFeatures(playlist=url)  # cheap: YouTube API only, no audio
            long_songs = describeLongSongs(metadata[0]["song_data"])
            if long_songs and request.form.get("confirmed") != "true":
                return renderIndex(long_songs=long_songs, pending_url=url, max_minutes=MAX_SONG_SECONDS // 60)

            title = metadata[0]["playlist_data"].get("playlist_title")
            try:
                sf = SongFeature(url, keep_long_ids=request.form.getlist("keep"), metadata=metadata,
                                 on_progress=progressReporter(id, title))
                sf.exportFeaturesToJSON()
            finally:
                analysis_progress.pop(id, None)
            return renderIndex(complete=True, skipped=len(sf.dropped))
        except Exception as e:
            return renderIndex(error=e)

    def processPlaylists(playlists):
        if len(playlists) != 2:
            return renderIndex(error=f"You must choose exactly 2 playlists. You chose {len(playlists)}.")
        if not set(playlists) <= set(getFilenames()):
            return renderIndex(error="Pick playlists from the list: one of these is not analyzed yet.")
        if "name_0" not in request.form:
            return renderNameStep(playlists)
        names = [(request.form.get(f"name_{i}") or "").strip() for i in range(2)]
        error = raterNamesError(names)
        if error:
            return renderNameStep(playlists, names, error)
        return redirect(url_for("compare", comp_id=getComparisonFromPlaylistIDs(*playlists, *names)))

    url = request.form.get("url")
    if url is not None:
        return processURL(url.strip())
    selected = request.form.getlist("selected")
    if selected is not None:
        return processPlaylists(selected)
    return renderIndex(error="No playlist uploaded or selected.")

@app.route("/progress", methods=["GET"])
def progress():
    return jsonify({ "analyses": list(analysis_progress.values()) })

comparisons = {}

COMPARISON_NOT_FOUND = "Comparison not found. Please select two playlists."

def describeCompareSong(comp):
    song = comp.currentSongData()
    if song is None:
        return None
    song_id = comp.current()["song"]
    start, end = labeling.snippetWindow(song.get("duration_seconds"))
    return {
        "id": song_id,
        "title": song.get("title"),
        "artist": song.get("artist"),
        "audio_url": f"{url_for('compareAudio', comp_id=comp.id, video_id=song_id)}#t={start},{end}",
        "youtube_url": f"https://www.youtube.com/watch?v={song_id}&t={start}s",
    }

def compareSnapshot(comp):
    song = describeCompareSong(comp)
    if song:
        prefetchIfValid(song["id"])
    current = comp.current()
    display = comp.getDisplayData()
    return {
        "song": song,
        "rater": current["rater"] if current else None,
        "rater_name": display[current["rater"]]["rater_name"] if current else None,
        "progress": [entry["progress"] for entry in display],
        "done": comp.done(),
    }

def readCompareRating(body):
    if body is not None:
        return body.get("song_id"), body.get("like"), body.get("level")
    return (request.form.get("song_id"), *FORM_CHOICES.get(request.form.get("like"), (None, None)))

def compareRatingError(comp, song_id, like, level):
    if not isinstance(like, bool) or not isValidLevel(like, level):
        return "Like must be true or false, and a level must be love or ok on a like.", 400
    current = comp.current()
    if current is None or song_id != current["song"]:
        return "That song is no longer the one being rated.", 409
    return None

def compareFailure(wants_json, message, status):
    if wants_json:
        return jsonify({ "error": message }), status
    return message, status

@app.route("/compare/<comp_id>", methods=["GET"])
def compare(comp_id):
    comp = comparisons.get(comp_id)
    if comp is None:
        return renderIndex(error=COMPARISON_NOT_FOUND)
    return render_template("compare.html", comp=comp, song=compareSnapshot(comp)["song"])

@app.route("/compare/<comp_id>/rate", methods=["POST"])
def rate(comp_id):
    body = request.get_json(silent=True)
    wants_json = body is not None
    comp = comparisons.get(comp_id)
    if comp is None:
        return compareFailure(wants_json, COMPARISON_NOT_FOUND, 404)
    song_id, like, level = readCompareRating(body)
    error = compareRatingError(comp, song_id, like, level)
    if error:
        return compareFailure(wants_json, *error)
    try:
        comp.rate(like, level)
    except Exception:
        logging.getLogger(__name__).exception("Rating failed in comparison %s", comp_id)
        return compareFailure(wants_json, "Could not save that rating.", 500)
    if labeling.isValidVideoId(song_id):
        labeling.removeSnippet(song_id)
    if wants_json:
        return jsonify(compareSnapshot(comp))
    return redirect(url_for("compare", comp_id=comp_id))

@app.route("/compare/<comp_id>/audio/<video_id>", methods=["GET"])
def compareAudio(comp_id, video_id):
    comp = comparisons.get(comp_id)
    current = comp.current() if comp else None
    if current is None or video_id != current["song"] or not labeling.isValidVideoId(video_id):
        abort(404)
    return serveSnippet(video_id)

@app.route("/results/<comp_id>", methods=["GET"])
def results(comp_id):
    comp = comparisons.get(comp_id)
    if comp is None:
        return renderIndex(error=COMPARISON_NOT_FOUND)
    if not comp.done():
        return redirect(url_for("compare", comp_id=comp_id))
    ranked = combined_playlist.rankedSongs(*comp.playlistCandidates())
    display = comp.getDisplayData()
    size, limit = combined_playlist.chooseSize(request.args.get("size"), [d["progress"]["rated"] for d in display], len(ranked))
    mode = combined_playlist.chooseMode(request.args.get("mode"))
    songs = combined_playlist.pickPlaylist(ranked, size, mode)
    comp.exportResults()
    return render_template("results.html", comp=comp, songs=songs, size=size, limit=limit, mode=mode,
                           names=[d["rater_name"] for d in display], guess_from=combined_playlist.firstGuessIndex(songs),
                           links=combined_playlist.youtubeLinks(songs), default_size=combined_playlist.DEFAULT_SIZE)

def renderLabelStart(error=None, status=200):
    return render_template("label_start.html", files=getFilenames(), playlist_names=getPlaylistNames(), error=error), status

def labelStartError(person, own, pool):
    if not labeling.isValidPersonName(person):
        return "Use a name with only letters, numbers, - or _ (up to 40 characters)."
    available = getFilenames()
    if own not in available or pool not in available:
        return "Pick playlists from the list: one of these is not analyzed yet."
    if own == pool:
        return "Pick two different playlists: your own and the one to rate."
    return None

AUDIO_MIMETYPES = { ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".webm": "audio/webm", ".opus": "audio/ogg", ".ogg": "audio/ogg", ".mp3": "audio/mpeg" }
MISSING_PLAYLIST_ERROR = "A playlist in this session is missing. Analyze it again first."

def labelState(person, pool):
    profile = profiles.readProfile(person) if labeling.isValidPersonName(person) else None
    if profile is None or pool not in profile["label_sessions"]:
        return None
    own_fd = getFeatureData(profile["label_sessions"][pool])
    pool_fd = getFeatureData(pool)
    return profile, own_fd, pool_fd, labeling.labelCandidates(pool_fd["song_data"], own_fd["song_data"])

# Returns (state, None) for a valid session, or (None, error page) when it can't be opened
def openLabelSession(person, pool):
    try:
        state = labelState(person, pool)
    except FileNotFoundError:
        return None, renderLabelStart(MISSING_PLAYLIST_ERROR, 404)
    if state is None:
        return None, renderLabelStart(f"No labeling session for {person} on {pool}. Start one below.", 404)
    return state, None

def describeSnippet(person, pool, song_id, song):
    start, end = labeling.snippetWindow(song.get("duration_seconds"))
    return {
        "id": song_id,
        "title": song.get("title"),
        "artist": song.get("artist"),
        "audio_url": f"{url_for('labelAudio', person=person, pool=pool, video_id=song_id)}#t={start},{end}",
        "youtube_url": f"https://www.youtube.com/watch?v={song_id}&t={start}s",
    }

def prefetchIfValid(video_id):
    if labeling.isValidVideoId(video_id):
        labeling.prefetchSnippet(video_id)

def labelPick(person, pool, profile, own_fd, pool_fd):
    rng = labeling.labelRng(person, pool, len(profiles.ratedSongs(profile)))
    return SongRating(own_fd, pool_fd, person, rng).current()

# What the rating page shows next; also starts downloading this song
def labelSnapshot(person, pool, profile, own_fd, pool_fd, candidates):
    rated = profiles.ratedSongs(profile)
    song_id = labelPick(person, pool, profile, own_fd, pool_fd)
    if song_id:
        prefetchIfValid(song_id)
    return {
        "song": describeSnippet(person, pool, song_id, pool_fd["song_data"][song_id]) if song_id else None,
        "rated": sum(1 for id in candidates if id in rated),
        "total": len(candidates),
    }

FORM_CHOICES = { "true": (True, None), "false": (False, None), "love": (True, "love"), "ok": (True, "ok") }

def isValidLevel(like, level):
    return level is None or (like is True and level in profiles.LEVELS)

def saveRating(person, pool, song_id, like, level=None):
    profile = profiles.addRating(person, song_id, like, pool, "label", level=level)
    if labeling.isValidVideoId(song_id):
        labeling.removeSnippet(song_id)
    return profile

@app.route("/label", methods=["GET"])
def labelStart():
    return renderLabelStart()

@app.route("/label", methods=["POST"])
def labelStartPOST():
    person = (request.form.get("person") or "").strip()
    own, pool = request.form.get("own_playlist"), request.form.get("pool_playlist")
    error = labelStartError(person, own, pool)
    if error:
        return renderLabelStart(error, 400)
    profiles.addLabelSession(person, pool, own)
    return redirect(url_for("labelSongs", person=person, pool=pool))

@app.route("/label/<person>/<pool>", methods=["GET"])
def labelSongs(person, pool):
    state, error_page = openLabelSession(person, pool)
    if error_page:
        return error_page
    return render_template("label.html", person=person, pool=pool, **labelSnapshot(person, pool, *state))

@app.route("/label/<person>/<pool>", methods=["POST"])
def labelSongsPOST(person, pool):
    state, error_page = openLabelSession(person, pool)
    if error_page:
        return error_page
    *_, candidates = state
    song_id, choice = request.form.get("song_id"), FORM_CHOICES.get(request.form.get("like"))
    if song_id not in candidates or choice is None:
        return "Unknown song or rating.", 400
    saveRating(person, pool, song_id, *choice)
    return redirect(url_for("labelSongs", person=person, pool=pool))

@app.route("/label/<person>/<pool>/rate", methods=["POST"])
def labelRate(person, pool):
    state, error_page = openLabelSession(person, pool)
    if error_page:
        return jsonify({ "error": "No labeling session." }), 404
    _, own_fd, pool_fd, candidates = state
    body = request.get_json(silent=True) or {}
    song_id, like, level = body.get("song_id"), body.get("like"), body.get("level")
    if song_id not in candidates or not isinstance(like, bool) or not isValidLevel(like, level):
        return jsonify({ "error": "Unknown song or rating." }), 400
    profile = saveRating(person, pool, song_id, like, level)
    return jsonify(labelSnapshot(person, pool, profile, own_fd, pool_fd, candidates))

@app.route("/label/<person>/<pool>/audio/<video_id>", methods=["GET"])
def labelAudio(person, pool, video_id):
    state, _ = openLabelSession(person, pool)
    if state is None or video_id not in state[-1] or not labeling.isValidVideoId(video_id):
        abort(404)
    return serveSnippet(video_id)

def serveSnippet(video_id):
    try:
        path = labeling.ensureSnippet(video_id)
    except Exception as error:
        logging.getLogger(__name__).warning("Snippet download failed for %s: %s", video_id, error)
        return "Could not download this song's audio.", 502
    mimetype = AUDIO_MIMETYPES.get(os.path.splitext(path)[1].lower(), "application/octet-stream")
    return send_file(os.path.abspath(path), mimetype=mimetype, conditional=True)
