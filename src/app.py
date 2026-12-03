import logging
import os

from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file, abort

import youtube_features as yf
from extract_features import SongFeature, isTooLong, formatDuration, MAX_SONG_SECONDS
from file_reading import playlistAlreadyAnalyzed, getFilenames, createFolders, getFeatureData
from song_rating import Comparison
import labeling

app = Flask(__name__)

YOUTUBE_URL_PREFIX = "https://www.youtube.com/playlist?list="

createFolders()

def renderIndex(**kwargs):
    return render_template("index.html", files=list(enumerate(getFilenames())), **kwargs)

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

def getComparisonFromPlaylistIDs(p1, p2):
    comp_id = Comparison.getID(p1, p2)
    if comp_id not in comparisons:
        comp = Comparison(p1, p2)
        comparisons[comp_id] = comp
    return comp_id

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
        return redirect(url_for("compare", comp_id=getComparisonFromPlaylistIDs(playlists[0], playlists[1])))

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

@app.route("/compare/<comp_id>", methods=["GET"])
def compare(comp_id):
    if comp_id not in comparisons:
        return renderIndex(error="Comparison not found. Please select two playlists.")
    comp = comparisons[comp_id]
    return render_template("compare.html", comp=comp)

@app.route("/compare/<comp_id>/rate", methods=["POST"])
def rate(comp_id):
    comp = comparisons.get(comp_id)
    if comp is None:
        return renderIndex(error="Comparison not found. Please select two playlists.")
    like = request.form.get("like") == "true"
    try:
        comp.rate(like)
    except Exception as e:
        renderIndex(error=e)
    return redirect(url_for("compare", comp_id=comp_id))

@app.route("/results/<comp_id>", methods=["GET"])
def results(comp_id):
    if comp_id not in comparisons:
        return renderIndex(error="Comparison not found. Please select two playlists.")
    comp = comparisons[comp_id]
    data = comp.getResults()
    comp.exportResults()
    return render_template("results.html", playlist_data=data["playlist_data"], results=enumerate(data["results"]))
def renderLabelStart(error=None, status=200):
    return render_template("label_start.html", files=getFilenames(), error=error), status

def labelStartError(person, own, pool):
    if not labeling.isValidPersonName(person):
        return "Use a name with only letters, numbers, - or _ (up to 40 characters)."
    available = getFilenames()
    if own not in available or pool not in available:
        return "Pick playlists from the list: one of these is not analyzed yet."
    if own == pool:
        return "Pick two different playlists: your own and the one to rate."
    existing = labeling.readLabels(person)
    if existing and (existing["own_playlist"], existing["pool_playlist"]) != (own, pool):
        return f"{person} is already labeling {existing['pool_playlist']}. Use another name for different playlists."
    return None

AUDIO_MIMETYPES = { ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".webm": "audio/webm", ".opus": "audio/ogg", ".ogg": "audio/ogg", ".mp3": "audio/mpeg" }
MISSING_PLAYLIST_ERROR = "A playlist in this session is missing. Analyze it again first."

def labelState(person):
    labels = labeling.readLabels(person) if labeling.isValidPersonName(person) else None
    if labels is None:
        return None
    own = getFeatureData(labels["own_playlist"])["song_data"]
    pool = getFeatureData(labels["pool_playlist"])["song_data"]
    return labels, pool, labeling.ratingQueue(person, labels["pool_playlist"], pool, own)

# Returns (state, None) for a valid session, or (None, error page) when it can't be opened
def openLabelSession(person):
    try:
        state = labelState(person)
    except FileNotFoundError:
        return None, renderLabelStart(MISSING_PLAYLIST_ERROR, 404)
    if state is None:
        return None, renderLabelStart(f"No labeling session called {person}. Start one below.", 404)
    return state, None

def describeSnippet(person, song_id, song):
    start, end = labeling.snippetWindow(song.get("duration_seconds"))
    return {
        "id": song_id,
        "title": song.get("title"),
        "artist": song.get("artist"),
        "audio_url": f"{url_for('labelAudio', person=person, video_id=song_id)}#t={start},{end}",
        "youtube_url": f"https://www.youtube.com/watch?v={song_id}&t={start}s",
    }

def prefetchIfValid(video_id):
    if labeling.isValidVideoId(video_id):
        labeling.prefetchSnippet(video_id)

# What the rating page shows next; also starts downloading this song and the one after it
def labelSnapshot(person, labels, pool, queue):
    song_id = labeling.nextSong(queue, labels["ratings"])
    if song_id:
        prefetchIfValid(song_id)
        prefetchIfValid(labeling.nextSong(queue, { **labels["ratings"], song_id: True }))
    return {
        "song": describeSnippet(person, song_id, pool[song_id]) if song_id else None,
        "rated": sum(1 for id in queue if id in labels["ratings"]),
        "total": len(queue),
    }

def saveRating(labels, song_id, like):
    if song_id not in labels["ratings"]:
        labels = labeling.withRating(labels, song_id, like)
        labeling.writeLabels(labels)
    if labeling.isValidVideoId(song_id):
        labeling.removeSnippet(song_id)
    return labels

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
    if labeling.readLabels(person) is None:
        labeling.writeLabels(labeling.newLabels(person, own, pool))
    return redirect(url_for("labelSongs", person=person))

@app.route("/label/<person>", methods=["GET"])
def labelSongs(person):
    state, error_page = openLabelSession(person)
    if error_page:
        return error_page
    return render_template("label.html", person=person, **labelSnapshot(person, *state))

@app.route("/label/<person>", methods=["POST"])
def labelSongsPOST(person):
    state, error_page = openLabelSession(person)
    if error_page:
        return error_page
    labels, _, queue = state
    song_id, like = request.form.get("song_id"), request.form.get("like")
    if song_id not in queue or like not in ("true", "false"):
        return "Unknown song or rating.", 400
    saveRating(labels, song_id, like == "true")
    return redirect(url_for("labelSongs", person=person))

@app.route("/label/<person>/rate", methods=["POST"])
def labelRate(person):
    state, error_page = openLabelSession(person)
    if error_page:
        return jsonify({ "error": "No labeling session." }), 404
    labels, pool, queue = state
    body = request.get_json(silent=True) or {}
    song_id, like = body.get("song_id"), body.get("like")
    if song_id not in queue or not isinstance(like, bool):
        return jsonify({ "error": "Unknown song or rating." }), 400
    labels = saveRating(labels, song_id, like)
    return jsonify(labelSnapshot(person, labels, pool, queue))

@app.route("/label/<person>/audio/<video_id>", methods=["GET"])
def labelAudio(person, video_id):
    state, _ = openLabelSession(person)
    if state is None or video_id not in state[2] or not labeling.isValidVideoId(video_id):
        abort(404)
    try:
        path = labeling.ensureSnippet(video_id)
    except Exception as error:
        logging.getLogger(__name__).warning("Snippet download failed for %s: %s", video_id, error)
        return "Could not download this song's audio.", 502
    mimetype = AUDIO_MIMETYPES.get(os.path.splitext(path)[1].lower(), "application/octet-stream")
    return send_file(os.path.abspath(path), mimetype=mimetype, conditional=True)
