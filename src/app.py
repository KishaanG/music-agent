from flask import Flask, render_template, request, redirect, url_for, jsonify

import youtube_features as yf
from extract_features import SongFeature, isTooLong, formatDuration, MAX_SONG_SECONDS
from file_reading import playlistAlreadyAnalyzed, getFilenames, createFolders
from song_rating import Comparison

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