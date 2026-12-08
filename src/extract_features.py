import os
import sys
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from yt_dlp import YoutubeDL
from yt_dlp.postprocessor.common import PostProcessor

import youtube_features as yf
from audio_features import AudioFeatures

from file_reading import getJSONFileFullPathname, getAudioFolderPathname, getCookies

__all__ = [ "SongFeature", "MAX_SONG_SECONDS", "isTooLong", "keepConfirmedSongs", "formatDuration" ]

FFMPEG_LOCATION = os.getenv("FFMPEG_LOCATION")
MAX_WORKERS = max(1, (os.cpu_count() // 4))
MAX_SONG_SECONDS = 10 * 60  # longer videos may be mixes, and they use a lot of memory to analyze
COOKIES_LOCATION = getCookies()
    
# Unknown or 0 length (e.g. a livestream) also counts as too long, so the user gets asked
def isTooLong(song):
    seconds = song.get("duration_seconds")
    return not seconds or seconds > MAX_SONG_SECONDS

def keepConfirmedSongs(song_data, keep_long_ids):
    keep = set(keep_long_ids)
    kept = { id: song for id, song in song_data.items() if not isTooLong(song) or id in keep }
    dropped = [ id for id in song_data if id not in kept ]
    return kept, dropped

def formatDuration(seconds):
    if not seconds:
        return "unknown"
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"

# Post Processor for YouTube Downloading: run() will happen after each video to get Audio Features
class GetAudioFeaturesPP(PostProcessor):
    def __init__(self, results, id, downloader=None):
        super().__init__(downloader)
        self.results = results
        self.id = id

    def run(self, info):
        filepath = info.get('filepath')
        if filepath is None:
            return [], info

        self.to_screen(f'Getting Audio Features for "{self.results["song_data"][self.id]["title"]} ({self.id})"')
        af = AudioFeatures(filepath)
        self.results["song_data"][self.id].update(af.getFeatures())
        self.results["song_data"][self.id]["features_found"] = True
        self.to_screen(f'Extracted Audio Features for "{self.results["song_data"][self.id]["title"]} ({self.id})"')
        del af
        
        return [], info # return list_of_files_to_delete, info_dict

class SongFeature():
    def __init__(self, playlist_url, keep_long_ids=(), metadata=None, on_progress=None):
        results, self._playlist_id = metadata or yf.extractPlaylistFeatures(playlist=playlist_url)
        song_data, self.dropped = keepConfirmedSongs(results["song_data"], keep_long_ids)
        self._results = { **results, "song_data": song_data }
        self._progress = {
            "total": len(self._results["song_data"]),
            "completed": 0,
            "errors": 0,
            "percentage": 0.0
        }
        self.errors = {}
        self._on_progress = on_progress

        self._reportProgress()
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as tpe:
            futures = { 
                tpe.submit(
                    self._download, 
                    v["url"], 
                    k
                ): k for k,v in self._results["song_data"].items()
            }
            for f in as_completed(futures):
                item = futures[f]
                try:
                    f.result()
                    self._progress["completed"] += 1
                except Exception as e:
                    print(f"ERROR for {item}: {e!r}")
                    self.errors[item] = e
                    self._progress["errors"] += 1
                    self._results["song_data"].pop(item, None)
                finally:
                    total = self._progress["total"]
                    progress = self._progress["completed"] + self._progress["errors"]
                    self._progress["percentage"] = (progress / total * 100)
                    self._reportProgress()

    def _reportProgress(self):
        p = self._progress
        print(f"[SongFeature] Progress ({p["percentage"]:.2f}%): completed ({p["completed"]}) + errors ({p["errors"]}) out of ({p["total"]})")
        if self._on_progress is not None:
            self._on_progress(dict(p))

    def getFeatures(self):
        return self._results

    def getPlaylistId(self):
        return self._playlist_id

    def exportFeaturesToJSON(self):
        with open(getJSONFileFullPathname(self._playlist_id), "w", encoding="utf-8") as file:
            json.dump(self._results, file, indent=2, ensure_ascii=False)        

    def postCheckDelete(self, id):
        folderpath = getAudioFolderPathname()
        for filename in os.listdir(folderpath):
            if not filename.startswith(id):
                continue
            filepath = os.path.join(folderpath, filename)
            os.remove(filepath)

    def _download(self, url, id):
        if self._results["song_data"][id].get("features_found"):
            return
        opts = {
            "format": "bestaudio/best",
            "outtmpl": f"{getAudioFolderPathname()}/%(id)s.%(ext)s",
            "ffmpeg_location": FFMPEG_LOCATION,
            "keepvideo": False,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav"
            }]
        }
        if COOKIES_LOCATION is not None:
            opts["cookies"] = COOKIES_LOCATION
        with YoutubeDL(opts) as ydl:
            ydl.add_post_processor(GetAudioFeaturesPP(results=self._results, id=id), when='after_move')
            ydl.download(url)

        self.postCheckDelete(id)

def main():
    sf = SongFeature(playlist_url=sys.argv[1])  # the CLI can't ask, so every long song is dropped
    sf.exportFeaturesToJSON()
    print(f"Skipped {len(sf.dropped)} videos over {MAX_SONG_SECONDS // 60} minutes or of unknown length: {sf.dropped}")
    print(sf.errors)

if __name__ == "__main__":
    main()  