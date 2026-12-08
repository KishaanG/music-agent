import os
import json

__all__ = [
    "getJSONFileFullPathname",
    "getIDFromFilename",
    "getFilenames",
    "playlistAlreadyAnalyzed",
    "getAudioFolderPathname"
]

RESULTS_FOLDER = "./results"
TEMPORARY_AUDIO_FOLDER = "./audio_files"
FEATURE_DATA_FOLDER = "./feature_data"
LABELS_FOLDER = "./labels"
PROFILES_FOLDER = "./profiles"

FEATURE_PREFIX = "playlist_features_"
RESULT_PREFIX = "comparison_results_"

JSON_EXTENSION = ".json"

def createFolders():
    for path in [RESULTS_FOLDER, TEMPORARY_AUDIO_FOLDER, FEATURE_DATA_FOLDER, LABELS_FOLDER, PROFILES_FOLDER]:
        os.makedirs(path, exist_ok=True)

def getJSONFileFullPathname(id):
    return os.path.join(FEATURE_DATA_FOLDER, f"{FEATURE_PREFIX}{id}{JSON_EXTENSION}")

def getIDFromFilename(filename):
    return filename.removeprefix(FEATURE_PREFIX).removesuffix(JSON_EXTENSION)

def getFilenames():
    return [ getIDFromFilename(f) for f in os.listdir(FEATURE_DATA_FOLDER) if os.path.isfile(os.path.join(FEATURE_DATA_FOLDER, f)) and f.startswith(FEATURE_PREFIX) ]

def playlistDisplayName(playlist_id):
    try:
        data = getFeatureData(playlist_id)["playlist_data"]
    except (OSError, ValueError, KeyError):
        return playlist_id
    title, owner = data.get("playlist_title") or playlist_id, data.get("owner_name")
    return f"{title} ({owner})" if owner and owner != title else title

def getPlaylistNames():
    return { playlist_id: playlistDisplayName(playlist_id) for playlist_id in getFilenames() }

def playlistAlreadyAnalyzed(id):
    return os.path.isfile(getJSONFileFullPathname(id))

def getAudioFolderPathname():
    return TEMPORARY_AUDIO_FOLDER

def getFeatureData(playlist_id):
    with open(getJSONFileFullPathname(playlist_id), "r", encoding="utf-8") as file:
        return json.load(file)

def uploadResults(results, comp_id):
    pathname = os.path.join(RESULTS_FOLDER, f"{RESULT_PREFIX}{comp_id}{JSON_EXTENSION}")
    with open(pathname, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

def getCookies():
    path = os.getenv("COOKIES_LOCATION")
    if not path or not os.path.isfile(path):  # unset or a missing file means no cookies
        return None
    return path
