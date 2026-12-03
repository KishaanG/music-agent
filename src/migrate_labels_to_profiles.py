import json
import os
import sys
from datetime import datetime, timezone

import profiles

REQUIRED_KEYS = ("own_playlist", "pool_playlist", "ratings")


def _readLabelFile(path):
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except OSError as error:
        raise ValueError(f"Cannot read label file {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Label file {path} is not valid JSON: {error}") from error
    if not isinstance(data, dict) or any(key not in data for key in REQUIRED_KEYS):
        raise ValueError(f"Label file {path} must contain {', '.join(REQUIRED_KEYS)}")
    if not isinstance(data["ratings"], dict):
        raise ValueError(f"Label file {path} has a ratings value that is not an object")
    return data


def _modifiedAt(path):
    return datetime.fromtimestamp(os.path.getmtime(path), timezone.utc).isoformat()


def _withLabelFile(profile, path):
    data = _readLabelFile(path)
    rated_at = _modifiedAt(path)
    for song_id, like in data["ratings"].items():
        profile = profiles.withRating(profile, song_id, like, data["pool_playlist"], "label", rated_at)
    return profiles.withLabelSession(profile, data["pool_playlist"], data["own_playlist"])


def migrate(name, label_paths):
    profile = profiles.readProfile(name) or profiles.newProfile(name)
    for path in label_paths:
        profile = _withLabelFile(profile, path)
    profiles.writeProfile(profile)
    return profile


def _countLabelRatings(label_paths):
    return sum(len(_readLabelFile(path)["ratings"]) for path in label_paths)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print("Usage: python migrate_labels_to_profiles.py <name> <label file>...")
        return 1
    name, label_paths = args[0], args[1:]
    try:
        before = len((profiles.readProfile(name) or profiles.newProfile(name))["ratings"])
        total = _countLabelRatings(label_paths)
        profile = migrate(name, label_paths)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    added = len(profile["ratings"]) - before
    print(f"Added {added} ratings, skipped {total - added} already present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
