Michael Fong (101300972) Kishaan Gidda (101333585)
# Music Recommendation Model

Two people each upload a YouTube playlist, then the app learns what each person likes after rating a few songs. It uses that to build a combined playlist that both of them should enjoy.

## Requirements
- Python 3.12 or newer
- For the .env file, more information below in the Setup section:
  - [ffmpeg](https://ffmpeg.org/) (Windows: `winget install ffmpeg`, then `where ffmpeg` to find its path)
  - A [YouTube Data API v3 key](https://console.cloud.google.com/apis/library/youtube.googleapis.com) from Google Cloud
  - *Optional*: If you download too many songs, YouTube will rate limit your account unless you provide cookies from a YouTube account. [YT-DLP](https://github.com/yt-dlp/yt-dlp/wiki/FAQ) has instructions on getting your Cookies file.

## Setup
```
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and fill in:
- `YT_API_KEY`: your YouTube Data API v3 key
- `FFMPEG_LOCATION`: the folder ffmpeg is in (can be left empty if ffmpeg is on your PATH)
- `COOKIES_LOCATION`: the filepath to your cookies txt file (only needed if rate-limited)

## Run
Run everything from inside `src/`, because the app reads and writes its data folders relative to where it starts:
```
cd src
flask --app app run --no-reload --port 5000
```
Then open http://localhost:5000 in your browser (use localhost, not 127.0.0.1: YouTube won't play the song snippets on an IP address).

## Using the app
1. **Upload playlists.** On the home page, paste a **public** or **unlisted** YouTube playlist URL. The app downloads each song, extracts its audio and YouTube features, and lists the playlist on the home page. This takes a few minutes per playlist.
2. **Compare.** Select two analyzed playlists, click Compare, and enter a name for each person. You take turns rating songs from the other person's playlist with the 3 buttons. Each person needs 30 ratings to unlock the results.
3. **Results.** The combined playlist lists songs you both own first, then songs the other person rated as a like, then the model's best guesses with their predicted chance. "Best for both" picks the most likely songs from either playlist, and "Half and half" takes the same number from each. "Open on YouTube" plays it as a playlist.
4. **Label (optional).** The Label page lets one person rate songs from any analyzed playlist to build up their profile. Ratings are saved to a profile under the person's name and are reused in every later comparison.

If you do not use YouTube, you can convert your playlist from other music platforms using https://www.tunemymusic.com/

*Note that not all songs converted using this website will be valid videos. It may substitute your music videos with unreleased or unrelated videos. In order to get accurate data from your playlist, you should remove/replace those videos.*

*Videos longer than 10 minutes must be confirmed before analyzing. These videos take a lot of memory in order to download and analyze.*

## Data
Analyzed playlists are saved in `src/feature_data/` and ratings in `src/profiles/`. These are ignored by git, except for the playlists and profiles the report's evaluation uses (listed in `.gitignore`), so the evaluation commands below work on a fresh clone.

## How the model works
- **Features:** audio features from Librosa (main frequency, volume) and pyloudnorm (loudness), as well as YouTube data (view count, release year, genre tags).
- **Model:** Bayesian logistic regression per person. It gives every song a chance of being liked and how uncertain that chance is.
- **Prior:** before any ratings, the model leans toward songs that look like the person's own playlist.
- **Artist score:** how often the person liked other songs by the same artist.
- **Choosing songs to rate:** It uses Thompson sampling, so the app draws one guess of the person's taste from the model and asks about the song that guess likes most.

## Evaluation
```
python k_fold.py <profile name> [<profile name> ...]
```
Runs 5-fold cross-validation, repeated 10 times, on each profile's ratings with the same model the app uses, including the prior that leans toward the person's own playlist (the one they rated against on the Label page; if there is none on record, the prior is flat). The app compares the own playlist with the playlist being rated, while k-fold compares it with all of the person's rated songs, so the prior leans a little differently. It prints recall and precision (predicting a like when the chance is 50% or more), log loss, and the within-playlist AUC with a shuffled-label check that the model beats chance.

Add `--full-pools` to use only the playlists each person rated in full (`FULL_POOLS` in `k_fold.py`).

The blind test, also run from inside `src/`:
```
python -m analysis.blind_test score analysis/blind_test_kishaan.json kishaan-hitrate
python -m analysis.blind_test score analysis/blind_test_michael.json michael-hitrate
```
`pick` chose the 30 songs in these records. Its random half can't be redrawn exactly, so the records are what the tests used.

## View Profile
```
python profiles.py <profile name> [<profile name> ...]
```
This will print the songs by title that the user has liked, labeled love, ok or like, as well as show the genres that the liked songs belong to.
