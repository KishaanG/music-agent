Michael Fong (101300972) Kishaan Gidda (101333585)
# Music Recommendation Model

## Get Started
```
flask --app src/app run  # Open localhost:5000 on your web browser
```
## Upload Playlists
On the home page, upload your **public** or **unlisted** playlists by URL. It will be analyzed for YouTube video and Audio features and be listed on the home page.

If you do not use YouTube, you can convert your playlist from other music distribution platforms using 
(https://www.tunemymusic.com/).

*Note that not all songs converted using this website will be valid videos. It may substitute your music videos with unreleased or unrelated videos. In order to get accurate data from your playlist, you should remove/replace those videos.*

*Videos longer than 10 minutes must be confirmed before analyzing. These videos take a lot of memory in order to download and analyze.*
