# segment-oracle
Web app to predict your time on strava segments

## Setup
1. Copy `.env.example` to `.env` and fill in the client ID and secret from https://www.strava.com/settings/api. The callback domain there must be `localhost`.
2. Double-click `launch_oracle.bat`. The first launch installs what it needs.
3. In **Settings**, click **Connect Strava** and keep every box ticked.

## Use
1. **My references**: add segments you have run all-out, with the conditions on that day. **My top 10s** finds them in your past runs.
2. **Targets**: paste a segment link, with the conditions you expect.

Segments can also be typed in by hand, without Strava.

## How it predicts
- **Hills**: the elevation profile becomes a flat-equivalent distance, using the Minetti energy cost curve with a reduced downhill benefit.
- **Conditions**: trail, wet and technical each add a percentage, editable in Settings. The defaults are guesses.
- **Your level**: a fatigue curve is fitted to your references, starting from a standard exponent of 1.07.
- **Climbs and descents**: a climb is predicted mainly from climbs, a descent mainly from descents.

**My references** also shows an accuracy check: each reference is predicted from the others, and the ones that don't fit are flagged.

The maths is in `predictor.py`.

## Data
Your segment list is in `data/` and the Strava sign-in in `.strava_token.json`. Git ignores both. Strava details are kept in memory for a day at most and never saved to disk.

## Tests
```
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```
