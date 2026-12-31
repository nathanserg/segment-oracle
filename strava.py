"""Small Strava client: sign-in, segment details and elevation profile."""

import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlencode

import requests

# Strava has announced a new API address for 2027. Change it here when it is live.
API_URL = "https://www.strava.com/api/v3"
AUTH_URL = "https://www.strava.com/oauth/authorize"
TOKEN_URL = "https://www.strava.com/oauth/token"
# read_all is needed to see your own PR, activity:read to find your top 10s
SCOPE = "read,read_all,activity:read"
TOKEN_FILE = Path(__file__).parent / ".strava_token.json"
TIMEOUT = 15


class StravaError(Exception):
    """An error with a message that can be shown to the user."""


def parse_segment_id(text):
    text = text.strip()
    match = re.search(r"strava\.com/(?:[a-z-]+/)?segments/(\d+)", text)
    if match:
        return int(match.group(1))
    if text.isascii() and text.isdigit():
        return int(text)
    raise StravaError(
        "This is not a segment link. It should look like https://www.strava.com/segments/229781"
    )


# --- Sign-in ---
def credentials():
    client_id = os.getenv("STRAVA_CLIENT_ID", "").strip()
    secret = os.getenv("STRAVA_CLIENT_SECRET", "").strip()
    return (client_id, secret) if client_id and secret else None


def is_connected():
    return credentials() is not None and TOKEN_FILE.exists()


def authorize_url(redirect_uri, state):
    client_id, _ = credentials()
    return f"{AUTH_URL}?" + urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "approval_prompt": "auto",
            "scope": SCOPE,
            "state": state,
        }
    )


def _request_token(scope, **params):
    if credentials() is None:
        raise StravaError("Add your Strava client ID and secret to .env first.")
    client_id, secret = credentials()
    response = _send(
        "POST", TOKEN_URL, data={"client_id": client_id, "client_secret": secret, **params}
    )
    if response.status_code in (400, 401):
        raise StravaError("Strava refused the sign-in. Check .env, then connect again.")
    if not response.ok:
        raise StravaError(f"Strava sign-in failed (error {response.status_code}).")
    body = response.json()
    token = {k: body[k] for k in ("access_token", "refresh_token", "expires_at")}
    token["scope"] = scope
    # Refresh tokens are single use, so never leave a half-written file behind.
    temporary = TOKEN_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(token), encoding="utf-8")
    temporary.replace(TOKEN_FILE)
    return token


def finish_sign_in(code, scope):
    """scope is what you accepted on Strava's page, which can be less than SCOPE."""
    _request_token(scope, grant_type="authorization_code", code=code)


def can_read_activities():
    try:
        scope = _read_token().get("scope", "")
    except StravaError:
        return False
    return "activity:read" in scope.split(",")


def disconnect():
    TOKEN_FILE.unlink(missing_ok=True)


def _read_token():
    try:
        return json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        raise StravaError("Connect to Strava first.") from None


def _access_token():
    token = _read_token()
    if token["expires_at"] < time.time() + 300:
        token = _request_token(
            token.get("scope", ""),
            grant_type="refresh_token",
            refresh_token=token["refresh_token"],
        )
    return token["access_token"]


# --- Requests ---
def _send(method, url, **kwargs):
    try:
        return requests.request(method, url, timeout=TIMEOUT, **kwargs)
    except requests.RequestException:
        raise StravaError("Could not reach Strava. Check your internet connection.") from None


def _get(path, **params):
    headers = {"Authorization": f"Bearer {_access_token()}"}
    response = _send("GET", f"{API_URL}{path}", headers=headers, params=params)
    if response.ok:
        return response.json()
    messages = {
        401: "Strava rejected the connection. Disconnect and connect again.",
        402: "Strava says this needs a paid subscription.",
        403: "Strava does not allow access to this data.",
        404: "Strava cannot find this. It may be private or deleted.",
        429: "Strava's request limit is reached. Try again in 15 minutes.",
    }
    raise StravaError(
        messages.get(response.status_code, f"Strava returned error {response.status_code}.")
    )


def _profile(segment_id):
    """(distances, altitudes), or None when Strava has no profile."""
    streams = _get(
        f"/segments/{segment_id}/streams", keys="distance,altitude", key_by_type="true"
    )
    # The docs describe an object keyed by type but show a list. Accept both.
    if isinstance(streams, list):
        streams = {s["type"]: s for s in streams}
    try:
        return streams["distance"]["data"], streams["altitude"]["data"]
    except KeyError:
        return None


def get_segment(segment_id):
    raw = _get(f"/segments/{segment_id}")
    try:
        profile = _profile(segment_id)
    except StravaError:
        profile = None  # the totals below are enough for an estimate
    distance = raw["distance"]
    net = raw.get("average_grade", 0) / 100 * distance
    gain = max(raw.get("total_elevation_gain") or 0, net, 0)
    stats = raw.get("athlete_segment_stats") or {}
    return {
        "name": raw["name"],
        "activity_type": raw.get("activity_type", ""),
        "distance": distance,
        "gain": gain,
        "loss": gain - net,
        "profile": profile,
        "pr_seconds": stats.get("pr_elapsed_time"),
        "pr_date": stats.get("pr_date"),
        # Not in Strava's documentation, so it may be missing.
        "crowns": {k: v for k, v in (raw.get("xoms") or {}).items() if k in ("kom", "qom") and v},
    }


def get_starred():
    """Starred running segments as {id: name}."""
    found = _get("/segments/starred", per_page=200)
    return {s["id"]: s["name"] for s in found if s.get("activity_type") == "Run"}


def get_runs_with_achievements(after):
    """Runs since this epoch time that earned something, newest first."""
    runs, page = [], 1
    while batch := _get("/athlete/activities", after=int(after), per_page=100, page=page):
        runs += [
            {
                "id": a["id"],
                "date": a["start_date_local"][:10],
                "trail": a.get("sport_type") == "TrailRun",
            }
            for a in batch
            if a.get("sport_type") in ("Run", "TrailRun") and a.get("achievement_count")
        ]
        page += 1
    return sorted(runs, key=lambda r: r["date"], reverse=True)


def get_top10s(run):
    """Segments of this run where you ranked in the top 10 when you uploaded it."""
    activity = _get(f"/activities/{run['id']}", include_all_efforts="true")
    return [
        {
            "segment_id": e["segment"]["id"],
            "name": e["segment"]["name"],
            "distance": e["segment"]["distance"],
            "grade": e["segment"].get("average_grade", 0),
            "rank": e["kom_rank"],
            "date": run["date"],
            "trail": run["trail"],
        }
        for e in activity.get("segment_efforts") or []
        if e.get("kom_rank")
    ]
