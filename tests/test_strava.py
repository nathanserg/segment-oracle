import json
import time

import pytest

import strava


class Reply:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.ok = body, status, status < 400

    def json(self):
        return self.body


SEGMENT = {
    "name": "Hill",
    "activity_type": "Run",
    "distance": 1000.0,
    "average_grade": 5.0,
    "total_elevation_gain": 60,
    "athlete_segment_stats": {"pr_elapsed_time": 300, "pr_date": "2026-05-01"},
}


@pytest.fixture
def api(monkeypatch, tmp_path):
    """Fake Strava. Returns {url suffix: reply} and the list of calls."""
    monkeypatch.setenv("STRAVA_CLIENT_ID", "1")
    monkeypatch.setenv("STRAVA_CLIENT_SECRET", "test")
    monkeypatch.setattr(strava, "TOKEN_FILE", tmp_path / "token.json")
    write_token(time.time() + 9999)
    replies, calls = {}, []

    def send(method, url, **kwargs):
        calls.append((url, kwargs))
        return next(r for suffix, r in replies.items() if url.endswith(suffix))

    monkeypatch.setattr(strava, "_send", send)
    return replies, calls


def write_token(expires_at):
    strava.TOKEN_FILE.write_text(
        json.dumps({"access_token": "old", "refresh_token": "r1", "expires_at": expires_at})
    )


@pytest.mark.parametrize(
    "text",
    ["https://www.strava.com/segments/229781", "strava.com/segments/229781?filter=overall",
     "https://www.strava.com/fr/segments/229781", " 229781 "],
)
def test_segment_links(text):
    assert strava.parse_segment_id(text) == 229781


@pytest.mark.parametrize("text", ["", "https://www.strava.com/activities/123", "hello"])
def test_other_links_are_rejected(text):
    with pytest.raises(strava.StravaError):
        strava.parse_segment_id(text)


@pytest.mark.parametrize("as_list", [True, False])
def test_segment_with_either_stream_shape(api, as_list):
    streams = [{"type": "distance", "data": [0, 1000]}, {"type": "altitude", "data": [0, 50]}]
    api[0]["/segments/5/streams"] = Reply(streams if as_list else {s["type"]: s for s in streams})
    api[0]["/segments/5"] = Reply(SEGMENT)
    segment = strava.get_segment(5)
    assert segment["profile"] == ([0, 1000], [0, 50])
    assert (segment["gain"], segment["loss"]) == (60, 10)
    assert segment["pr_seconds"] == 300
    assert segment["crowns"] == {}


def test_segment_without_profile_or_pr(api):
    api[0]["/segments/5/streams"] = Reply({}, 404)
    api[0]["/segments/5"] = Reply({**SEGMENT, "athlete_segment_stats": None})
    segment = strava.get_segment(5)
    assert segment["profile"] is None and segment["pr_seconds"] is None


def test_expired_token_is_refreshed_and_saved(api):
    write_token(time.time() - 1)
    api[0]["/oauth/token"] = Reply({"access_token": "new", "refresh_token": "r2", "expires_at": 9e9})
    api[0]["/segments/starred"] = Reply(
        [{"id": 1, "name": "A", "activity_type": "Run"}, {"id": 2, "name": "B", "activity_type": "Ride"}]
    )
    assert strava.get_starred() == {1: "A"}
    assert api[1][-1][1]["headers"] == {"Authorization": "Bearer new"}
    assert json.loads(strava.TOKEN_FILE.read_text())["refresh_token"] == "r2"


def test_rate_limit_message(api):
    api[0]["/segments/5"] = Reply({}, 429)
    with pytest.raises(strava.StravaError, match="15 minutes"):
        strava.get_segment(5)


def test_runs_are_filtered_and_paged(api, monkeypatch):
    def run(i, date, sport="Run", achievements=1):
        return {"id": i, "start_date_local": f"{date}T08:00:00Z", "sport_type": sport,
                "achievement_count": achievements}

    pages = {
        1: [run(1, "2026-01-01"), run(2, "2026-02-01", "Ride"), run(3, "2026-03-01", achievements=0)],
        2: [run(4, "2026-04-01", "TrailRun")],
    }
    monkeypatch.setattr(strava, "_get", lambda path, **params: pages.get(params["page"], []))
    assert strava.get_runs_with_achievements(0) == [
        {"id": 4, "date": "2026-04-01", "trail": True},
        {"id": 1, "date": "2026-01-01", "trail": False},
    ]


def test_only_top10_efforts_are_kept(api):
    segment = {"id": 7, "name": "Hill", "distance": 900.0, "average_grade": 4.0}
    api[0]["/activities/1"] = Reply(
        {"segment_efforts": [{"segment": segment, "kom_rank": 3},
                             {"segment": {**segment, "id": 8}, "kom_rank": None}]}
    )
    found = strava.get_top10s({"id": 1, "date": "2026-01-01", "trail": True})
    assert [(f["segment_id"], f["rank"], f["trail"]) for f in found] == [(7, 3, True)]


def test_activity_permission_survives_a_refresh(api):
    assert not strava.can_read_activities()  # signed in before this was asked for
    api[0]["/oauth/token"] = Reply({"access_token": "a", "refresh_token": "r", "expires_at": 1})
    strava.finish_sign_in("code", "read,read_all,activity:read")
    strava._access_token()
    assert strava.can_read_activities()
