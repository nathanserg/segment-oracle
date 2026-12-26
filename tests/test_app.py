import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import storage
import strava

FAKE = {
    "name": "Fake hill", "activity_type": "Run", "distance": 1000.0, "gain": 0, "loss": 0,
    "profile": None, "pr_seconds": 240, "pr_date": None, "crowns": {"kom": "5:00"},
}


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DATA_FILE", tmp_path / "data" / "segments.json")
    monkeypatch.setattr(strava, "TOKEN_FILE", tmp_path / "token.json")
    monkeypatch.setenv("STRAVA_CLIENT_ID", "1")
    monkeypatch.setenv("STRAVA_CLIENT_SECRET", "test")
    monkeypatch.setattr(strava, "get_segment", lambda i: dict(FAKE))
    return AppTest.from_file("../app.py", default_timeout=30)


def press(app, label, index=0):
    [b for b in app.button if b.label == label][index].click()
    app.run()
    assert not app.exception


def test_empty_app_and_connect_link(app):
    app.run()
    assert not app.exception
    assert "My references" in app.info[0].value


def test_strava_reference_then_target(app):
    app.run()
    links = [t for t in app.text_input if t.label == "Segment link"]
    links[1].set_value("https://www.strava.com/segments/11")
    press(app, "Add", 1)
    [t for t in app.text_input if t.label == "Segment link"][0].set_value("strava.com/segments/22")
    press(app, "Add", 0)

    table = app.dataframe[0].value
    assert table["Expected"][0] == "4:00"
    assert table["Crown"][0] == "5:00"
    assert table["Gap"][0] == "-1:00"
    assert "Go for it" in table["Verdict"][0]

    saved = storage.DATA_FILE.read_text(encoding="utf-8")
    assert "Fake hill" not in saved and "240" not in saved
    assert json.loads(saved)["references"][0]["segment_id"] == 11


def test_manual_reference(app):
    app.run()
    [r for r in app.radio if r.label == "Source"][1].set_value("Type it in")
    app.run()
    app.number_input[0].set_value(1000)
    [t for t in app.text_input if t.label == "Your time"][0].set_value("4:00")
    press(app, "Add", 1)
    assert json.loads(storage.DATA_FILE.read_text())["references"][0]["manual"]["pr_seconds"] == 240


def test_bad_link_shows_a_message(app):
    app.run()
    [t for t in app.text_input if t.label == "Segment link"][1].set_value("nope")
    press(app, "Add", 1)
    assert "not a segment link" in app.error[0].value


def test_sign_in_with_unknown_state_is_refused(app):
    app.query_params["state"] = "forged"
    app.query_params["code"] = "x"
    app.run()
    assert "expired" in app.error[0].value
    assert not strava.TOKEN_FILE.exists()


def open_top10s(app, monkeypatch, allowed=True):
    strava.TOKEN_FILE.write_text("{}")
    monkeypatch.setattr(strava, "can_read_activities", lambda: allowed)
    app.run()
    [r for r in app.radio if r.label == "Source"][1].set_value("My top 10s")
    app.run()
    assert not app.exception


def test_top10s_ask_for_permission(app, monkeypatch):
    open_top10s(app, monkeypatch, allowed=False)
    assert any("access to your activities" in i.value for i in app.info)


def test_top10_scan_continues(app, monkeypatch):
    st.cache_data.clear()
    st.cache_resource.clear()
    runs = [{"id": i, "date": "2026-05-01", "trail": True} for i in range(70)]
    read = []

    def top10s(run):
        read.append(run["id"])
        rank = {0: 5, 65: 2}.get(run["id"])
        return [{"segment_id": 33, "name": "Fake hill", "distance": 1000, "grade": 0,
                 "rank": rank, "date": run["date"], "trail": True}] if rank else []

    monkeypatch.setattr(strava, "get_runs_with_achievements", lambda after: runs)
    monkeypatch.setattr(strava, "get_top10s", top10s)
    open_top10s(app, monkeypatch)
    press(app, "🔍 Find my top 10s")
    assert len(read) == 60
    assert any("10 older runs" in i.value for i in app.info)
    press(app, "🔍 Find my top 10s")
    assert sorted(read) == list(range(70))  # nothing is read twice
    assert list(app.dataframe[0].value["Rank"]) == [2]  # one row per segment, best rank
    press(app, "Add ticked segments")
    assert any("Tick" in w.value for w in app.warning)


def test_accuracy_check_flags_the_misfit(app):
    def ref(name, seconds):
        manual = {"name": name, "distance": 1000, "gain": 0, "loss": 0, "pr_seconds": seconds}
        return storage.new_entry(manual=manual, all_out=True)

    refs = [ref("A", 240), ref("B", 242), ref("C", 238), ref("D", 241), ref("Odd", 480)]
    storage.save({"references": refs, "targets": [], "conditions": {}})
    app.run()
    assert not app.exception
    assert app.metric[0].label == "Average error"
    assert "**Odd**" in app.warning[0].value
