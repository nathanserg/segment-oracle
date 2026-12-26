import secrets
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import predictor
import storage
import strava
from predictor import format_time, parse_time

load_dotenv()
st.set_page_config(page_title="Segment Oracle", page_icon="🔮", layout="wide")

REDIRECT_URI = "http://localhost:8501"
TAGS = ("trail", "wet", "technical")
# Each run costs one request, and Strava allows 100 per 15 minutes by default.
RUNS_PER_SCAN = 60
PERIODS = {"3 months": 91, "6 months": 182, "1 year": 365, "3 years": 1096}


@st.cache_data(ttl=3600, show_spinner="Reading the segment from Strava...")
def fetch_segment(segment_id):
    return strava.get_segment(segment_id)


@st.cache_data(ttl=3600, show_spinner="Reading your starred segments...")
def fetch_starred():
    return strava.get_starred()


@st.cache_data(ttl=3600, show_spinner="Listing your runs...")
def fetch_runs(days):
    return strava.get_runs_with_achievements(time.time() - days * 86400)


@st.cache_resource(ttl=86400)
def scanned_runs():
    """Top 10s by run ID, so that the next scan continues where this one stopped."""
    return {}


def forget_strava_data():
    st.cache_data.clear()
    scanned_runs.clear()


@st.cache_resource
def pending_sign_ins():
    """Shared by all sessions, because Strava sends you back in a new one."""
    return set()


# --- SEGMENTS ---
def segment_of(entry):
    return entry["manual"] or fetch_segment(entry["segment_id"])


def flat_distance_of(segment):
    if segment.get("profile"):
        try:
            return predictor.flat_distance_from_profile(*segment["profile"], segment["distance"])
        except ValueError:
            pass
    return predictor.flat_distance(segment["distance"], segment["gain"], segment["loss"])


def steepness_of(segment):
    return (segment["gain"] - segment["loss"]) / segment["distance"]


def slowdown_of(entry, data):
    return predictor.slowdown(*(entry[tag] for tag in TAGS), data["conditions"])


def resolve(entries):
    """Pair each entry with its segment, or with the reason it can't be read."""
    result = []
    for entry in entries:
        try:
            result.append((entry, segment_of(entry), None))
        except strava.StravaError as error:
            result.append((entry, None, str(error)))
    return result


def usable_efforts(references, data):
    """References that count: all-out, with a known time."""
    return [
        (
            segment,
            predictor.Effort(
                flat_distance_of(segment),
                segment["pr_seconds"],
                slowdown_of(entry, data),
                steepness_of(segment),
            ),
        )
        for entry, segment, _ in references
        if segment and entry["all_out"] and segment.get("pr_seconds")
    ]


# --- ADDING AND EDITING ---
def check_segment(segment_id, is_reference):
    segment = fetch_segment(segment_id)
    if segment["activity_type"] not in ("", "Run"):
        raise ValueError(f"{segment['name']} is not a running segment")
    if is_reference and not segment["pr_seconds"]:
        raise ValueError(f"Strava has no time from you on {segment['name']}")


def top10_picker(data):
    if not strava.can_read_activities():
        st.info(
            "Finding your top 10s needs access to your activities. In **Settings**, "
            "disconnect, then connect again and keep every box ticked."
        )
        return
    period = st.selectbox("Look back", list(PERIODS), index=2)
    scanned = scanned_runs()
    if st.button("🔍 Find my top 10s", type="primary"):
        st.session_state.top10_period = period
        try:
            todo = [r for r in fetch_runs(PERIODS[period]) if r["id"] not in scanned]
            todo = todo[:RUNS_PER_SCAN]
            bar = st.progress(0.0, "Reading your runs...")
            for i, run in enumerate(todo, start=1):
                scanned[run["id"]] = strava.get_top10s(run)
                bar.progress(i / len(todo), f"Reading your runs... {i} of {len(todo)}")
            bar.empty()
        except strava.StravaError as error:
            st.error(str(error))
    if st.session_state.get("top10_period") != period:
        return

    try:
        runs = fetch_runs(PERIODS[period])
    except strava.StravaError as error:
        st.error(str(error))
        return
    left = sum(r["id"] not in scanned for r in runs)
    if left:
        st.info(f"{left} older runs are not read yet. Click the button again to continue.")

    known = {e["segment_id"] for e in data["references"]}
    best = {}
    for run in runs:
        for found in scanned.get(run["id"], []):
            current = best.get(found["segment_id"])
            if found["segment_id"] not in known and (
                current is None or found["rank"] < current["rank"]
            ):
                best[found["segment_id"]] = found
    if not best:
        st.write("No new top 10 found in the runs read so far.")
        return

    found = sorted(best.values(), key=lambda f: f["rank"])
    frame = pd.DataFrame(
        [
            {
                "Add": False,
                "Rank": f["rank"],
                "Segment": f["name"],
                "Distance (m)": round(f["distance"]),
                "Grade (%)": f["grade"],
                "Date": f["date"],
                "Trail": f["trail"],
                "Wet": False,
                "Technical": False,
                "All-out": True,
            }
            for f in found
        ]
    )
    edited = st.data_editor(
        frame,
        hide_index=True,
        width="stretch",
        key=f"top10_{hash(tuple(f['segment_id'] for f in found))}",
        disabled=["Rank", "Segment", "Distance (m)", "Grade (%)", "Date"],
    )
    st.caption(
        "Rank is from the day you uploaded the run. Your current PR on the segment is what "
        "gets used, so set the conditions of that day. Trail is ticked for trail runs."
    )
    if not st.button("Add ticked segments"):
        return
    new, problems = [], []
    for segment, row in zip(found, edited.to_dict("records")):
        if not row["Add"]:
            continue
        try:
            check_segment(segment["segment_id"], True)
        except (ValueError, strava.StravaError) as error:
            problems.append(f"{segment['name']}: {error}")
            continue
        tags = {tag: bool(row[tag.capitalize()]) for tag in TAGS}
        new.append(
            storage.new_entry(
                segment_id=segment["segment_id"], all_out=bool(row["All-out"]), **tags
            )
        )
    if new:
        data["references"].extend(new)
        storage.save(data)
    if problems:
        st.error("Not added. " + " ".join(problems))
    elif new:
        st.rerun()
    else:
        st.warning("Tick **Add** on at least one segment first.")


def add_form(data, kind):
    is_reference = kind == "references"
    sources = ["Strava link", "Type it in"]
    if is_reference and strava.is_connected():
        sources[1:1] = ["My top 10s", "Starred segments"]
    source = st.radio("Source", sources, horizontal=True, key=f"{kind}_source")
    if source == "My top 10s":
        top10_picker(data)
        return

    starred = {}
    if source == "Starred segments":
        try:
            starred = fetch_starred()
        except strava.StravaError as error:
            st.error(str(error))

    with st.form(f"{kind}_form", clear_on_submit=False):
        if source == "Strava link":
            link = st.text_input("Segment link", placeholder="https://www.strava.com/segments/...")
        elif source == "Starred segments":
            chosen = st.multiselect("Segments", list(starred), format_func=starred.get)
        else:
            name = st.text_input("Name")
            cols = st.columns(4 if is_reference else 3)
            distance = cols[0].number_input("Distance (m)", min_value=0, step=50)
            gain = cols[1].number_input("Climb (m)", min_value=0, step=5)
            loss = cols[2].number_input("Descent (m)", min_value=0, step=5)
            time_text = (
                cols[3].text_input("Your time", placeholder="5:30") if is_reference else ""
            )

        st.caption(
            "Conditions on the day you set this time"
            if is_reference
            else "Conditions you expect on the day"
        )
        cols = st.columns(4)
        tags = {tag: cols[i].checkbox(tag.capitalize()) for i, tag in enumerate(TAGS)}
        if is_reference:
            extra = {"all_out": cols[3].checkbox("All-out effort", value=True)}
        else:
            crown_text = cols[3].text_input("Crown time (optional)", placeholder="5:30")

        if not st.form_submit_button("Add", type="primary"):
            return
        try:
            if not is_reference:
                crown = parse_time(crown_text) if crown_text.strip() else None
                extra = {"crown_seconds": crown}
            if source == "Type it in":
                if distance <= 0:
                    raise ValueError("The distance must be more than zero")
                manual = {
                    "name": name.strip() or "Unnamed segment",
                    "distance": distance,
                    "gain": gain,
                    "loss": loss,
                    "pr_seconds": parse_time(time_text) if is_reference else None,
                }
                new = [storage.new_entry(manual=manual, **tags, **extra)]
            else:
                ids = [strava.parse_segment_id(link)] if source == "Strava link" else chosen
                if not ids:
                    raise ValueError("Choose at least one segment")
                known = {e["segment_id"] for e in data[kind]}
                if source == "Strava link" and ids[0] in known:
                    raise ValueError("This segment is already in the list")
                ids = [i for i in ids if i not in known]
                for segment_id in ids:
                    check_segment(segment_id, is_reference)
                new = [storage.new_entry(segment_id=i, **tags, **extra) for i in ids]
        except (ValueError, strava.StravaError) as error:
            st.error(str(error))
            return
    data[kind].extend(new)
    storage.save(data)
    st.rerun()


def edit_table(data, kind, resolved):
    is_reference = kind == "references"
    rows = []
    for entry, segment, error in resolved:
        row = {
            "Segment": segment["name"] if segment else f"⚠️ {entry['segment_id']}: {error}",
            "Distance (m)": round(segment["distance"]) if segment else None,
            "Grade (%)": round(steepness_of(segment) * 100, 1) if segment else None,
        }
        if is_reference:
            pr = segment.get("pr_seconds") if segment else None
            row["Your time"] = format_time(pr) if pr else "none"
        row.update({tag.capitalize(): entry[tag] for tag in TAGS})
        if is_reference:
            row["All-out"] = entry["all_out"]
        else:
            crown = entry["crown_seconds"]
            row["Crown time"] = format_time(crown) if crown else ""
        row["Remove"] = False
        rows.append(row)

    editable = {"Trail", "Wet", "Technical", "All-out", "Crown time", "Remove"}
    frame = pd.DataFrame(rows)
    # The key follows the content, so old edits never land on another row.
    version = hash(tuple(e["key"] for e, _, _ in resolved))
    edited = st.data_editor(
        frame,
        hide_index=True,
        width="stretch",
        key=f"{kind}_editor_{version}",
        disabled=[c for c in frame.columns if c not in editable],
    )
    if not st.button("💾 Save changes", key=f"{kind}_save"):
        return
    kept = []
    try:
        for (entry, _, _), row in zip(resolved, edited.to_dict("records")):
            if row["Remove"]:
                continue
            updated = {**entry, **{tag: bool(row[tag.capitalize()]) for tag in TAGS}}
            if is_reference:
                updated["all_out"] = bool(row["All-out"])
            else:
                text = str(row["Crown time"] or "").strip()
                updated["crown_seconds"] = parse_time(text) if text else None
            kept.append(updated)
    except ValueError as error:
        st.error(str(error))
        return
    data[kind] = kept
    storage.save(data)
    st.rerun()


# --- ACCURACY ---
def show_accuracy(efforts):
    st.subheader("Accuracy check")
    checks = predictor.check_references([e for _, e in efforts])
    if not checks:
        st.info(f"Add at least {predictor.MIN_TO_CHECK} all-out references to see this check.")
        return
    typical = sum(abs(c.error) for c in checks) / len(checks)
    st.metric("Average error", f"{typical:.0%}")
    st.caption("Each reference is hidden in turn and predicted from the others.")

    misfits = [s["name"] for (s, _), c in zip(efforts, checks) if not c.fits]
    if misfits:
        st.warning(
            f"Doesn't fit your other references: **{', '.join(misfits)}**. Check the "
            "conditions. If the segment is unusual, such as very twisty, untick **All-out** "
            "above to leave it out."
        )
    rows = [
        {
            "Segment": segment["name"],
            "Grade (%)": round(effort.grade * 100, 1),
            "Your time": format_time(effort.seconds),
            "Predicted": format_time(check.predicted),
            "Error": f"{abs(check.error):.0%} too {'slow' if check.error > 0 else 'fast'}",
            "Fits": "yes" if check.fits else "⚠️ no",
        }
        for (segment, effort), check in zip(efforts, checks)
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# --- PREDICTIONS ---
def crown_of(entry, segment, crown_type):
    """The time you typed, else the one Strava gave, else None."""
    if entry["crown_seconds"]:
        return entry["crown_seconds"]
    try:
        return parse_time(segment.get("crowns", {})[crown_type.lower()])
    except (KeyError, ValueError):
        return None


def verdict(chance):
    if chance >= 0.75:
        return "🟢 Go for it"
    if chance >= 0.4:
        return "🟡 Within reach"
    if chance >= 0.1:
        return "🟠 Needs a great day"
    return "🔴 Out of reach for now"


def show_predictions(data, targets, efforts):
    crown_type = st.radio("Crown to chase", ["KOM", "QOM"], horizontal=True)
    rows = []
    for entry, segment, error in targets:
        if error:
            st.warning(f"Segment {entry['segment_id']}: {error}")
            continue
        flat = flat_distance_of(segment)
        grade = steepness_of(segment)
        result = predictor.predict(
            [e for _, e in efforts], flat, slowdown_of(entry, data), grade
        )
        crown = crown_of(entry, segment, crown_type)
        chance = result.chance_of_beating(crown) if crown else None
        gap = result.seconds - crown if crown else None

        notes = []
        distances = [e.flat_distance for _, e in efforts]
        if not min(distances) / 2 <= flat <= max(distances) * 2:
            notes.append("length")
        if all(abs(e.grade - grade) > 0.05 for _, e in efforts):
            notes.append("steepness")

        rows.append(
            {
                "Segment": segment["name"],
                "Expected": format_time(result.seconds),
                "Likely range": f"{format_time(result.low)} to {format_time(result.high)}",
                "Pace (/km)": format_time(result.seconds / segment["distance"] * 1000),
                "Crown": format_time(crown) if crown else "not set",
                "Gap": f"{'+' if gap >= 0 else '-'}{format_time(abs(gap))}" if crown else "",
                "Chance (%)": round(chance * 100) if crown else None,
                "Verdict": verdict(chance) if crown else "",
                "Caution": " and ".join(notes),
            }
        )
    if not rows:
        return
    frame = pd.DataFrame(rows).sort_values("Chance (%)", ascending=False, na_position="last")
    st.dataframe(frame, hide_index=True, width="stretch")
    st.caption(
        "Easiest crowns first. The range should hold your time about 8 times out of 10, "
        "for an all-out effort. Caution means the segment is unlike your references in that respect."
    )


# --- STRAVA SIGN-IN ---
def handle_sign_in_return():
    params = st.query_params
    if "state" not in params:
        return
    code, state = params.get("code"), params["state"]
    scope = params.get("scope", "")
    st.query_params.clear()
    if state not in pending_sign_ins():
        st.error("This Strava sign-in has expired. Please connect again.")
        return
    pending_sign_ins().discard(state)
    if not code:
        st.error("Strava was not connected, because access was declined.")
    elif "read_all" not in scope.split(","):
        st.error("Please connect again and keep every box ticked, so your own times can be read.")
    else:
        try:
            strava.finish_sign_in(code, scope)
            forget_strava_data()
            st.success("Strava is connected.")
        except strava.StravaError as error:
            st.error(str(error))


def show_settings(data):
    st.subheader("Strava")
    if strava.credentials() is None:
        st.info(
            "Copy `.env.example` to `.env`, fill in your client ID and secret from "
            "https://www.strava.com/settings/api, then restart the app."
        )
    elif strava.is_connected():
        st.success("Connected")
        cols = st.columns([1, 1, 4])
        if cols[0].button("Refresh data"):
            forget_strava_data()
            st.rerun()
        if cols[1].button("Disconnect"):
            strava.disconnect()
            forget_strava_data()
            st.rerun()
    else:
        if "sign_in_state" not in st.session_state:
            st.session_state.sign_in_state = secrets.token_urlsafe(24)
        pending_sign_ins().add(st.session_state.sign_in_state)
        url = strava.authorize_url(REDIRECT_URI, st.session_state.sign_in_state)
        st.link_button("Connect Strava", url, type="primary")

    st.subheader("Conditions")
    st.write("Extra time compared with a dry, smooth road. These are rough guesses to adjust.")
    with st.form("conditions"):
        cols = st.columns(3)
        values = {
            tag: cols[i].number_input(
                f"{tag.capitalize()} (%)", 0.0, 100.0, float(data["conditions"][tag]), 1.0
            )
            for i, tag in enumerate(TAGS)
        }
        if st.form_submit_button("Save"):
            data["conditions"] = values
            storage.save(data)
            st.rerun()


# --- UI LAYOUT ---
st.title("🔮 Segment Oracle")
handle_sign_in_return()
data = storage.load()
references = resolve(data["references"])
targets = resolve(data["targets"])
efforts = usable_efforts(references, data)

tab_targets, tab_references, tab_settings = st.tabs(["Targets", "My references", "Settings"])

with tab_targets:
    if not efforts:
        st.info("Start in **My references**: add a segment you have run all-out.")
    elif not targets:
        st.info("Add a segment below to see the time you can expect.")
    else:
        show_predictions(data, targets, efforts)
    with st.expander("Add a target", expanded=not targets):
        add_form(data, "targets")
    if targets:
        with st.expander("Edit targets"):
            edit_table(data, "targets", targets)

with tab_references:
    st.write(
        "Your personal records on these segments set your level. "
        "Three to five hard efforts of different lengths and steepness work best."
    )
    if references:
        edit_table(data, "references", references)
        st.caption(
            "Only all-out efforts are used for predictions. Climbs count most for climbs, "
            "and descents for descents."
        )
    with st.expander("Add a reference", expanded=not references):
        add_form(data, "references")
    if references:
        show_accuracy(efforts)

with tab_settings:
    show_settings(data)
