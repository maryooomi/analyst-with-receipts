import json, os, re, time, urllib.request
import pandas as pd
import plotly.express as px
import streamlit as st
from anthropic import Anthropic

MODEL = "claude-sonnet-5-5"
URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/3869685.json"
TEAMS = {"Argentina": "Team A", "France": "Team B"}
CUT = 75

st.set_page_config(page_title="Analyst With Receipts", layout="wide")


@st.cache_data
def load():
    if not os.path.exists("match.json"):
        urllib.request.urlretrieve(URL, "match.json")
    with open("match.json", encoding="utf-8") as f:
        return [e for e in json.load(f) if e["period"] <= 2]


events = load()
past = [e for e in events if e["minute"] < CUT]      # all Claude ever sees
future = [e for e in events if e["minute"] >= CUT]   # held back for scoring


def team(e):
    return TEAMS[e["team"]["name"]]


def is_goal(e):
    return (e["type"]["name"] == "Shot" and e["shot"]["outcome"]["name"] == "Goal") \
        or e["type"]["name"] == "Own Goal For"


def final_third(e):
    if e["type"]["name"] != "Pass" or "outcome" in e["pass"]:
        return False
    return e["location"][0] < 80 <= e["pass"]["end_location"][0]


def stats(evs):
    rows = []
    for start in (45, 55, 65):
        for t in TEAMS.values():
            w = [e for e in evs if team(e) == t and start <= e["minute"] < start + 10]
            rows.append({
                "window": f"{start}-{start + 10}", "team": t,
                "completed passes": sum(e["type"]["name"] == "Pass" and "outcome" not in e["pass"] for e in w),
                "passes into final third": sum(map(final_third, w)),
                "shots": sum(e["type"]["name"] == "Shot" for e in w),
                "pressures": sum(e["type"]["name"] == "Pressure" for e in w),
            })
    return pd.DataFrame(rows)


table = stats(past)
score = {t: sum(is_goal(e) and team(e) == t for e in past) for t in TEAMS.values()}
shots = [{"minute": e["minute"], "team": team(e), "outcome": e["shot"]["outcome"]["name"],
          "xG": round(e["shot"]["statsbomb_xg"], 2)} for e in past if e["type"]["name"] == "Shot"]
CONTEXT = (f"Anonymised football match, frozen at {CUT}:00. Score: {score}.\n"
           f"10-minute windows:\n{table.to_csv(index=False)}\nShots so far: {shots}")


def claude(system, prompt):
    client = Anthropic(api_key=st.session_state.key, timeout=40)
    r = client.messages.create(model=MODEL, max_tokens=2000, system=system,
                               messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in r.content if b.type == "text")


def predict():
    out = claude(
        "You are a football analyst. Use only the data given. Do not try to identify the match.",
        CONTEXT + '\n\nWho scores the next goal before 90:00? Reply with only JSON: '
        '{"pick": "Team A" or "Team B" or "Neither", "reason": "two sentences citing numbers"}')
    data = json.loads(re.search(r"\{.*\}", out, re.S).group())
    assert data["pick"] in ("Team A", "Team B", "Neither")
    return data


s = st.session_state
s.setdefault("key", os.getenv("ANTHROPIC_API_KEY", ""))
with st.sidebar:
    s.key = st.text_input("Claude API key", s.key, type="password")
    if st.button("Reset demo"):
        for k in ("ai", "human", "answer", "played"):
            s.pop(k, None)
        st.rerun()

st.title("🧾 The Analyst With Receipts")
board = st.empty()


def scoreboard(minute, sc):
    board.markdown(f"## ⏱ {minute}'  |  Team A **{sc['Team A']} - {sc['Team B']}** Team B")


if not s.get("played"):
    scoreboard(CUT, score)

left, right = st.columns(2)
with left:
    st.subheader("Passes into the final third")
    fig = px.bar(table, x="window", y="passes into final third", color="team", barmode="group",
                 color_discrete_map={"Team A": "#7dd3fc", "Team B": "#c6ff00"})
    st.plotly_chart(fig)
    with st.expander("🔍 Show me the evidence"):
        st.dataframe(table, hide_index=True)
        st.caption("Shots so far")
        st.dataframe(pd.DataFrame(shots), hide_index=True)

with right:
    st.subheader("Ask the analyst")
    q = st.text_input("Your question", "Why should Team A be worried?")
    if st.button("Ask"):
        try:
            with st.spinner("Reading the match..."):
                s.answer = claude(
                    "You are a football analyst. Use only the data given. Explain what has happened "
                    "in under 120 words, citing numbers. Never predict who scores next. "
                    "Do not try to identify the match.", CONTEXT + "\n\nQuestion: " + q)
        except Exception as ex:
            st.error(f"Claude call failed: {ex}")
    if "answer" in s:
        st.write(s.answer)

st.divider()
st.subheader("You vs Claude: who scores next before 90'?")
if "ai" not in s:
    if st.button("🔒 Claude, lock your pick"):
        try:
            with st.spinner("Claude is deciding..."):
                s.ai = predict()
            st.rerun()
        except Exception as ex:
            st.error(f"Could not get a pick, try again: {ex}")
else:
    st.success("Claude's pick is locked and hidden.")
    if "human" not in s:
        choice = st.radio("Your call", ["Team A", "Team B", "Neither"], horizontal=True)
        if st.button("Lock my pick"):
            s.human = choice
            st.rerun()
    else:
        st.write(f"**You:** {s.human}  |  **Claude:** {s.ai['pick']}")
        st.info(s.ai["reason"])
        if st.button("▶ Play the next 15 minutes"):
            s.played = True

if s.get("played"):
    live, first = dict(score), None
    feed = st.empty()
    for minute in range(CUT, 91):
        for e in future:
            if e["minute"] == minute and is_goal(e):
                live[team(e)] += 1
                first = first or (team(e) if minute < 90 else None)
                feed.warning(f"⚽ GOAL {team(e)}! {minute}:{e['second']:02d}")
        scoreboard(minute, live)
        time.sleep(0.4)
    result = first or "Neither"
    st.header(f"Next goal: {result}")
    c1, c2 = st.columns(2)
    c1.metric("You", "✅" if s.human == result else "❌")
    c2.metric("Claude", "✅" if s.ai["pick"] == result else "❌")
    st.success("Reveal: Team A = Argentina, Team B = France. 2022 World Cup final.")
st.caption("Replay of past match data: StatsBomb Open Data")