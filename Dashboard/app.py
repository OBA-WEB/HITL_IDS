"""
Human-in-the-Loop Intrusion Detection System - analyst dashboard (v2)

- Alerts are real Random Forest predictions on KDDTest+ records, scored live.
- Ground truth is stored in the alert file but is never shown to the analyst.
- Every decision is appended to a hash-chained CSV (tamper-evident).
- Researcher view (sidebar) shows analyst accuracy against ground truth.

Run from the dashboard folder with:  streamlit run app.py
Expects these files in ../Models/ :
    random_forest_ids.pkl, alerts_queue.csv, alerts_features.csv
"""
import csv
import hashlib
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODELS = BASE.parent / "Models"
LOG = BASE / "feedback_log_v2.csv"

FIELDS = [
    "Timestamp", "Analyst_ID", "Alert_ID", "Prediction", "Confidence",
    "Confidence_Shown", "Analyst_Verdict", "Ground_Truth", "Correct",
    "Time_To_Decision_s", "Reason", "Prev_Hash", "Hash",
]
HASHED_FIELDS = FIELDS[:-1]  # everything except the hash itself
DETAIL_COLS = [
    "protocol_type", "service", "flag", "duration", "src_bytes",
    "dst_bytes", "logged_in", "count", "serror_rate",
]


# ---------------------------------------------------------------- log helpers
def row_hash(row) -> str:
    text = "|".join(str(row[f]) for f in HASHED_FIELDS)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_log() -> pd.DataFrame:
    if not LOG.exists():
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(LOG, dtype=str, keep_default_na=False)


def append_log(entry: dict) -> None:
    log = read_log()
    entry["Prev_Hash"] = log["Hash"].iloc[-1] if len(log) else "GENESIS"
    entry["Hash"] = row_hash(entry)
    new_file = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(entry)


def verify_log(log: pd.DataFrame):
    """Return (ok, first_bad_row_number)."""
    prev = "GENESIS"
    for n, (_, r) in enumerate(log.iterrows(), start=1):
        if r["Prev_Hash"] != prev or row_hash(r) != r["Hash"]:
            return False, n
        prev = r["Hash"]
    return True, None


# --------------------------------------------------------------- data loading
@st.cache_resource
def load_model():
    return joblib.load(MODELS / "random_forest_ids.pkl")


@st.cache_data
def load_alerts():
    queue = pd.read_csv(MODELS / "alerts_queue.csv", dtype={"Alert_ID": str})
    feats = pd.read_csv(
        MODELS / "alerts_features.csv", dtype={"Alert_ID": str}
    ).set_index("Alert_ID")
    return queue, feats


# ---------------------------------------------------------------- researcher
def show_researcher_view(log: pd.DataFrame) -> None:
    st.subheader("Researcher view (ground-truth evaluation)")
    if log.empty:
        st.info("No reviews recorded yet.")
        return

    d = log.copy()
    d["analyst_ok"] = d["Correct"] == "True"
    d["model_ok"] = d["Prediction"] == d["Ground_Truth"]
    d["agree"] = d["Analyst_Verdict"] == d["Prediction"]
    d["secs"] = pd.to_numeric(d["Time_To_Decision_s"], errors="coerce")

    c = st.columns(5)
    c[0].metric("Reviews", len(d))
    c[1].metric("Analyst accuracy", f"{d['analyst_ok'].mean():.1%}")
    c[2].metric("Model accuracy (same alerts)", f"{d['model_ok'].mean():.1%}")
    c[3].metric("Agreement with model", f"{d['agree'].mean():.1%}")
    c[4].metric("Median time (s)", f"{d['secs'].median():.1f}")

    fp_flagged = ((d["Prediction"] == "ATTACK") & (d["Analyst_Verdict"] == "NORMAL")).sum()
    missed_flagged = ((d["Prediction"] == "NORMAL") & (d["Analyst_Verdict"] == "ATTACK")).sum()
    counts = {
        "Agreed with model": int(d["agree"].sum()),
        "Flagged as false positive": int(fp_flagged),
        "Flagged as missed attack": int(missed_flagged),
    }
    fig, ax = plt.subplots()
    ax.bar(list(counts.keys()), list(counts.values()))
    ax.set_title("Analyst decisions relative to model prediction")
    ax.set_ylabel("Number of reviews")
    plt.xticks(rotation=15)
    st.pyplot(fig)

    st.caption("By confidence-display condition")
    by_cond = d.groupby("Confidence_Shown").agg(
        reviews=("Alert_ID", "count"),
        analyst_accuracy=("analyst_ok", "mean"),
        median_seconds=("secs", "median"),
    )
    st.dataframe(by_cond)


# ------------------------------------------------------------------------ app
st.set_page_config(page_title="HITL-IDS", layout="wide")
st.title("Human-in-the-Loop Intrusion Detection System")
st.caption("Random Forest alerts on NSL-KDD (KDDTest+). Review each alert and give your own verdict.")

try:
    model = load_model()
    queue, feats = load_alerts()
except Exception as e:
    st.error(f"Could not load model or alert files: {e}")
    st.stop()

with st.sidebar:
    st.header("Session")
    analyst = st.text_input("Analyst ID").strip()
    show_conf = st.radio("Show model confidence?", ["Yes", "No"])
    researcher_view = st.checkbox("Researcher view (reveals ground-truth results)")
    st.divider()
    if st.button("Verify log integrity"):
        ok, bad = verify_log(read_log())
        if ok:
            st.success("Log chain intact.")
        else:
            st.error(f"Log tampering detected at row {bad}.")

if not analyst:
    st.info("Enter an Analyst ID in the sidebar to begin.")
    st.stop()

log = read_log()
already = set(log.loc[log["Analyst_ID"] == analyst, "Alert_ID"])
pending = queue[~queue["Alert_ID"].isin(already)]

# When confidence is hidden, do not let the queue order leak it
if show_conf == "No":
    pending = pending.sample(frac=1, random_state=sum(map(ord, analyst)))

st.subheader(f"Alert queue ({len(pending)} pending for {analyst})")

if pending.empty:
    st.success("All alerts reviewed. Thank you.")
else:
    cols = ["Alert_ID", "Prediction"] + (["Confidence"] if show_conf == "Yes" else [])
    st.dataframe(pending[cols], hide_index=True, height=250)

    selected = st.selectbox("Select alert", pending["Alert_ID"])

    # Start the decision timer when a new alert is opened
    key = (analyst, selected)
    if st.session_state.get("timer_key") != key:
        st.session_state["timer_key"] = key
        st.session_state["t0"] = time.time()

    # Score the alert live with the real model
    x = feats.loc[[selected]]
    pred = "ATTACK" if int(model.predict(x)[0]) == 1 else "NORMAL"
    conf = float(model.predict_proba(x).max())
    row = queue[queue["Alert_ID"] == selected].iloc[0]

    st.subheader("Alert review")
    left, right = st.columns(2)
    with left:
        st.write(f"**Alert ID:** {selected}")
        st.write(f"**Model prediction:** {pred}")
        if show_conf == "Yes":
            st.write(f"**Model confidence:** {conf:.1%}")
        st.caption("Scored live by random_forest_ids.pkl")
    with right:
        st.write("**Connection record**")
        st.dataframe(row[DETAIL_COLS].astype(str).to_frame("Value"))

    verdict = st.radio(
        "Your verdict on this traffic",
        ["ATTACK", "NORMAL"],
        index=None,
        key=f"verdict_{analyst}_{selected}",
    )
    reason = st.text_input("Reason (optional)", key=f"reason_{analyst}_{selected}")

    if st.button("Submit feedback", disabled=verdict is None):
        entry = {
            "Timestamp": datetime.now().isoformat(timespec="seconds"),
            "Analyst_ID": analyst,
            "Alert_ID": selected,
            "Prediction": pred,
            "Confidence": f"{conf:.3f}",
            "Confidence_Shown": show_conf,
            "Analyst_Verdict": verdict,
            "Ground_Truth": row["Ground_Truth"],
            "Correct": str(verdict == row["Ground_Truth"]),
            "Time_To_Decision_s": f"{time.time() - st.session_state['t0']:.1f}",
            "Reason": reason.replace("\n", " ").strip(),
        }
        append_log(entry)
        st.rerun()

# ----------------------------------------------------------- history & stats
st.subheader("Feedback history")
log = read_log()
if log.empty:
    st.info("No feedback recorded yet.")
else:
    hidden = [] if researcher_view else ["Ground_Truth", "Correct"]
    st.dataframe(log.drop(columns=hidden + ["Prev_Hash", "Hash"]), hide_index=True)

if researcher_view:
    show_researcher_view(log)
