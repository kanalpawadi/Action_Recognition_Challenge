"""Online demo for Streamlit Community Cloud.  Local test: streamlit run streamlit_app.py"""
import os
import tempfile
import threading

import cv2
import joblib
import streamlit as st

from features import MODEL_FILE, extract, load_backbone
from unknown import is_known

MAX_SECONDS = 60  # keeps memory use safe on a small server


@st.cache_resource(show_spinner="Loading the model. The first start can take a minute.")
def load():
    return joblib.load(MODEL_FILE), load_backbone(), threading.Lock()


def nice(label):
    return label.replace("_", " ").capitalize()


def predict(data):
    saved, backbone, lock = load()
    fd, path = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(path)
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if fps > 0 and count / fps > MAX_SECONDS:
            raise ValueError(f"Choose a video shorter than {MAX_SECONDS} seconds.")
        with lock:  # one prediction at a time
            try:
                x = extract(path, backbone)
            except ValueError:
                raise ValueError("This file could not be read as a video.") from None
    finally:
        os.remove(path)
    prob = saved["clf"].predict_proba([x])[0]
    ranked = sorted(zip(saved["clf"].classes_, prob), key=lambda t: -t[1])
    return is_known(x, saved["unknown"]), ranked


st.set_page_config(page_title="Exercise classifier", layout="wide")
st.title("Which exercise is it?")
st.write("Recognizes jump rope, jumping jack, lunge and squat.")

left, right = st.columns([3, 2], gap="large")
with left:
    video = st.file_uploader(f"Choose a video, up to {MAX_SECONDS} seconds and 50 MB",
                             type=["mp4", "mov", "webm", "avi", "mkv"])
    st.caption("Your video is sent to the server for the prediction. The app does not save it.")
    if video:
        st.video(video, loop=True, autoplay=True, muted=True)

with right:
    if not video:
        st.write("The prediction will appear here.")
    else:
        try:
            with st.spinner("Watching the video…"):
                sure, ranked = predict(video.getvalue())
        except ValueError as e:
            st.error(str(e))
        else:
            best = nice(ranked[0][0])
            if sure:
                st.header(best)
            else:
                st.header("Not sure")
                st.write(f"Doesn't look enough like any of the four. Closest match: {best.lower()}.")
            for label, p in ranked:
                st.progress(float(p), text=f"{nice(label)}: {p:.0%}")
            st.caption("Scores rank the four exercises. They are not the chance of being right. "
                       "Similar exercises can still be mistaken for one of these.")
