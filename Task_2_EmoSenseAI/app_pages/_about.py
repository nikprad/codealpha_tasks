"""About EmoSense."""

from __future__ import annotations

import streamlit as st

from app_pages.ui import page_header

page_header("About EmoSense", "Project background, methodology, and limitations.")

with st.container(border=True):
    st.subheader("Project objective")
    st.write(
        "EmoSense AI recognizes eight acted emotions in spoken audio. It combines "
        "MFCC and delta feature sequences with a TensorFlow/Keras convolutional "
        "neural network."
    )

with st.container(border=True):
    st.subheader("RAVDESS dataset")
    st.write(
        "The Ryerson Audio-Visual Database of Emotional Speech and Song "
        "(RAVDESS) contains controlled emotional recordings by 24 professional "
        "actors. This project uses the speech-only subset and actor-independent "
        "partitions."
    )
    st.link_button(
        "Official RAVDESS record",
        "https://zenodo.org/records/1188976",
        width="content",
    )

with st.container(border=True):
    st.subheader("Technology")
    st.write(
        "Python, NumPy, Pandas, Librosa, SoundFile, TensorFlow/Keras, "
        "scikit-learn, Streamlit, Matplotlib, Seaborn, and Plotly."
    )

with st.container(border=True):
    st.subheader("Limitations")
    st.write(
        "The acted dataset and its audio conditions may not represent natural "
        "conversation. Predictions are model estimates and must not be interpreted "
        "as psychological diagnoses or clinical assessments."
    )

with st.container(border=True):
    st.subheader("Acknowledgement")
    st.write(
        "Developed by Nikhil Pradhan for the CodeAlpha Machine Learning Internship "
        "as Task 2."
    )
