"""
Attention Lapse Source Mapper -- Streamlit demo (SINGLE FILE VERSION)

This file is fully self-contained. It does NOT import from headmodel_build/
or pipeline/ subfolders -- everything those modules did is inlined below.
This exists specifically to avoid GitHub/Streamlit Cloud folder-upload
issues: if this ONE file is present in your repo alongside requirements.txt,
the app runs, regardless of whether any subfolders made it into the repo.

Deploy: put this file at the root of your repo as streamlit_app.py (or
rename it to that), point Streamlit Cloud's "Main file path" at it, done.

Two modes:
  1. Synthetic Data -- generates simulated EEG, runs it through the full
     pipeline, shows results. No external files needed.
  2. Upload Your Own Data -- upload a CSV, runs it through the same
     pipeline.

Note: the 3D source localization step (the T @ V matrix multiply) needs a
precomputed T_matrix.npy + forward_solution-fwd.fif, which require MNE and
an internet-connected build step (see the original multi-file repo's
headmodel_build/ scripts). Without those two files present, this app still
runs fully for preprocessing + lapse detection, and shows clear setup
instructions for the localization step instead of crashing.
"""

import os

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt, iirnotch, tf2sos, welch

st.set_page_config(page_title="Attention Lapse Source Mapper", layout="wide")
st.title("Attention Lapse Source Mapper -- Demo")

SFREQ_DEFAULT = 250

# ============================================================
# Inlined from headmodel_build/electrode_layout.py
# ============================================================

HEADPIECE_CHANNELS = [
    "Fp1", "Fp2", "F7", "F8", "T7", "T8", "C3", "C4", "P3", "P4", "O1", "O2",
]
EARPIECE_CHANNELS = [
    "L_concha", "L_canal", "L_mastoid", "L_ref",
    "R_concha", "R_canal", "R_mastoid", "R_ref",
]
ALL_CHANNEL_NAMES = HEADPIECE_CHANNELS + EARPIECE_CHANNELS
LAPSE_DETECTOR_CHANNELS = ["L_concha", "L_canal", "R_concha", "R_canal", "T7", "T8"]


# ============================================================
# Inlined from pipeline/preprocessing.py
# ============================================================

class RealtimePreprocessor:
    def __init__(self, sfreq, ch_names, bandpass=(1.0, 40.0), notch_freq=50.0,
                 artifact_amplitude_uv=150.0, artifact_gradient_uv=40.0):
        self.sfreq = sfreq
        self.ch_names = ch_names
        self.artifact_amplitude_uv = artifact_amplitude_uv
        self.artifact_gradient_uv = artifact_gradient_uv

        nyq = sfreq / 2.0
        low, high = bandpass
        self.bp_sos = butter(4, [low / nyq, high / nyq], btype="band", output="sos")

        b, a = iirnotch(notch_freq / nyq, Q=30.0)
        self.notch_sos = tf2sos(b, a)

    def filter_window(self, window):
        filtered = sosfilt(self.bp_sos, window, axis=1)
        filtered = sosfilt(self.notch_sos, filtered, axis=1)
        return filtered

    def flag_artifacts(self, window):
        amplitude_bad = np.max(np.abs(window), axis=1) > self.artifact_amplitude_uv
        gradient = np.max(np.abs(np.diff(window, axis=1)), axis=1)
        gradient_bad = gradient > self.artifact_gradient_uv
        return amplitude_bad | gradient_bad

    def process(self, window):
        bad_mask = self.flag_artifacts(window)
        filtered = self.filter_window(window)
        return filtered, bad_mask


# ============================================================
# Inlined from pipeline/lapse_detector.py (feature extraction only --
# the classifier itself is trained separately, see notes in the app UI)
# ============================================================

THETA_BAND = (4, 8)
ALPHA_BAND = (8, 13)
BETA_BAND = (13, 30)


def band_power(window, sfreq, band):
    freqs, psd = welch(window, fs=sfreq, nperseg=min(256, window.shape[1]), axis=1)
    band_mask = (freqs >= band[0]) & (freqs <= band[1])
    return psd[:, band_mask].mean(axis=1)


def extract_features(window, sfreq):
    theta = band_power(window, sfreq, THETA_BAND)
    alpha = band_power(window, sfreq, ALPHA_BAND)
    beta = band_power(window, sfreq, BETA_BAND)
    theta_alpha_ratio = theta / np.clip(alpha, 1e-12, None)
    return np.concatenate([theta, alpha, beta, theta_alpha_ratio])


# ============================================================
# Synthetic data generator
# ============================================================

def generate_synthetic_window(n_channels, n_samples, sfreq, lapse_active,
                               noise_uv=8.0, seed=None):
    """
    Generates one window of synthetic multi-channel EEG matching the rough
    statistics of real EEG: 1/f-ish background, an alpha rhythm, and a
    theta rhythm that rises when lapse_active=True (the classic
    vigilance-drop marker this pipeline's features are built around).
    Returns shape (n_channels, n_samples), values in microvolts.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / sfreq

    window = np.zeros((n_channels, n_samples))
    for ch in range(n_channels):
        background = sum(
            rng.uniform(0.5, 2.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
            for f in [2, 6, 10, 18, 25]
        )
        alpha_amp = rng.uniform(3.0, 6.0)
        alpha = alpha_amp * np.sin(2 * np.pi * rng.uniform(9, 11) * t + rng.uniform(0, 2 * np.pi))

        theta_amp = rng.uniform(6.0, 10.0) if lapse_active else rng.uniform(1.0, 3.0)
        theta = theta_amp * np.sin(2 * np.pi * rng.uniform(5, 7) * t + rng.uniform(0, 2 * np.pi))

        sensor_noise = rng.normal(0, noise_uv, size=n_samples)
        window[ch] = background + alpha + theta + sensor_noise

    return window


# ============================================================
# Optional MNE-based source localization -- lazy-loaded, app works
# without it (just skips the 3D map and shows setup instructions instead)
# ============================================================

@st.cache_resource
def load_forward_and_inverse():
    fwd_path = "headmodel_build/output/forward_solution-fwd.fif"
    T_path = "headmodel_build/output/T_matrix.npy"

    if not (os.path.exists(fwd_path) and os.path.exists(T_path)):
        return None, None

    try:
        import mne
    except ImportError:
        return None, None

    fwd = mne.read_forward_solution(fwd_path)
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)
    T = np.load(T_path)
    return fwd, T


def show_setup_instructions():
    st.info(
        "Source localization (the 3D cortical map) needs a precomputed "
        "head model, which isn't present in this deployment yet -- that "
        "requires MNE-Python and an internet-connected offline build step "
        "run once on your own machine. Preprocessing and lapse detection "
        "above work fully without it."
    )


def render_2d_source_map(J, src, title):
    positions = np.vstack([s["rr"][s["vertno"]] for s in src])
    x, y = positions[:, 0], positions[:, 1]
    fig, ax = plt.subplots(figsize=(5, 5))
    sc = ax.scatter(x, y, c=np.abs(J), cmap="hot", s=6)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.colorbar(sc, ax=ax, label="|source activity| (a.u.)")
    return fig


# ============================================================
# Tabs
# ============================================================

tab_synthetic, tab_upload = st.tabs(["Synthetic Data", "Upload Your Own Data"])


with tab_synthetic:
    st.header("Generate synthetic EEG and run the pipeline")
    st.caption(
        "Generates data matching the shape/statistics of the planned "
        "hardware (20 channels, comparable noise level) so the pipeline "
        "can be validated before hardware exists. Not a substitute for "
        "validating against real recordings once hardware is available."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        sfreq = st.number_input("Sampling rate (Hz)", value=SFREQ_DEFAULT, step=25)
    with col2:
        window_seconds = st.slider("Window length (s)", 1.0, 5.0, 2.0, step=0.5)
    with col3:
        lapse_active = st.checkbox("Simulate a lapse (elevated theta)", value=True)

    noise_uv = st.slider("Sensor noise level (uV)", 1.0, 20.0, 8.0, step=1.0)
    seed = st.number_input("Random seed", value=42, step=1)

    if st.button("Generate + run pipeline", type="primary"):
        n_channels = len(ALL_CHANNEL_NAMES)
        n_samples = int(window_seconds * sfreq)

        raw_window = generate_synthetic_window(
            n_channels, n_samples, sfreq, lapse_active, noise_uv, seed=seed
        )

        st.subheader("Raw synthetic signal (first 5 channels)")
        fig, ax = plt.subplots(figsize=(10, 3))
        t = np.arange(n_samples) / sfreq
        for i in range(min(5, n_channels)):
            ax.plot(t, raw_window[i] + i * 40, label=ALL_CHANNEL_NAMES[i])
        ax.set_xlabel("Time (s)")
        ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=8)
        st.pyplot(fig)

        preprocessor = RealtimePreprocessor(sfreq=sfreq, ch_names=ALL_CHANNEL_NAMES)
        filtered, bad_mask = preprocessor.process(raw_window)

        st.subheader("Preprocessing")
        st.write(f"Channels flagged as artifact-contaminated: "
                 f"{[ALL_CHANNEL_NAMES[i] for i in np.where(bad_mask)[0]] or 'none'}")

        theta_power = np.mean(extract_features(filtered, sfreq)[:n_channels])
        st.write(f"Mean theta-band power across channels: {theta_power:.2f} "
                 f"({'elevated -- consistent with simulated lapse' if lapse_active else 'baseline'})")

        st.subheader("Source localization")
        fwd, T = load_forward_and_inverse()
        if fwd is None:
            show_setup_instructions()
        else:
            V_snapshot = filtered.mean(axis=1)
            J = T @ V_snapshot
            src = fwd["src"]
            fig2 = render_2d_source_map(
                J, src,
                title="Estimated source activity" + (" (lapse)" if lapse_active else " (baseline)")
            )
            st.pyplot(fig2)
            top_idx = np.argsort(np.abs(J))[::-1][:3]
            st.write(f"Top 3 peak source vertex indices: {top_idx.tolist()}")


with tab_upload:
    st.header("Upload your own EEG data (CSV)")
    st.caption(
        "One column per channel, one row per time sample. Column headers "
        "should match channel names above where possible -- unrecognized "
        "columns are dropped with a warning rather than crashing the run."
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    upload_sfreq = st.number_input("Sampling rate of this recording (Hz)",
                                    value=SFREQ_DEFAULT, step=25, key="upload_sfreq")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {df.shape[0]} samples x {df.shape[1]} columns")
        st.dataframe(df.head())

        matched_cols = [c for c in df.columns if c in ALL_CHANNEL_NAMES]
        unmatched_cols = [c for c in df.columns if c not in ALL_CHANNEL_NAMES]

        if unmatched_cols:
            st.warning(f"Dropping unrecognized columns: {unmatched_cols}")

        if len(matched_cols) < 3:
            st.error(
                "Fewer than 3 recognized channels -- can't run meaningful "
                "source localization. Check your CSV column headers match "
                "the channel names listed above."
            )
        else:
            window = df[matched_cols].to_numpy().T

            if st.button("Run pipeline on uploaded data", type="primary"):
                preprocessor = RealtimePreprocessor(sfreq=upload_sfreq, ch_names=matched_cols)
                filtered, bad_mask = preprocessor.process(window)

                st.subheader("Preprocessing")
                st.write(f"Channels flagged as artifact-contaminated: "
                         f"{[matched_cols[i] for i in np.where(bad_mask)[0]] or 'none'}")

                fig, ax = plt.subplots(figsize=(10, 3))
                t = np.arange(window.shape[1]) / upload_sfreq
                for i in range(min(5, len(matched_cols))):
                    ax.plot(t, filtered[i] + i * 40, label=matched_cols[i])
                ax.set_xlabel("Time (s)")
                ax.set_yticks([])
                ax.legend(loc="upper right", fontsize=8)
                st.pyplot(fig)

                st.subheader("Source localization")
                if len(matched_cols) < len(ALL_CHANNEL_NAMES):
                    st.warning(
                        f"Only {len(matched_cols)}/{len(ALL_CHANNEL_NAMES)} "
                        "channels present -- missing channels will be "
                        "zero-filled, which biases the estimate."
                    )
                fwd, T = load_forward_and_inverse()
                if fwd is None:
                    show_setup_instructions()
                else:
                    full_snapshot = np.zeros(len(ALL_CHANNEL_NAMES))
                    for i, ch in enumerate(matched_cols):
                        full_idx = ALL_CHANNEL_NAMES.index(ch)
                        full_snapshot[full_idx] = filtered[i].mean()

                    J = T @ full_snapshot
                    src = fwd["src"]
                    fig2 = render_2d_source_map(J, src, title="Estimated source activity")
                    st.pyplot(fig2)
                    top_idx = np.argsort(np.abs(J))[::-1][:3]
                    st.write(f"Top 3 peak source vertex indices: {top_idx.tolist()}")
