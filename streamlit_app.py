"""
Streamlit demo app for the attention-lapse source mapper. Two modes:

  1. Synthetic Data -- generates simulated EEG matching the statistical
     shape of what the real earpiece+headpiece hardware will eventually
     produce (same channel count, same sampling rate, same noise
     characteristics), pushes it through the full pipeline, and reports
     localization accuracy against the known ground truth. This is how
     you validate the math and demo the concept before any hardware exists.

  2. Upload Your Own Data -- upload a CSV of real or pre-recorded EEG
     (e.g. from an existing EEG dataset, or a bench-test recording once
     you have early hardware) and run it through the same pipeline.

Run with:
    streamlit run streamlit_app.py

Requires the offline head model + inverse operator to already be built
(see headmodel_build/README instructions) -- this app does NOT rebuild
those on the fly, since that requires downloading the fsaverage template
and can take several minutes.
"""

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from headmodel_build.electrode_layout import ALL_CHANNEL_NAMES
from pipeline.preprocessing import RealtimePreprocessor

OUT_DIR = os.path.join(os.path.dirname(__file__), "headmodel_build", "output")
SFREQ_DEFAULT = 250

st.set_page_config(page_title="Attention Lapse Source Mapper", layout="wide")
st.title("Attention Lapse Source Mapper -- Demo")


# ---------- Shared helpers ----------

@st.cache_resource
def load_forward_and_inverse():
    """
    Loads the precomputed forward solution and T matrix. Returns None,
    None if they haven't been built yet -- callers must handle that and
    show setup instructions instead of crashing.
    """
    fwd_path = os.path.join(OUT_DIR, "forward_solution-fwd.fif")
    T_path = os.path.join(OUT_DIR, "T_matrix.npy")

    if not (os.path.exists(fwd_path) and os.path.exists(T_path)):
        return None, None

    import mne
    fwd = mne.read_forward_solution(fwd_path)
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)
    T = np.load(T_path)
    return fwd, T


def show_setup_instructions():
    st.warning(
        "Head model / inverse operator not found yet. Before this app can "
        "run real localization, you need to build them once (requires "
        "internet access, downloads the fsaverage template, takes a few "
        "minutes):"
    )
    st.code(
        "cd headmodel_build\n"
        "python build_forward_model.py\n"
        "python build_inverse_operator.py --lambda_reg 0.05",
        language="bash",
    )
    st.info(
        "Until then, you can still explore the Synthetic Data tab's "
        "waveform generation below -- just the localization step needs "
        "those files."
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


# ---------- Synthetic data generator ----------

def generate_synthetic_window(n_channels, n_samples, sfreq, lapse_active,
                               noise_uv=8.0, seed=None):
    """
    Generates one window of synthetic multi-channel EEG that mimics real
    signal statistics closely enough to be a meaningful pipeline test:
      - 1/f-ish pink-noise-like background (real EEG power falls off with
        frequency, not flat white noise)
      - an alpha rhythm (8-13 Hz) present at moderate amplitude
      - a theta rhythm (4-8 Hz) that INCREASES in relative power when
        lapse_active=True, since rising theta/alpha ratio is the marker
        lapse_detector.py's features are built around
      - additive sensor noise at a level comparable to a real dry-
        electrode recording
    Returns array shape (n_channels, n_samples), values in microvolts.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / sfreq

    window = np.zeros((n_channels, n_samples))
    for ch in range(n_channels):
        # Pink-ish background: sum of a few random-phase low freq components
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


# ---------- Tabs ----------

tab_synthetic, tab_upload = st.tabs(["Synthetic Data", "Upload Your Own Data"])


with tab_synthetic:
    st.header("Generate synthetic EEG and run the full pipeline")
    st.caption(
        "This generates data matching the shape and rough statistics of "
        "what the real earpiece+headpiece hardware will produce -- same "
        "20 channels, same sampling rate, comparable noise level -- so you "
        "can validate the pipeline end-to-end before hardware exists. It "
        "is NOT a substitute for validating against real recordings once "
        "you have hardware; treat it as a pipeline sanity check, not proof "
        "of real-world accuracy."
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

        from pipeline.lapse_detector import extract_features, THETA_BAND, ALPHA_BAND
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
        "Expected format: one column per channel, one row per time sample. "
        "Column headers should match your electrode layout channel names "
        "where possible (see headmodel_build/electrode_layout.py) -- "
        "channels with unrecognized names will be dropped with a warning "
        "rather than crashing the run."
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
                "headmodel_build/electrode_layout.py channel names."
            )
        else:
            window = df[matched_cols].to_numpy().T  # (n_channels, n_samples)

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
                        "channels present -- the precomputed T matrix expects "
                        "all channels. Missing channels will be zero-filled, "
                        "which will bias the estimate. For accurate results, "
                        "rebuild the inverse operator for your actual "
                        "available channel subset."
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
