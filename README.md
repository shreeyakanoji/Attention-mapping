# Attention Lapse Source Mapper

Real-time, non-invasive attention-lapse detection with distributed cortical
source localization (sLORETA-family, precomputed linear inverse operator).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Build order

1. `headmodel_build/build_forward_model.py` — builds the head model + lead
   field matrix L for your electrode layout (run once).
2. `headmodel_build/build_inverse_operator.py` — builds the smoothness-
   regularized inverse operator T = (LᵀL + λW)⁻¹Lᵀ and saves it to disk
   (run once, or whenever electrode layout / λ changes).
3. `tests/test_simulation.py` — simulates a known cortical source, verifies
   T correctly recovers it. Run this before touching hardware.
4. `main_realtime.py` — the live loop: acquisition → preprocessing → lapse
   detection → source snapshot → visualization.
5. `streamlit_app.py` — a browser-based demo with two modes: generate
   synthetic EEG (no hardware needed) and run the full pipeline on it, or
   upload a CSV of real/pre-recorded data and run the pipeline on that.
   Run with `streamlit run streamlit_app.py`.

## Repo structure

```
firmware/                  ESP32 C++ firmware for ADS1299 AFE + BLE streaming
headmodel_build/           Offline, run-once: head model, lead field, T matrix
  build_forward_model.py
  build_inverse_operator.py
  electrode_layout.py      Your earpiece+headpiece channel positions
pipeline/
  acquisition.py           BLE client -> buffered multi-channel stream
  preprocessing.py         Bandpass/notch filtering, artifact rejection
  lapse_detector.py        Spectral features + classifier, trigger logic
  source_localize.py       J = T @ V, the single-matrix-multiply inverse
  visualize.py             Cortical heatmap rendering
tests/
  test_simulation.py       End-to-end validation on synthetic data
main_realtime.py           Ties the full pipeline together
requirements.txt
```

## Electrode count

Designed for 20 channels: 8 earpiece (4 per ear: concha x2, canal x1,
mastoid x1) + 12 headpiece band (Fp1/Fp2, F7/F8, T7/T8, plus 4 parietal/
central points). Edit `headmodel_build/electrode_layout.py` to match your
actual build.
