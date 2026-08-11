"""
Full real-time loop:

  BLE acquisition -> preprocessing -> lapse detector (continuous, on
  stable earpiece channels) -> [on trigger] source snapshot -> log +
  visualize.

Run this once your hardware prototype is streaming and you have a trained
lapse-detector classifier (see pipeline/lapse_detector.py) and precomputed
T matrix (see headmodel_build/).

Usage:
    python main_realtime.py --classifier trained_classifier.joblib
"""

import argparse
import asyncio
import os
import time

import joblib
import numpy as np

from headmodel_build.electrode_layout import (
    ALL_CHANNEL_NAMES,
    LAPSE_DETECTOR_CHANNELS,
)
from pipeline.acquisition import BLEStreamer, stream_forever
from pipeline.preprocessing import RealtimePreprocessor
from pipeline.lapse_detector import LapseDetector
from pipeline.source_localize import SourceLocalizer
from pipeline import visualize

SFREQ = 250
WINDOW_SECONDS = 2.0
HOP_SECONDS = 0.5
WINDOW_SAMPLES = int(WINDOW_SECONDS * SFREQ)
HOP_SAMPLES = int(HOP_SECONDS * SFREQ)

OUT_DIR = os.path.join(os.path.dirname(__file__), "headmodel_build", "output")


def build_pipeline(classifier_path):
    preprocessor = RealtimePreprocessor(sfreq=SFREQ, ch_names=ALL_CHANNEL_NAMES)

    detector_channel_indices = [
        ALL_CHANNEL_NAMES.index(ch) for ch in LAPSE_DETECTOR_CHANNELS
    ]
    classifier = joblib.load(classifier_path)
    lapse_detector = LapseDetector(
        classifier=classifier,
        sfreq=SFREQ,
        channel_indices=detector_channel_indices,
    )

    localizer = SourceLocalizer(
        T_matrix_path=os.path.join(OUT_DIR, "T_matrix.npy")
    )

    return preprocessor, lapse_detector, localizer


def make_on_window_callback(preprocessor, lapse_detector, localizer, log_path):
    def on_window(raw_window):
        filtered, bad_mask = preprocessor.process(raw_window)

        if bad_mask.mean() > 0.5:
            # More than half the channels look bad this window -- skip
            # rather than feed garbage into the classifier or inverse
            return

        lapse_triggered = lapse_detector.step(filtered)

        if lapse_triggered:
            timestamp = time.time()
            # Use the mean voltage across the window as the snapshot for
            # the inverse -- swap for a specific sample or peak-power
            # sample if you want finer temporal precision on the snapshot
            V_snapshot = filtered.mean(axis=1)
            J, summary = localizer.localize_and_summarize(V_snapshot)

            print(f"[{timestamp:.2f}] LAPSE DETECTED -- "
                  f"peak source vertices: {summary['peak_vertex_indices']}, "
                  f"amplitudes: {summary['peak_amplitudes']}")

            with open(log_path, "a") as f:
                f.write(f"{timestamp},{summary['peak_vertex_indices']},"
                        f"{summary['peak_amplitudes']}\n")

            # Optional: render a 2D fallback snapshot for a quick look.
            # Uncomment once localizer.src is populated (load the forward
            # solution's src object and pass it in at build_pipeline time).
            # fig = visualize.render_2d_fallback(J, localizer.src)
            # fig.savefig(f"lapse_snapshot_{int(timestamp)}.png")

    return on_window


async def main_async(args):
    preprocessor, lapse_detector, localizer = build_pipeline(args.classifier)
    on_window = make_on_window_callback(
        preprocessor, lapse_detector, localizer, args.log_path
    )

    streamer = BLEStreamer(device_name=args.device_name, sfreq=SFREQ)
    print(f"Connecting to BLE device '{args.device_name}'...")
    await streamer.connect()
    print("Connected. Streaming...")

    try:
        await stream_forever(
            streamer, on_window,
            window_samples=WINDOW_SAMPLES, hop_samples=HOP_SAMPLES,
        )
    except KeyboardInterrupt:
        pass
    finally:
        await streamer.disconnect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classifier", required=True,
                         help="Path to trained lapse-detector classifier (.joblib)")
    parser.add_argument("--device_name", default="AttnMapper")
    parser.add_argument("--log_path", default="lapse_log.csv")
    args = parser.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
