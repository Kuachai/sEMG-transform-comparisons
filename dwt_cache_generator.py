# Cache five-level wavelet coefficients for Hyser HD-sEMG recordings.

import csv
from pathlib import Path

import numpy as np
import pywt
import wfdb

# Hyser dataset location and recording selection
# Update this path to the local Hyser dataset directory.
DATASET_PATH = Path("C:/Data/pr_dataset")
NUM_FOLDERS = 40
TASK_TYPES = ("dynamic",)
SIGNAL_TYPE = "preprocess"
FS = 2048
EMG_CHANNELS = 256

# Skip the first 250 ms, then use 250 ms windows with 50% overlap.
REMOVE_FIRST_SAMPLES = 512
EMG_WINDOW = 512
EMG_HOP = 256
WAVELET = "db4"

DWT_LEVEL = 5
DWT_MODE = "symmetric"
CACHE_DTYPE = np.float32

CACHE_DIR = DATASET_PATH.parent / "pr_wavelet_cache" / f"{WAVELET}_dwt5_symmetric_v1"
MANIFEST = CACHE_DIR / "manifest.csv"

# Calculate the band lengths with the same boundary handling used for the recordings.
COEFF_LENGTHS = [
    len(c)
    for c in pywt.wavedec(
        np.zeros(EMG_WINDOW, dtype=CACHE_DTYPE),
        WAVELET,
        mode=DWT_MODE,
        level=DWT_LEVEL,
    )
]
INPUT_SHAPE = (16, 16, sum(COEFF_LENGTHS))

# Arrange the four electrode grids and convert one-based channel numbers to NumPy indices.
tile = np.arange(64, 0, -1).reshape(8, 8)
CHANNEL_LAYOUT = (
    np.block(
        [
            [tile, tile + 128],
            [tile + 64, tile + 192],
        ]
    ).astype(np.int32)
    - 1
)


# Match each recording to its gesture label and destination file.
def index_recordings():
    folders = sorted(
        (p for p in DATASET_PATH.glob("subject*_session*") if p.is_dir()),
        key=lambda p: (p.name.split("_")[1], p.name.split("_")[0]),
    )

    rows = []
    for folder in folders[:NUM_FOLDERS]:
        subject, session = folder.name.split("_")
        for task in TASK_TYPES:
            label_file = folder / f"label_{task}.txt"
            labels = np.loadtxt(label_file, dtype=int, delimiter=",").ravel()
            headers = sorted(
                folder.glob(f"{task}_{SIGNAL_TYPE}_sample*.hea"),
                key=lambda p: int(p.stem.rsplit("sample", 1)[1]),
            )
            for header in headers:
                # Sample numbers in the filenames start at 1. Label indices start at 0.
                sample = int(header.stem.rsplit("sample", 1)[1])
                if not 1 <= sample <= len(labels):
                    raise ValueError(f"No label for {header.name} in {label_file}")
                rows.append(
                    {
                        "subject": subject,
                        "session": session,
                        "task": task,
                        "sample": sample,
                        "gesture": int(labels[sample - 1]),
                        "source": str(header.with_suffix("")),
                        "cache_path": str(CACHE_DIR / folder.name / (header.stem + ".npy")),
                    }
                )
    return rows


# Count complete windows from the header without loading the signal.
def expected_window_count(source):
    with open(source + ".hea", encoding="utf-8") as f:
        fields = f.readline().split()
    try:
        signal_length = int(fields[3])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid recording length in {source}.hea") from exc
    usable = signal_length - REMOVE_FIRST_SAMPLES
    if usable < EMG_WINDOW:
        raise ValueError(f"Recording too short for one EMG window after trimming: {source}")
    return 1 + (usable - EMG_WINDOW) // EMG_HOP


# Process each electrode along the time axis, then restore the spatial grid.
def compute_features(source):
    header = wfdb.rdheader(source)
    rec = wfdb.rdrecord(source, sampfrom=REMOVE_FIRST_SAMPLES, sampto=header.sig_len)
    x = np.asarray(rec.p_signal, dtype=np.float32)

    features = []
    for start in range(0, len(x) - EMG_WINDOW + 1, EMG_HOP):
        segment = x[start : start + EMG_WINDOW]

        coeffs = pywt.wavedec(
            segment,
            wavelet=WAVELET,
            mode=DWT_MODE,
            level=DWT_LEVEL,
            axis=0,
        )

        # Keep all bands in PyWavelets order (A5, D5, D4, D3, D2, D1).
        by_channel = np.concatenate(coeffs, axis=0).T

        tensor = by_channel[CHANNEL_LAYOUT]
        features.append(tensor.astype(CACHE_DTYPE, copy=False))

    return np.stack(features)


def main():
    rows = index_recordings()
    if not rows:
        raise FileNotFoundError(f"No matching recordings in {DATASET_PATH}. Check DATASET_PATH.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Destination: {CACHE_DIR}", flush=True)
    print(f"Recordings: {len(rows)}", flush=True)
    print(f"Coefficient lengths [cA5, cD5, cD4, cD3, cD2, cD1]: {COEFF_LENGTHS}")
    print(f"CNN input shape: {INPUT_SHAPE}", flush=True)

    created = reused = 0
    for i, row in enumerate(rows, 1):
        target = Path(row["cache_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = expected_window_count(row["source"])
        reusable = False

        # Reuse a cache file only if its shape and data type match this configuration.
        if target.exists():
            try:
                cached = np.load(target, mmap_mode="r", allow_pickle=False)
                reusable = cached.dtype == CACHE_DTYPE and cached.shape == (expected, *INPUT_SHAPE)
                del cached
            except (ValueError, OSError, EOFError):
                reusable = False
        if reusable:
            reused += 1
        else:
            features = compute_features(row["source"])

            # Finish writing the temporary array before replacing the destination.
            partial = target.with_suffix(".partial.npy")
            np.save(partial, features)

            partial.replace(target)
            created += 1
        row["window_count"] = expected
        if i % 50 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} | computed={created} | reused={reused}", flush=True)

    columns = ("subject", "session", "task", "sample", "gesture", "cache_path", "window_count")

    # Publish the manifest after all recordings have been processed.
    partial = MANIFEST.with_suffix(".partial.csv")
    with partial.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: r[k] for k in columns} for r in rows)
    partial.replace(MANIFEST)
    print(f"Done: {MANIFEST}")


if __name__ == "__main__":
    main()
