# Hand Gesture Recognition from High-Density Surface EMG

This project uses a lightweight ResNet-18 to classify 34 hand gestures from 256 channels of forearm muscle activity. It compares two ways to represent the same 250 ms signal windows while preserving the 16 × 16 electrode layout.

- **Short-time Fourier transform (STFT)** uses 64 frequency bins from each of three overlapping frames per electrode.
- **Discrete wavelet transform (DWT)** uses the root mean square (RMS) of five wavelet bands per electrode. The study compares three wavelets, `db4`, `bior3.3`, and `sym2`.

## Setup

1. Download and extract the `pr_dataset` folder from the [Hyser dataset on PhysioNet](https://www.physionet.org/content/hd-semg/2.0.0/).
2. In all four scripts, set `DATASET_PATH` to the folder containing the subject and session directories. For example, use `DATASET_PATH = Path("C:/Data/pr_dataset")`.
3. Install the Python dependencies in your environment.

```bash
python -m pip install numpy matplotlib tensorflow wfdb PyWavelets
```

## Run the project

Run the commands from the repository root. Each pair runs independently. The first script saves the transformed recordings as NumPy arrays and creates a CSV manifest. The second reads that cache, trains the model, and evaluates it across six folds.

### STFT baseline

```bash
python stft_cache_generator.py
python stft_resnet.py
```

### DWT experiments

Both scripts default to `db4`.

```bash
python dwt_cache_generator.py
python dwt_resnet.py
```

To test another wavelet, update both scripts using the table below, then rerun the DWT commands. Set `WAVELET` in the generator and change the last folder in `CACHE_DIR` in the trainer.

| WAVELET | Cache folder | Trainer settings |
| --- | --- | --- |
| `db4` | `db4_dwt5_symmetric_v1` | Default 544 coefficients |
| `bior3.3` | `bior3.3_dwt5_symmetric_v1` | Same settings as `db4` |
| `sym2` | `sym2_dwt5_symmetric_v1` | Use the commented 523-coefficient values for both `CACHED_INPUT_SHAPE` and `BANDS` |

The scripts create `pr_stft_cache` and `pr_wavelet_cache` alongside `pr_dataset`. Each trainer saves the models, CSV results, learning curves, and confusion matrix under the selected cache folder.

## Results

The experiment used dynamic gestures from 20 participants in session 1. The table shows mean test accuracy across six subject-dependent folds. Each recording stayed in one fold, so training and testing used different recordings from the same participants.

| Representation | Features per window | Window accuracy | Recording accuracy |
| --- | ---: | ---: | ---: |
| STFT | 49,152 | 90.95% | 96.23% |
| DWT – db4 | 1,280 | 90.59% | 95.85% |
| DWT – bior3.3 | 1,280 | 91.11% | 96.03% |
| **DWT – sym2** | **1,280** | **91.86%** | **96.45%** |

Window accuracy scores each 250 ms window separately. Recording accuracy uses the gesture with the highest average predicted probability across all windows in a recording.

**The sym2 model achieved the highest mean recording accuracy at 96.45%**, compared with 96.23% for STFT. All three DWT models used **97.4% fewer input features** than the STFT model.
