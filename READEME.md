# Audio Fingerprinting (Shazam Clone)

A lightweight, fast Python implementation of a Shazam-style audio fingerprinting and recognition system. It extracts spectrogram peaks, hashes anchor–target peak pairs, stores fingerprints in SQLite, and identifies short audio clips by matching time-offset alignment votes.

## How It Works

1. **Spectrogram & Peak Picking (`peaks.py`)**
    - Loads audio as mono float32 resampled to **9000 Hz** (using `soundfile` + `soxr`, falling back to `librosa` for formats like `.m4a`).
    - Computes a log-magnitude STFT spectrogram (`N_FFT = 1024`, 50% overlap / `HOP = 512`) with a periodic Hann window and fixed dB reference.
    - Applies a rectangular local maximum filter (`15` freq bins × `10` time frames), filters by `THRESHOLD_DB`, and caps density at **30 peaks/second** (keeping the loudest peaks per second).

2. **Combinatorial Hashing (`hashing.py`)**
    - Pairs each anchor peak with up to `FAN_OUT = 10` subsequent target peaks within a time window of `MIN_DT = 1` to `MAX_DT = 64` frames (~3.6 seconds).
    - Packs each pair into a 30-bit integer hash (`10` bits per field):
        ```
        (freq_anchor << 20) | (freq_target << 10) | (time_target - time_anchor)
        ```
    - Returns `(hash, anchor_time)` tuples.

3. **Indexing & Matching (`shazam.py`)**
    - Stores songs and fingerprints in a local SQLite database (`shazam.db`).
    - Uses `ProcessPoolExecutor` to fingerprint new songs in parallel and builds a covering index (`idx_cover` on `(hash, song_id, offset)`) after bulk inserts for fast lookups.
    - Matches a query clip by joining its hashes against the database, grouping by `(song_id, f.offset - c.t)` to count time-aligned offset votes.
    - Declares a match if the top song has at least `MIN_VOTES = 10` votes and at least `MIN_RATIO = 2.0`× the votes of the runner-up.

4. **Noise Robustness Testing (`noise.py`)**
    - Generates copies of an audio clip with additive white noise at specified signal-to-noise ratios (SNR in dB).
    - Can sweep across multiple SNR levels (`20, 10, 5, 0, -5, -10 dB`) and test recognition accuracy with `shazam.identify`.

---

## Requirements

**Core dependencies:**

- Python 3.8+
- `numpy`
- `soundfile`
- `soxr`

**Optional dependencies:**

- `librosa` (needed only for formats `soundfile` cannot read, such as `.m4a`, and for plotting)
- `matplotlib` (needed only for `peaks.py` spectrogram visualization)

Install via pip:

```bash
pip install numpy soundfile soxr
# Optional:
pip install librosa matplotlib
```
