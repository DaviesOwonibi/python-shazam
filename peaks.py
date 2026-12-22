import numpy as np
import soundfile as sf
import soxr
from numpy.lib.stride_tricks import sliding_window_view

SR = 9000
N_FFT = 1024
HOP = N_FFT // 2  # 50% overlap
NEIGHBORHOOD = (15, 10)  # (freq bins, time frames)
THRESHOLD_DB = 0  # fixed reference now, so tune this from the percentile printout
MAX_PEAKS_PER_SEC = 30


def load_audio(path):
    """Load a file as mono float32 at SR."""
    try:
        data, native_sr = sf.read(path, dtype='float32', always_2d=True)
    except sf.LibsndfileError:
        # Formats soundfile can't read (e.g. m4a): use the slower librosa loader
        import librosa
        return librosa.load(path, mono=True, sr=SR)[0]
    arr = data.mean(axis=1)
    if native_sr != SR:
        length = int(np.ceil(len(arr) * SR / native_sr))
        arr = soxr.resample(arr, native_sr, SR, quality='HQ')[:length]
        arr = np.pad(arr, (0, length - len(arr)))
    return arr


def compute_spectrogram(path):
    """Load audio and return a log-magnitude spectrogram with a fixed dB reference."""
    arr = load_audio(path)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic Hann
    frames = sliding_window_view(np.pad(arr, N_FFT // 2), N_FFT)[::HOP]
    D = np.fft.rfft(frames * window, axis=1).T.astype(np.complex64)
    S_db = 20 * np.log10(np.maximum(np.abs(D), 1e-5))
    return S_db, len(arr) / SR


def max_filter(S, size):
    """Rectangular maximum filter, padded with -inf at the edges."""
    for axis, width in enumerate(size):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (width // 2, (width - 1) // 2)
        padded = np.pad(S, pad, constant_values=-np.inf)
        S = sliding_window_view(padded, width, axis=axis).max(axis=-1)
    return S


def pick_peaks(S_db, threshold_db=THRESHOLD_DB, max_per_sec=MAX_PEAKS_PER_SEC):
    """Return (freq_idx, time_idx) of spectrogram peaks, sorted by time."""
    local_max = max_filter(S_db, NEIGHBORHOOD)
    freq_idx, time_idx = np.nonzero((S_db == local_max) & (S_db > threshold_db))

    # Cap per second: sort by (second, loudest first), keep the first N of each
    sec = time_idx * HOP // SR
    order = np.lexsort((-S_db[freq_idx, time_idx], sec))
    sorted_sec = sec[order]
    rank = np.arange(len(order)) - np.searchsorted(sorted_sec, sorted_sec)
    keep = order[rank < max_per_sec]
    freq_idx, time_idx = freq_idx[keep], time_idx[keep]

    # Sort by time (then frequency) for the pairing step
    order = np.lexsort((freq_idx, time_idx))
    return freq_idx[order], time_idx[order]


def get_peaks(path):
    """The one function used for both songs and query clips."""
    S_db, _ = compute_spectrogram(path)
    return pick_peaks(S_db)


def plot_peaks(path):
    # Imported here so that adding and identifying songs never loads matplotlib
    import librosa.display as display
    import matplotlib.pyplot as plt

    S_db, duration = compute_spectrogram(path)
    print(f"Duration: {duration:.1f} s, spectrogram shape: {S_db.shape}")
    print("dB percentiles (50, 90, 99):", np.percentile(S_db, [50, 90, 99]).round(1))

    freq_idx, time_idx = pick_peaks(S_db)
    print(f"Peaks kept: {len(time_idx)} ({len(time_idx) / duration:.1f} per second)")

    plt.figure(figsize=(12, 6))
    display.specshow(S_db, sr=SR, hop_length=HOP,
                     x_axis='time', y_axis='log', cmap='magma')
    plt.scatter(time_idx * HOP / SR, freq_idx * SR / N_FFT,
                s=10, c='cyan', marker='o', edgecolors='white',
                linewidths=0.5, label='peaks')
    plt.colorbar(format='%+2.0f dB')
    plt.legend()
    plt.title('Spectrogram with selected peaks')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    plot_peaks('RIP.wav')
