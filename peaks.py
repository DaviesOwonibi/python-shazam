import numpy as np
import soundfile as sf
import soxr
from numba import njit
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft

SR = 9000
N_FFT = 1024
HOP = N_FFT // 2  # 50% overlap
NEIGHBORHOOD = (15, 10)  # (freq bins, time frames)
THRESHOLD_DB = 0
MAX_PEAKS_PER_SEC = 30

# Precompute periodic Hann window once in float32 to prevent float64 upcasts
WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


def load_audio(path, resample_quality='MQ'):
    """Load a file as mono float32 at SR."""
    try:
        data, native_sr = sf.read(path, dtype='float32', always_2d=True)
    except sf.LibsndfileError:
        import librosa
        return librosa.load(
            path, mono=True, sr=SR, res_type=f'soxr_{resample_quality.lower()}'
        )[0]

    arr = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1)
    if native_sr != SR:
        length = int(np.ceil(len(arr) * SR / native_sr))
        arr = soxr.resample(arr, native_sr, SR, quality=resample_quality)
        if len(arr) > length:
            arr = arr[:length]
        elif len(arr) < length:
            arr = np.pad(arr, (0, length - len(arr)))
    return arr


def compute_power(path):
    """Return (power_spec, duration) with power_spec shaped (time, freq) float32."""
    arr = load_audio(path)
    padded = np.pad(arr, N_FFT // 2)
    frames = sliding_window_view(padded, N_FFT)[::HOP]

    D = rfft(frames * WINDOW, axis=1)  # stays float32 -> complex64 in SciPy
    P = D.real * D.real
    P += D.imag * D.imag
    return P, len(arr) / SR


def compute_spectrogram(path):
    """Load audio and return (S_db, duration) shaped (freq, time) for plotting."""
    P, duration = compute_power(path)
    S_db = 10.0 * np.log10(np.maximum(P, np.float32(1e-10))).T
    return S_db, duration


@njit(cache=True, nogil=True)
def _find_peaks_2d(S, thresh, freq_w, time_w):
    """Find local maxima > thresh on a C-contiguous (time, freq) float32 array."""
    n_t, n_f = S.shape
    hf_lo = freq_w // 2
    hf_hi = (freq_w - 1) // 2
    ht_lo = time_w // 2
    ht_hi = (time_w - 1) // 2

    cap = max(n_t * 32, 1024)
    f_out = np.empty(cap, dtype=np.int32)
    t_out = np.empty(cap, dtype=np.int32)
    v_out = np.empty(cap, dtype=np.float32)
    count = 0

    for t in range(n_t):
        t_lo = t - ht_lo
        if t_lo < 0:
            t_lo = 0
        t_hi = t + ht_hi + 1
        if t_hi > n_t:
            t_hi = n_t

        row = S[t]
        for f in range(n_f):
            val = row[f]
            if val <= thresh:
                continue

            # Reject slope bins immediately using the 4 direct neighbors
            if f > 0 and row[f - 1] > val:
                continue
            if f + 1 < n_f and row[f + 1] > val:
                continue
            if t > 0 and S[t - 1, f] > val:
                continue
            if t + 1 < n_t and S[t + 1, f] > val:
                continue

            f_lo = f - hf_lo
            if f_lo < 0:
                f_lo = 0
            f_hi = f + hf_hi + 1
            if f_hi > n_f:
                f_hi = n_f

            is_peak = True
            for ff in range(f_lo, f_hi):
                if row[ff] > val:
                    is_peak = False
                    break
            if not is_peak:
                continue

            for tt in range(t_lo, t_hi):
                if tt == t:
                    continue
                other = S[tt]
                for ff in range(f_lo, f_hi):
                    if other[ff] > val:
                        is_peak = False
                        break
                if not is_peak:
                    break

            if is_peak:
                if count == cap:
                    new_cap = cap * 2
                    f_new = np.empty(new_cap, dtype=np.int32)
                    t_new = np.empty(new_cap, dtype=np.int32)
                    v_new = np.empty(new_cap, dtype=np.float32)
                    f_new[:cap] = f_out
                    t_new[:cap] = t_out
                    v_new[:cap] = v_out
                    f_out, t_out, v_out = f_new, t_new, v_new
                    cap = new_cap
                f_out[count] = f
                t_out[count] = t
                v_out[count] = val
                count += 1

    return f_out[:count], t_out[:count], v_out[:count]


def _cap_per_second(freq_idx, time_idx, vals, max_per_sec):
    """Keep the top max_per_sec peaks per second while preserving (time, freq) order."""
    n = len(time_idx)
    if n == 0 or max_per_sec <= 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty

    sec = (time_idx * HOP) // SR
    splits = np.flatnonzero(sec[1:] != sec[:-1]) + 1
    starts = np.empty(len(splits) + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = splits
    ends = np.empty_like(starts)
    ends[:-1] = splits
    ends[-1] = n

    chunks = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        if e - s <= max_per_sec:
            chunks.append(np.arange(s, e, dtype=np.int32))
        else:
            top = np.argpartition(vals[s:e], (e - s) - max_per_sec)[-max_per_sec:]
            top.sort()
            chunks.append(top.astype(np.int32) + s)

    keep = np.concatenate(chunks)
    return freq_idx[keep], time_idx[keep]


def _pick_peaks_tf(S_tf, thresh, max_per_sec):
    freq_idx, time_idx, vals = _find_peaks_2d(
        S_tf, np.float32(thresh), NEIGHBORHOOD[0], NEIGHBORHOOD[1]
    )
    return _cap_per_second(freq_idx, time_idx, vals, max_per_sec)


def pick_peaks(S_db, threshold_db=THRESHOLD_DB, max_per_sec=MAX_PEAKS_PER_SEC):
    """Return (freq_idx, time_idx) as int32 arrays from a (freq, time) dB spectrogram."""
    S_tf = np.ascontiguousarray(S_db.T, dtype=np.float32)
    return _pick_peaks_tf(S_tf, threshold_db, max_per_sec)


def get_peaks(path):
    """Fast path for songs and query clips: skips sqrt, log10, and transpose."""
    P, _ = compute_power(path)
    thresh_power = 10.0 ** (THRESHOLD_DB / 10.0)
    return _pick_peaks_tf(P, thresh_power, MAX_PEAKS_PER_SEC)


def plot_peaks(path):
    import librosa.display as display
    import matplotlib.pyplot as plt

    P, duration = compute_power(path)
    thresh_power = 10.0 ** (THRESHOLD_DB / 10.0)
    freq_idx, time_idx = _pick_peaks_tf(P, thresh_power, MAX_PEAKS_PER_SEC)

    S_db = 10.0 * np.log10(np.maximum(P, np.float32(1e-10))).T
    print(f"Duration: {duration:.1f} s, spectrogram shape: {S_db.shape}")
    print("dB percentiles (50, 90, 99):", np.percentile(S_db, [50, 90, 99]).round(1))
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
