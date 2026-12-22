import sys
from collections import Counter, defaultdict

import numpy as np
from numba import njit

from peaks import get_peaks, HOP, SR

FAN_OUT = 10
MIN_DT = 1
MAX_DT = 64
BITS = 10


@njit(cache=True)
def _make_hashes_kernel(freq, times, fan_out, min_dt, max_dt, bits):
    n = len(times)
    h_out = np.empty(n * fan_out, dtype=np.int32)
    t_out = np.empty(n * fan_out, dtype=np.int32)

    out_i = 0
    start = 0
    shift1 = 2 * bits

    for i in range(n):
        t1 = times[i]
        min_t = t1 + min_dt
        while start < n and times[start] < min_t:
            start += 1

        f1 = freq[i] << shift1
        limit = start + fan_out
        if limit > n:
            limit = n

        for j in range(start, limit):
            dt = times[j] - t1
            if dt > max_dt:
                break
            h_out[out_i] = f1 | (freq[j] << bits) | dt
            t_out[out_i] = t1
            out_i += 1

    return h_out[:out_i], t_out[:out_i]


def make_hashes(freq_idx, time_idx, fan_out=FAN_OUT, min_dt=MIN_DT, max_dt=MAX_DT):
    freq = np.ascontiguousarray(freq_idx, dtype=np.int32)
    times = np.ascontiguousarray(time_idx, dtype=np.int32)
    if len(times) == 0 or fan_out <= 0:
        return []
    h, t1 = _make_hashes_kernel(freq, times, fan_out, min_dt, max_dt, BITS)
    return list(zip(h.tolist(), t1.tolist()))

def fingerprint(path):
    freq_idx, time_idx = get_peaks(path)
    return make_hashes(freq_idx, time_idx)


if __name__ == '__main__':
    song_path, clip_path = sys.argv[1], sys.argv[2]

    song_h, song_t = fingerprint(song_path)
    clip_h, clip_t = fingerprint(clip_path)
    print(f"Song hashes: {len(song_h)}, clip hashes: {len(clip_h)}")

    index = defaultdict(list)
    for h, t in zip(song_h.tolist(), song_t.tolist()):
        index[h].append(t)

    votes = Counter()
    for h, t_clip in zip(clip_h.tolist(), clip_t.tolist()):
        for t_song in index.get(h, ()):
            votes[t_song - t_clip] += 1

    print("Top offsets (seconds into song where the clip starts, votes):")
    for offset, count in votes.most_common(5):
        print(f"  {offset * HOP / SR:7.2f} s  {count}")
