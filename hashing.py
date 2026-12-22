import sys
from collections import Counter, defaultdict

import numpy as np

from peaks import get_peaks, HOP, SR

FAN_OUT = 10   # max pairs per anchor
MIN_DT = 1     # frames; skip peaks in the same frame as the anchor
MAX_DT = 64    # frames; 64 * 512 / 9000 is about 3.6 s
BITS = 10      # bits per field: freq bins go up to 512, dt up to 64


def make_hashes(freq_idx, time_idx, fan_out=FAN_OUT, min_dt=MIN_DT, max_dt=MAX_DT):
    """Pair each anchor peak with later peaks in its target zone.

    Expects peaks sorted by time and min_dt >= 1.
    Returns a list of (hash, anchor_time) tuples.
    """
    freq = np.asarray(freq_idx, dtype=np.int64)
    times = np.asarray(time_idx, dtype=np.int64)

    # Each anchor's targets are one contiguous run: peaks[start:start + count]
    start = np.searchsorted(times, times + min_dt, side='left')
    end = np.searchsorted(times, times + max_dt, side='right')
    count = np.minimum(end - start, fan_out)

    anchor = np.repeat(np.arange(len(times)), count)
    first = np.cumsum(count) - count  # where each anchor's pairs begin
    target = start[anchor] + np.arange(len(anchor)) - first[anchor]

    t1 = times[anchor]
    h = (freq[anchor] << (2 * BITS)) | (freq[target] << BITS) | (times[target] - t1)

    # tolist() gives plain Python ints, which sqlite3 needs
    return list(zip(h.tolist(), t1.tolist()))


def fingerprint(path):
    """Same path for songs and query clips."""
    freq_idx, time_idx = get_peaks(path)
    return make_hashes(freq_idx, time_idx)


if __name__ == '__main__':
    # python hashing.py song.wav clip.wav
    song_path, clip_path = sys.argv[1], sys.argv[2]

    song_hashes = fingerprint(song_path)
    clip_hashes = fingerprint(clip_path)
    print(f"Song hashes: {len(song_hashes)}, clip hashes: {len(clip_hashes)}")

    index = defaultdict(list)
    for h, t in song_hashes:
        index[h].append(t)

    votes = Counter()
    for h, t_clip in clip_hashes:
        for t_song in index.get(h, ()):
            votes[t_song - t_clip] += 1

    print("Top offsets (seconds into song where the clip starts, votes):")
    for offset, count in votes.most_common(5):
        print(f"  {offset * HOP / SR:7.2f} s  {count}")
