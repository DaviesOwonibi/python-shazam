import sys

import numpy as np
import soundfile as sf


def add_noise(in_path, out_path, snr_db, seed=0):
    """Write a copy of in_path with white noise added at the given signal-to-noise ratio (dB).

    Higher snr_db means quieter noise. 0 dB means the noise has the same power as the signal.
    """
    x, sr = sf.read(in_path, dtype='float32')   # shape (n,) or (n, channels)
    rng = np.random.default_rng(seed)

    signal_power = np.mean(x ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=x.shape).astype('float32')

    y = np.clip(x + noise, -1.0, 1.0)
    sf.write(out_path, y, sr)
    return out_path


if __name__ == '__main__':
    # python noise.py clip.wav noisy.wav 10    -> write one noisy file
    # python noise.py clip.wav                 -> sweep SNR levels and run identify on each
    if len(sys.argv) == 4:
        add_noise(sys.argv[1], sys.argv[2], float(sys.argv[3]))
        print(f"Wrote {sys.argv[2]}")
    else:
        from shazam import connect, identify

        clip = sys.argv[1]
        conn = connect()
        for snr in (20, 10, 5, 0, -5, -10):
            noisy = add_noise(clip, f'noisy_{snr}dB.wav', snr)
            print(f"SNR {snr} dB")
            result = identify(conn, noisy)
            if result is None:
                print("  -> No match")
            else:
                title, start, best, second = result
                print(f"  -> {title} at {start:.1f} s ({best} votes vs {second})")
