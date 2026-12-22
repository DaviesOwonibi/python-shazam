import os
import re
import time
import requests
from rapidfuzz import fuzz, process

LRCLIB_BASE = "https://lrclib.net/api"
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "local-shazam-lyrics/1.0"})

_WHISPER_MODEL = None


def init_lyrics_table(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lyrics (
            song_id INTEGER PRIMARY KEY,
            text TEXT NOT NULL,
            source TEXT NOT NULL
        )
        """
    )
    conn.commit()


def normalize_text(text):
    """Lowercase, strip [Chorus]/[00:12.34] tags and punctuation, keep apostrophes."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return " ".join(text.split())


def parse_artist_title(label):
    """Parse 'Artist feat. Guest - Title (feat. X)' cleanly without eating '(I Went Deaf)' or 'B.B.B.'."""
    stem = re.sub(
        r"\.(?:wav|mp3|m4a|flac|ogg|aac|opus|wma)$", "", label, flags=re.IGNORECASE
    ).strip()

    if " - " in stem:
        artist, title = stem.split(" - ", 1)
    else:
        artist, title = "", stem

    artist = re.split(
        r"\s+(?:feat\.?|ft\.?|featuring)\b", artist, maxsplit=1, flags=re.IGNORECASE
    )[0].strip()
    title = re.sub(
        r"\s*[\(\[]\s*(?:feat\.?|ft\.?|featuring)\b[^\)\]]*[\)\]]",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip()
    return artist, title


def _extract_lyrics(record):
    if not record or record.get("instrumental"):
        return None
    plain = record.get("plainLyrics") or ""
    if plain.strip():
        return normalize_text(plain)
    synced = record.get("syncedLyrics") or ""
    if synced.strip():
        return normalize_text(synced)
    return None


def fetch_lrclib(artist, title):
    """Try LRCLIB exact lookup first, then a guarded search fallback."""
    try:
        if artist:
            r = _SESSION.get(
                f"{LRCLIB_BASE}/get",
                params={"artist_name": artist, "track_name": title},
                timeout=8,
            )
            if r.status_code == 200:
                lyrics = _extract_lyrics(r.json())
                if lyrics:
                    return lyrics

        q = f"{artist} {title}".strip()
        r = _SESSION.get(f"{LRCLIB_BASE}/search", params={"q": q}, timeout=8)
        if r.status_code == 200:
            target_title = normalize_text(title)
            target_artist = normalize_text(artist)
            for rec in r.json():
                rec_title = normalize_text(rec.get("trackName") or "")
                rec_artist = normalize_text(rec.get("artistName") or "")
                # Guard against grabbing an unrelated track for leaks/unreleased songs
                if fuzz.ratio(target_title, rec_title) < 80:
                    continue
                if target_artist and fuzz.partial_ratio(target_artist, rec_artist) < 70:
                    continue
                lyrics = _extract_lyrics(rec)
                if lyrics:
                    return lyrics
    except (requests.RequestException, ValueError):
        return None
    return None


def _get_whisper(model_size="base.en"):
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel

        kwargs = dict(
            device="cpu",
            compute_type="int8",
            cpu_threads=min(os.cpu_count() or 4, 8),
        )
        try:
            _WHISPER_MODEL = WhisperModel(model_size, local_files_only=True, **kwargs)
        except (OSError, ValueError, RuntimeError):
            print(f"Downloading Whisper model '{model_size}' (one-time)...")
            _WHISPER_MODEL = WhisperModel(model_size, **kwargs)
    return _WHISPER_MODEL

def _load_16k_mono(path):
    """Decode audio to a contiguous 1D mono float32 array at 16 kHz for Whisper."""
    import numpy as np
    import soundfile as sf

    target_sr = 16000
    try:
        data, native_sr = sf.read(path, dtype="float32", always_2d=True)
        arr = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1)
        if native_sr != target_sr:
            import soxr
            arr = soxr.resample(arr, native_sr, target_sr, quality="MQ")
    except sf.LibsndfileError:
        import librosa
        arr, _ = librosa.load(path, sr=target_sr, mono=True)

    return np.ascontiguousarray(arr, dtype=np.float32)


def collapse_repeats(text, max_ngram=4, trigger_at=3):
    """Collapse runaway consecutive loops (3+ in a row) down to a single copy."""
    words = text.split()
    for n in range(1, max_ngram + 1):
        out = []
        i = 0
        while i < len(words):
            chunk = words[i : i + n]
            if len(chunk) == n:
                reps = 1
                while words[i + reps * n : i + (reps + 1) * n] == chunk:
                    reps += 1
                if reps >= trigger_at:
                    out.extend(chunk)
                    i += reps * n
                    continue
            out.append(words[i])
            i += 1
        words = out
    return " ".join(words)


def transcribe_audio(path, model_size="base.en", language="en", max_seconds=15):
    audio = _load_16k_mono(path)
    if len(audio) == 0:
        return ""
    if max_seconds:
        audio = audio[: 16000 * max_seconds]

    model = _get_whisper(model_size)
    segments, _ = model.transcribe(
        audio,
        language=language,
        beam_size=1,
        temperature=(0.0, 0.2, 0.4),
        compression_ratio_threshold=2.4,
        repetition_penalty=1.05,
        without_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=False,
    )
    return collapse_repeats(normalize_text(" ".join(seg.text for seg in segments)))

def index_song_lyrics(conn, song_id, label, audio_path=None, allow_whisper=False):
    """Fetch/transcribe lyrics for one song and store them. Returns status string."""
    row = conn.execute(
        "SELECT source FROM lyrics WHERE song_id = ?", (song_id,)
    ).fetchone()
    if row and (row[0] in ("lrclib", "whisper", "manual") or not allow_whisper):
        return f"skipped ({row[0]})"

    artist, title = parse_artist_title(label)
    text = fetch_lrclib(artist, title)
    if text:
        conn.execute(
            "INSERT OR REPLACE INTO lyrics (song_id, text, source) VALUES (?, ?, ?)",
            (song_id, text, "lrclib"),
        )
        conn.commit()
        time.sleep(0.2)  # stay polite to LRCLIB
        return "lrclib"

    if allow_whisper and audio_path:
        text = transcribe_audio(audio_path)
        source = "whisper" if text else "none"
        conn.execute(
            "INSERT OR REPLACE INTO lyrics (song_id, text, source) VALUES (?, ?, ?)",
            (song_id, text, source),
        )
        conn.commit()
        return source

    conn.execute(
        "INSERT OR REPLACE INTO lyrics (song_id, text, source) VALUES (?, ?, ?)",
        (song_id, "", "none"),
    )
    conn.commit()
    return "missing"


def match_lyrics(conn, query_text, top_k=5, score_cutoff=60):
    """Return [(song_id, score), ...] using partial_ratio pre-filter + hybrid rescore."""
    if len(query_text.split()) < 3:
        return []

    rows = conn.execute(
        "SELECT song_id, text FROM lyrics WHERE source != 'none' AND text != ''"
    ).fetchall()
    if not rows:
        return []

    choices = {song_id: text for song_id, text in rows}
    # C++ batch partial_ratio pre-filter keeps things fast and enforces word order
    raw = process.extract(
        query_text,
        choices,
        scorer=fuzz.partial_ratio,
        limit=max(top_k * 3, 15),
        score_cutoff=max(score_cutoff - 10, 0),
    )

    # Blend in token_set_ratio slightly to forgive a skipped line or misheard word
    rescored = []
    for text, partial, song_id in raw:
        score = 0.75 * partial + 0.25 * fuzz.token_set_ratio(query_text, text)
        if score >= score_cutoff:
            rescored.append((song_id, round(score, 1)))

    rescored.sort(key=lambda x: x[1], reverse=True)
    return rescored[:top_k]
