import os
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

from hashing import fingerprint
from lyrics import init_lyrics_table, index_song_lyrics, match_lyrics, transcribe_audio
from peaks import HOP, SR

DB_PATH = 'shazam.db'
AUDIO_EXTS = ('wav', 'mp3', 'flac', 'ogg', 'm4a')

MIN_VOTES = 10      # winner needs at least this many aligned hashes
MIN_RATIO = 2.0     # and at least this many times the runner-up song
LYRIC_MIN_SCORE = 55

SCHEMA = """
CREATE TABLE IF NOT EXISTS songs (
    id INTEGER PRIMARY KEY,
    title TEXT UNIQUE
);
CREATE TABLE IF NOT EXISTS fingerprints (
    hash INTEGER,
    song_id INTEGER,
    offset INTEGER
);
"""

USAGE = (
    "Usage:\n"
    "  python shazam.py add <folder>\n"
    "  python shazam.py id <clip> [--lyrics]\n"
    "  python shazam.py lyrics [<folder> --transcribe]"
)


def connect(path=DB_PATH):
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    init_lyrics_table(conn)
    return conn


def find_audio_files(folder):
    files = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        ext = os.path.splitext(name)[1].lower().lstrip('.')
        if os.path.isfile(path) and ext in AUDIO_EXTS:
            files.append(path)
    return files


def unpack_hashes(hashes):
    """Return (hash_list, time_list) of plain ints for sqlite3.

    Works whether hashing.py returns (h_arr, t_arr) or [(h, t), ...].
    """
    if isinstance(hashes, tuple) and len(hashes) == 2 and hasattr(hashes[0], 'tolist'):
        return hashes[0].tolist(), hashes[1].tolist()
    pairs = list(hashes)
    if not pairs:
        return [], []
    h_vals, t_vals = zip(*pairs)
    return list(h_vals), list(t_vals)


def add_songs(conn, paths):
    known = {row[0] for row in conn.execute('SELECT title FROM songs')}
    new = {}  # title -> path, also skips song.wav + song.mp3 duplicates
    for path in paths:
        title = os.path.splitext(os.path.basename(path))[0]
        if title in known or title in new:
            print(f"Skipping {title}, already in database or queued")
        else:
            new[title] = path

    if not new:
        return

    # Fingerprint in worker processes; only this process writes to the database
    with ProcessPoolExecutor() as pool:
        for title, hashes in zip(new, pool.map(fingerprint, new.values())):
            h_list, t_list = unpack_hashes(hashes)
            with conn:  # one transaction per song
                song_id = conn.execute('INSERT INTO songs (title) VALUES (?)',
                                       (title,)).lastrowid
                conn.executemany('INSERT INTO fingerprints VALUES (?, ?, ?)',
                                 zip(h_list, repeat(song_id), t_list))
            print(f"Added {title}: {len(h_list)} hashes")

            # Fetch lyrics after committing fingerprints so network I/O holds no lock
            status = index_song_lyrics(conn, song_id, title)
            print(f"  lyrics: {status}")


def backfill_lyrics(conn, songs_dir=None, allow_whisper=False):
    audio_by_title = {}
    if songs_dir:
        for path in find_audio_files(songs_dir):
            title = os.path.splitext(os.path.basename(path))[0]
            audio_by_title.setdefault(title, path)

    rows = conn.execute('SELECT id, title FROM songs ORDER BY id').fetchall()
    for song_id, title in rows:
        audio_path = audio_by_title.get(title)
        status = index_song_lyrics(
            conn, song_id, title, audio_path=audio_path, allow_whisper=allow_whisper
        )
        if allow_whisper and status == 'missing' and audio_path is None:
            status = 'missing (audio file not found)'
        print(f"  [{status}] {title}")


def build_index(conn):
    # Covering index: lookups never need to touch the table itself.
    # Created after the bulk inserts, which is much faster on a new database.
    conn.execute('DROP INDEX IF EXISTS idx_hash')  # old single-column index
    conn.execute('CREATE INDEX IF NOT EXISTS idx_cover '
                 'ON fingerprints (hash, song_id, offset)')
    conn.commit()


def identify(conn, clip_path):
    h_list, t_list = unpack_hashes(fingerprint(clip_path))
    with conn:
        conn.execute('CREATE TEMP TABLE IF NOT EXISTS clip (hash INTEGER, t INTEGER)')
        conn.execute('DELETE FROM clip')
        conn.executemany('INSERT INTO clip VALUES (?, ?)', zip(h_list, t_list))

    # CROSS JOIN makes SQLite loop over the small clip table and probe the index.
    # With a single MAX(), SQLite takes delta from the same row as the maximum.
    ranked = conn.execute("""
        SELECT s.title, v.delta, MAX(v.n) AS best
        FROM (
            SELECT f.song_id, f.offset - c.t AS delta, COUNT(*) AS n
            FROM clip c
            CROSS JOIN fingerprints f ON f.hash = c.hash
            GROUP BY f.song_id, delta
        ) v
        JOIN songs s ON s.id = v.song_id
        GROUP BY v.song_id
        ORDER BY best DESC
        LIMIT 3
    """).fetchall()

    if not ranked:
        return None

    for title, _, count in ranked:
        print(f"  {title}: {count} votes")

    title, delta, best = ranked[0]
    second = ranked[1][2] if len(ranked) > 1 else 0
    if best < MIN_VOTES or best < MIN_RATIO * second:
        return None

    return title, delta * HOP / SR, best, second


def identify_by_lyrics(conn, clip_path):
    transcript = transcribe_audio(clip_path)
    print(f"Heard: {transcript!r}")

    hits = match_lyrics(conn, transcript, top_k=3, score_cutoff=LYRIC_MIN_SCORE)
    if not hits:
        return None

    ids = [song_id for song_id, _ in hits]
    placeholders = ','.join('?' for _ in ids)
    titles = dict(conn.execute(
        f'SELECT id, title FROM songs WHERE id IN ({placeholders})', ids
    ).fetchall())

    for song_id, score in hits:
        print(f"  {titles.get(song_id, f'#{song_id}')}: {score:.1f}%")

    best_id, best_score = hits[0]
    second_score = hits[1][1] if len(hits) > 1 else 0.0
    return titles.get(best_id, f'#{best_id}'), best_score, second_score


def main():
    if len(sys.argv) < 2:
        sys.exit(USAGE)

    command, args = sys.argv[1], sys.argv[2:]
    conn = connect()
    try:
        if command == 'add':
            if len(args) != 1:
                sys.exit(USAGE)
            add_songs(conn, find_audio_files(args[0]))
            build_index(conn)

        elif command == 'lyrics':
            if len(args) == 0:
                backfill_lyrics(conn)
            elif len(args) == 2 and args[1] == '--transcribe':
                backfill_lyrics(conn, songs_dir=args[0], allow_whisper=True)
            else:
                sys.exit(USAGE)

        elif command == 'id':
            if len(args) == 1:
                clip_path, lyrics_only = args[0], False
            elif len(args) == 2 and args[1] == '--lyrics':
                clip_path, lyrics_only = args[0], True
            else:
                sys.exit(USAGE)

            if not lyrics_only:
                result = identify(conn, clip_path)
                if result is not None:
                    title, start, best, second = result
                    print(f"Match: {title} (clip starts at {start:.1f} s, {best} votes vs {second})")
                    return
                print("No fingerprint match — checking lyrics...")

            lyric_result = identify_by_lyrics(conn, clip_path)
            if lyric_result is None:
                print("No match")
            else:
                title, best, second = lyric_result
                note = " (close match)" if second > 0 and best - second < 5.0 else ""
                print(f"Lyric match: {title} ({best:.1f}% vs {second:.1f}%){note}")

        else:
            sys.exit(USAGE)
    finally:
        conn.close()


if __name__ == '__main__':
    main()
