import glob
import os
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor

from hashing import fingerprint
from peaks import HOP, SR

DB_PATH = 'shazam.db'
MIN_VOTES = 10     # winner needs at least this many aligned hashes
MIN_RATIO = 2.0    # and at least this many times the runner-up song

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


def connect(path=DB_PATH):
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def add_songs(conn, paths):
    known = {row[0] for row in conn.execute('SELECT title FROM songs')}
    new = {}  # title -> path, also skips song.wav + song.mp3 duplicates
    for path in paths:
        title = os.path.splitext(os.path.basename(path))[0]
        if title in known or title in new:
            print(f"Skipping {title}, already in database or queued")
        else:
            new[title] = path

    # Fingerprint in worker processes; only this process writes to the database
    with ProcessPoolExecutor() as pool:
        for title, hashes in zip(new, pool.map(fingerprint, new.values())):
            with conn:  # one transaction per song
                song_id = conn.execute('INSERT INTO songs (title) VALUES (?)',
                                       (title,)).lastrowid
                conn.executemany('INSERT INTO fingerprints VALUES (?, ?, ?)',
                                 ((h, song_id, t) for h, t in hashes))
            print(f"Added {title}: {len(hashes)} hashes")


def build_index(conn):
    # Covering index: lookups never need to touch the table itself.
    # Created after the bulk inserts, which is much faster on a new database.
    conn.execute('DROP INDEX IF EXISTS idx_hash')  # old single-column index
    conn.execute('CREATE INDEX IF NOT EXISTS idx_cover '
                 'ON fingerprints (hash, song_id, offset)')
    conn.commit()


def identify(conn, clip_path):
    with conn:
        conn.execute('CREATE TEMP TABLE IF NOT EXISTS clip (hash INTEGER, t INTEGER)')
        conn.execute('DELETE FROM clip')
        conn.executemany('INSERT INTO clip VALUES (?, ?)', fingerprint(clip_path))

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


def main():
    # python shazam.py add songs_folder/
    # python shazam.py id clip.wav
    if len(sys.argv) != 3 or sys.argv[1] not in ('add', 'id'):
        sys.exit("Usage: python shazam.py add <folder> | id <clip>")
    command, target = sys.argv[1], sys.argv[2]
    conn = connect()

    if command == 'add':
        files = []
        for ext in ('wav', 'mp3', 'flac', 'ogg', 'm4a'):
            files += glob.glob(os.path.join(target, f'*.{ext}'))
        add_songs(conn, sorted(files))
        build_index(conn)
    else:
        result = identify(conn, target)
        if result is None:
            print("No match")
        else:
            title, start, best, second = result
            print(f"Match: {title} (clip starts at {start:.1f} s, {best} votes vs {second})")

    conn.close()


if __name__ == '__main__':
    main()
