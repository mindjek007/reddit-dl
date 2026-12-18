"""SQLite-backed deduplication index for reddit-dl.

Two layers are tracked:

- ``md5_hashes`` / ``failed_urls``: the original global tables used by the
  default (flat) output mode.
- ``media``: a per-post media mapping used by ``--post-folders``. It records
  which URL belongs to which Reddit post, the content MD5, where the copy lives,
  and whether the last download attempt succeeded. Identical content is stored
  once under the original post; other posts reference that copy (status
  ``shared``) and keep no duplicate file.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from typing import Optional


class Md5Index:
    """Simple MD5 hash tracker to prevent duplicate downloads."""
    
    def __init__(self, sqlite_path: str) -> None:
        self.path = sqlite_path
        d = os.path.dirname(sqlite_path)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA temp_store=MEMORY;")
        self._create_tables()

    def _create_tables(self) -> None:
        """Create simple md5_hashes table."""
        with self._lock:
            cur = self._conn.cursor()
            # Single table: just track MD5 hashes we've seen
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS md5_hashes (
                    md5 TEXT PRIMARY KEY
                )
                """
            )
            # Optional: track failed URLs to avoid re-attempting
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS failed_urls (
                    url TEXT PRIMARY KEY
                )
                """
            )
            # Per-post media mapping used by --post-folders: which media belongs
            # to which Reddit submission, its content hash, the local per-post
            # copy, and the download status.
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS media (
                    post_id TEXT NOT NULL,
                    url TEXT NOT NULL,
                    md5 TEXT,
                    path TEXT,
                    status TEXT NOT NULL DEFAULT 'ok',
                    updated_at REAL,
                    PRIMARY KEY (post_id, url)
                )
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_media_md5 ON media(md5)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_media_url ON media(url)")
            self._conn.commit()

    def has_md5(self, md5: str) -> bool:
        """Check if this MD5 hash has been seen before."""
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT 1 FROM md5_hashes WHERE md5 = ? LIMIT 1",
                    (md5,)
                )
                return cur.fetchone() is not None
        except Exception:
            return False

    def add_md5(self, md5: str) -> None:
        """Add MD5 hash to the index."""
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT OR IGNORE INTO md5_hashes (md5) VALUES (?)",
                    (md5,)
                )
                self._conn.commit()  # Immediate commit for concurrent safety
        except Exception:
            pass

    def dedupe_after_download(self, md5: str, filepath: str) -> bool:
        """Check if MD5 exists. If yes, delete the file and return True. If no, add MD5 and return False.
        
        Args:
            md5: The MD5 hash of the downloaded file
            filepath: Path to the downloaded file
            
        Returns:
            True if duplicate (file deleted), False if new (MD5 added to index)
        """
        import logging
        logger = logging.getLogger(__name__)
        
        try:
            # Check if MD5 already exists
            if self.has_md5(md5):
                # Duplicate! Delete the file
                try:
                    if os.path.exists(filepath):
                        os.remove(filepath)
                        logger.debug(f"🗑️  Deleted duplicate: {os.path.basename(filepath)} (MD5: {md5[:8]}...)")
                    return True
                except Exception as e:
                    logger.error(f"❌ Failed to delete duplicate {filepath}: {e}")
                    return True  # Still mark as duplicate even if delete failed
            else:
                # New MD5! Add to index
                self.add_md5(md5)
                return False
        except Exception as e:
            logger.error(f"💥 Error in dedupe_after_download: {e}")
            return False

    def is_url_failed(self, url: str) -> bool:
        """Check if URL previously failed."""
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT 1 FROM failed_urls WHERE url = ? LIMIT 1",
                    (url,)
                )
                return cur.fetchone() is not None
        except Exception:
            return False

    def add_failed_url(self, url: str) -> None:
        """Mark URL as failed."""
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT OR IGNORE INTO failed_urls (url) VALUES (?)",
                    (url,)
                )
                self._conn.commit()
        except Exception:
            pass

    def remove_failed_url(self, url: str) -> None:
        """Remove URL from failed list (e.g., after successful retry)."""
        try:
            with self._lock:
                self._conn.execute(
                    "DELETE FROM failed_urls WHERE url = ?",
                    (url,)
                )
                self._conn.commit()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Per-post media mapping (used by --post-folders)
    # ------------------------------------------------------------------

    def record_media(self, post_id: str, url: str, md5: Optional[str],
                     path: Optional[str], status: str = "ok") -> None:
        """Record that ``url`` is media of ``post_id`` and where its copy lives."""
        try:
            with self._lock:
                self._conn.execute(
                    """
                    INSERT INTO media (post_id, url, md5, path, status, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(post_id, url) DO UPDATE SET
                        md5 = excluded.md5,
                        path = excluded.path,
                        status = excluded.status,
                        updated_at = excluded.updated_at
                    """,
                    (str(post_id), url, md5, path, status, time.time()),
                )
                self._conn.commit()
        except Exception:
            pass

    def get_media(self, post_id: str, url: str) -> Optional[dict]:
        """Return the stored row for (post, url), if any."""
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT post_id, url, md5, path, status FROM media "
                    "WHERE post_id = ? AND url = ?",
                    (str(post_id), url),
                ).fetchone()
                if row:
                    return {
                        "post_id": row[0],
                        "url": row[1],
                        "md5": row[2],
                        "path": row[3],
                        "status": row[4],
                    }
        except Exception:
            pass
        return None

    def get_media_for_post(self, post_id: str) -> list:
        """Return every media row recorded for one submission."""
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT post_id, url, md5, path, status, updated_at FROM media "
                    "WHERE post_id = ?",
                    (str(post_id),),
                ).fetchall()
        except Exception:
            return []
        return [
            {
                "post_id": r[0], "url": r[1], "md5": r[2],
                "path": r[3], "status": r[4], "updated_at": r[5],
            }
            for r in rows
        ]

    def post_has_shared(self, post_id: str) -> bool:
        """True when any of this post's media was stored under another post."""
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT 1 FROM media WHERE post_id = ? AND status = 'shared' LIMIT 1",
                    (str(post_id),),
                ).fetchone()
                return row is not None
        except Exception:
            return False

    def get_media_for_md5(self, md5: str) -> list:
        """Return every media row sharing a content hash (all posts)."""
        if not md5:
            return []
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT post_id, url, md5, path, status, updated_at FROM media "
                    "WHERE md5 = ?",
                    (md5,),
                ).fetchall()
        except Exception:
            return []
        return [
            {
                "post_id": r[0], "url": r[1], "md5": r[2],
                "path": r[3], "status": r[4], "updated_at": r[5],
            }
            for r in rows
        ]

    def find_media_by_url(self, url: str) -> Optional[dict]:
        """Return an existing successful local copy of ``url`` from any post."""
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT post_id, url, md5, path, status FROM media "
                    "WHERE url = ? AND status IN ('ok', 'shared') "
                    "AND md5 IS NOT NULL AND path IS NOT NULL "
                    "ORDER BY updated_at DESC",
                    (url,),
                ).fetchall()
        except Exception:
            return None
        for row in rows:
            path = row[3]
            if path and os.path.isfile(path):
                return {
                    "post_id": row[0],
                    "url": row[1],
                    "md5": row[2],
                    "path": path,
                    "status": row[4],
                }
        return None

    def find_media_by_md5(self, md5: str, post_id: Optional[str] = None,
                          exclude_path: Optional[str] = None) -> Optional[dict]:
        """Return a local copy with this MD5 (optionally scoped to one post).

        ``exclude_path`` lets callers ignore the file they just downloaded.
        """
        if not md5:
            return None
        try:
            with self._lock:
                if post_id is None:
                    rows = self._conn.execute(
                        "SELECT post_id, url, md5, path, status FROM media "
                        "WHERE md5 = ? AND status IN ('ok', 'shared') AND path IS NOT NULL "
                        "ORDER BY updated_at DESC",
                        (md5,),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT post_id, url, md5, path, status FROM media "
                        "WHERE md5 = ? AND post_id = ? AND status IN ('ok', 'shared') "
                        "AND path IS NOT NULL ORDER BY updated_at DESC",
                        (md5, str(post_id)),
                    ).fetchall()
        except Exception:
            return None
        excluded = os.path.abspath(exclude_path) if exclude_path else None
        for row in rows:
            path = row[3]
            if not path:
                continue
            if excluded and os.path.abspath(path) == excluded:
                continue
            if os.path.isfile(path):
                return {
                    "post_id": row[0],
                    "url": row[1],
                    "md5": row[2],
                    "path": path,
                    "status": row[4],
                }
        return None

    def mark_media_failed(self, post_id: str, url: str, path: Optional[str] = None) -> None:
        """Mark a (post, url) pair as failed, keeping any previous MD5 mapping."""
        try:
            with self._lock:
                self._conn.execute(
                    """
                    INSERT INTO media (post_id, url, md5, path, status, updated_at)
                    VALUES (?, ?, NULL, ?, 'failed', ?)
                    ON CONFLICT(post_id, url) DO UPDATE SET
                        status = 'failed',
                        updated_at = excluded.updated_at
                    """,
                    (str(post_id), url, path, time.time()),
                )
                self._conn.commit()
        except Exception:
            pass

    def get_failed_media(self) -> list:
        """Return failed (post, url) rows with the path the marker used to have.

        ``--post-folders`` prunes post folders that hold nothing but failed
        markers, so the database is the durable record of what still has to be
        retried. Each row is ``{"post_id", "url", "path"}``; ``path`` points at
        the ``.failed`` marker that was removed, so callers can strip the
        suffix to recover the intended destination.
        """
        try:
            with self._lock:
                cur = self._conn.execute(
                    "SELECT post_id, url, path FROM media WHERE status = 'failed'"
                )
                return [
                    {"post_id": row[0], "url": row[1], "path": row[2]}
                    for row in cur.fetchall()
                ]
        except Exception:
            return []

    def clear_failed_urls(self) -> int:
        """Forget every recorded failure and return how many URLs were cleared.

        Failures live in two places: ``failed_urls`` (the "do not retry" gate)
        and ``media`` rows with ``status='failed'`` (the retry queue used by
        ``--retry-failed``). Clearing only one of them would leave the download
        permanently skipped or permanently re-queued, so both go.
        """
        try:
            with self._lock:
                cur = self._conn.execute("SELECT COUNT(*) FROM failed_urls")
                count = cur.fetchone()[0] or 0
                self._conn.execute("DELETE FROM failed_urls")
                self._conn.execute("DELETE FROM media WHERE status = 'failed'")
                self._conn.commit()
                return count
        except Exception:
            return 0

    def get_failed_urls_count(self) -> int:
        """Get count of failed URLs."""
        try:
            with self._lock:
                cur = self._conn.execute("SELECT COUNT(*) FROM failed_urls")
                result = cur.fetchone()
                return result[0] if result else 0
        except Exception:
            return 0

    def checkpoint(self) -> None:
        """Force WAL checkpoint to persist changes."""
        try:
            with self._lock:
                self._conn.commit()
                self._conn.execute("PRAGMA wal_checkpoint(FULL);")
        except Exception:
            pass

    def close(self) -> None:
        """Close database connection."""
        try:
            self.checkpoint()
            self._conn.close()
        except Exception:
            pass

    def get_stats(self) -> dict:
        """Get statistics about the index."""
        try:
            with self._lock:
                cur = self._conn.execute("SELECT COUNT(*) FROM md5_hashes")
                md5_count = cur.fetchone()[0]
                
                cur = self._conn.execute("SELECT COUNT(*) FROM failed_urls")
                failed_count = cur.fetchone()[0]

                cur = self._conn.execute("SELECT COUNT(*) FROM media")
                media_count = cur.fetchone()[0]
                
                return {
                    'total_md5s': md5_count,
                    'failed_urls': failed_count,
                    'media_rows': media_count,
                }
        except Exception:
            return {'total_md5s': 0, 'failed_urls': 0, 'media_rows': 0}

    def clear_all(self) -> None:
        """Clear all data from the index."""
        try:
            with self._lock:
                self._conn.execute("DELETE FROM md5_hashes")
                self._conn.execute("DELETE FROM failed_urls")
                self._conn.execute("DELETE FROM media")
                self._conn.commit()
        except Exception:
            pass
