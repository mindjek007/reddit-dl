"""Tests for per-submission download folders (``--post-folders``).

The CLI is exercised end-to-end through :func:`reddit_dl.extractor.main`, but the
network is fully mocked: Reddit listing fetches and media downloads never leave
the process.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest import mock

import pytest
import requests

from reddit_dl import extractor

USER_URL = "https://www.reddit.com/user/testuser/"
SOURCE_NAME = "u_testuser"


# ---------------------------------------------------------------------------
# Fake HTTP layer
# ---------------------------------------------------------------------------


class FakeResponse:
    """Enough of ``requests.Response`` for ``download_url``."""

    def __init__(self, body: bytes, content_type: str = "application/octet-stream") -> None:
        self._body = body
        self.headers = {"content-type": content_type}
        self.status_code = 200
        self.text = body.decode("utf-8", "replace")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc_info) -> bool:
        return False

    def iter_content(self, chunk_size: int = 8192):
        for start in range(0, len(self._body), chunk_size):
            yield self._body[start : start + chunk_size]


def make_post(post_id: str, media_url: str, **extra) -> dict:
    """Build a Reddit submission child object."""
    data = {
        "id": post_id,
        "name": f"t3_{post_id}",
        "subreddit": "testsub",
        "author": "testuser",
        "title": f"Post {post_id}",
        "url": media_url,
    }
    data.update(extra)
    return {"kind": "t3", "data": data}


def run_main(tmp_path: Path, posts, media: dict, extra_args=(), url: str = USER_URL) -> Path:
    """Run ``extractor.main`` with mocked network and return the output dir."""
    output = tmp_path / "downloads"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "extractor": {
                    "reddit": {
                        # deterministic ordering + no meaningful throttling
                        "parallel_downloads": 1,
                        "requests_per_second": 1000.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    def fake_fetch(url, token, user_agent, **kwargs):
        return list(posts), 1

    def fake_get(url, **kwargs):
        if url not in media:
            raise AssertionError(f"unexpected download URL: {url}")
        body, content_type = media[url]
        return FakeResponse(body, content_type)

    with mock.patch.object(extractor, "fetch_posts_with_pagination", side_effect=fake_fetch), \
            mock.patch.object(extractor.requests, "get", side_effect=fake_get):
        extractor.main(
            [
                "--config",
                str(config),
                "--output",
                str(output),
                *extra_args,
                url,
            ]
        )
    return output


@pytest.fixture(autouse=True)
def _close_file_log_handlers():
    """main() adds a file handler per run; close the ones this test created."""
    file_logger = logging.getLogger("reddit_file")
    before = set(file_logger.handlers)
    yield
    for handler in list(file_logger.handlers):
        if handler not in before:
            file_logger.removeHandler(handler)
            handler.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_get_post_folder_default_is_source_dir():
    assert extractor.get_post_folder("downloads/u_x", "abc123") == "downloads/u_x"


def test_get_post_folder_creates_subfolder_per_post():
    folder = extractor.get_post_folder("downloads/u_x", "abc123", post_folders=True)
    assert Path(folder) == Path("downloads/u_x") / "abc123"


def test_get_post_folder_sanitizes_post_id():
    folder = extractor.get_post_folder("downloads/u_x", "a/b:c", post_folders=True)
    assert Path(folder).name == "a_b_c"


def test_get_post_folder_falls_back_without_post_id():
    assert extractor.get_post_folder("downloads/u_x", None, post_folders=True) == "downloads/u_x"


# ---------------------------------------------------------------------------
# Default behaviour (option not supplied)
# ---------------------------------------------------------------------------


def test_default_layout_is_unchanged(tmp_path):
    media_url = "https://i.redd.it/abc123.jpg"
    posts = [make_post("abc123", media_url)]
    media = {media_url: (b"image-bytes", "image/jpeg")}

    output = run_main(tmp_path, posts, media, extra_args=("--save-json",))

    source = output / SOURCE_NAME
    assert (source / "abc123.jpg").is_file()
    assert (source / "abc123.json").is_file()
    # No per-post subfolder in the default mode
    assert not (source / "abc123").exists()
    assert json.loads((source / "abc123.json").read_text(encoding="utf-8"))["id"] == "abc123"


def test_default_layout_does_not_write_metadata_without_save_json(tmp_path):
    media_url = "https://i.redd.it/abc123.jpg"
    posts = [make_post("abc123", media_url)]
    media = {media_url: (b"image-bytes", "image/jpeg")}

    output = run_main(tmp_path, posts, media)

    source = output / SOURCE_NAME
    assert (source / "abc123.jpg").is_file()
    assert not (source / "abc123.json").exists()


# ---------------------------------------------------------------------------
# --post-folders behaviour
# ---------------------------------------------------------------------------


def test_post_folders_groups_media_and_metadata(tmp_path):
    media_url = "https://i.redd.it/abc123.jpg"
    posts = [make_post("abc123", media_url)]
    media = {media_url: (b"image-bytes", "image/jpeg")}

    output = run_main(tmp_path, posts, media, extra_args=("--post-folders",))

    source = output / SOURCE_NAME
    post_dir = source / "abc123"
    # Parent user folder is preserved
    assert source.is_dir()
    assert post_dir.is_dir()
    assert (post_dir / "abc123.jpg").read_bytes() == b"image-bytes"
    # Metadata is written into the same post folder, even without --save-json
    meta = post_dir / "abc123.json"
    assert meta.is_file()
    assert json.loads(meta.read_text(encoding="utf-8"))["id"] == "abc123"
    # Nothing is left loose in the parent folder
    assert not (source / "abc123.jpg").exists()
    assert not (source / "abc123.json").exists()


def test_post_folders_separate_folder_per_submission(tmp_path):
    jpg_url = "https://i.redd.it/abc123.jpg"
    mp4_url = "https://v.redd.it/xyz789/DASH_720.mp4?source=fallback"
    posts = [
        make_post("abc123", jpg_url),
        make_post(
            "xyz789",
            "https://v.redd.it/xyz789",
            secure_media={"reddit_video": {"fallback_url": mp4_url}},
        ),
    ]
    media = {
        jpg_url: (b"image-bytes", "image/jpeg"),
        mp4_url: (b"video-bytes", "video/mp4"),
    }

    output = run_main(tmp_path, posts, media, extra_args=("--post-folders",))

    source = output / SOURCE_NAME
    assert sorted(p.name for p in source.iterdir() if p.is_dir()) == ["abc123", "xyz789"]
    assert (source / "abc123" / "abc123.jpg").is_file()
    assert (source / "abc123" / "abc123.json").is_file()
    assert (source / "xyz789" / "xyz789.mp4").read_bytes() == b"video-bytes"
    assert (source / "xyz789" / "xyz789.json").is_file()


def test_post_folders_gallery_items_stay_in_one_folder(tmp_path):
    gallery_url = "https://www.reddit.com/gallery/gal001"
    image_a = "https://i.redd.it/aaa.jpg"
    image_b = "https://i.redd.it/bbb.jpg"
    posts = [
        make_post(
            "gal001",
            gallery_url,
            is_gallery=True,
            media_metadata={
                "item1": {"s": {"u": image_a}},
                "item2": {"s": {"u": image_b}},
            },
        )
    ]
    media = {
        image_a: (b"first-image", "image/jpeg"),
        image_b: (b"second-image", "image/jpeg"),
    }

    output = run_main(tmp_path, posts, media, extra_args=("--post-folders",))

    post_dir = output / SOURCE_NAME / "gal001"
    assert post_dir.is_dir()
    downloaded = sorted(p.name for p in post_dir.glob("*.jpg"))
    assert len(downloaded) == 2
    # Same post ID plus a numeric suffix for the additional gallery item
    assert downloaded[0] == "gal001.jpg"
    assert downloaded[1].startswith("gal001_") and downloaded[1].endswith(".jpg")
    assert (post_dir / "gal001.json").is_file()


def test_post_folders_video_with_reddit_video_preview(tmp_path):
    preview_url = "https://v.redd.it/preview123/DASH_480.mp4?source=fallback"
    posts = [
        make_post(
            "prev123",
            "https://v.redd.it/preview123",
            preview={"reddit_video_preview": {"fallback_url": preview_url}},
        )
    ]
    media = {preview_url: (b"small-video", "video/mp4")}

    output = run_main(tmp_path, posts, media, extra_args=("--post-folders",))

    post_dir = output / SOURCE_NAME / "prev123"
    assert (post_dir / "prev123.mp4").read_bytes() == b"small-video"
    assert (post_dir / "prev123.json").is_file()


def test_post_folders_preserves_md5_deduplication(tmp_path):
    first_url = "https://i.redd.it/first.jpg"
    second_url = "https://i.redd.it/second.jpg"
    posts = [make_post("aaa111", first_url), make_post("bbb222", second_url)]
    # Identical bytes posted twice -> the second file must be deduplicated away
    media = {
        first_url: (b"identical-content", "image/jpeg"),
        second_url: (b"identical-content", "image/jpeg"),
    }

    output = run_main(tmp_path, posts, media, extra_args=("--post-folders",))

    source = output / SOURCE_NAME
    media_files = list(source.glob("*/*.jpg"))
    assert len(media_files) == 1
    # Both submissions keep their metadata
    assert (source / "aaa111" / "aaa111.json").is_file()
    assert (source / "bbb222" / "bbb222.json").is_file()


def test_post_folders_meta_only_writes_metadata_without_media(tmp_path):
    media_url = "https://i.redd.it/abc123.jpg"
    posts = [make_post("abc123", media_url)]

    output = run_main(
        tmp_path,
        posts,
        {},
        extra_args=("--post-folders", "--save-meta-only"),
    )

    post_dir = output / SOURCE_NAME / "abc123"
    assert (post_dir / "abc123.json").is_file()
    assert not list(post_dir.glob("*.jpg"))


def test_retry_failed_restores_file_inside_post_folder(tmp_path):
    media_url = "https://i.redd.it/abc123.jpg"
    output = tmp_path / "downloads"
    post_dir = output / SOURCE_NAME / "abc123"
    post_dir.mkdir(parents=True)
    # Simulate a previous failed download of the media belonging to abc123
    failed = post_dir / "abc123.jpg.failed"
    failed.write_text(f"{media_url}\nHTTP 500\n", encoding="utf-8")

    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")

    def fake_get(url, **kwargs):
        assert url == media_url
        return FakeResponse(b"retried-bytes", "image/jpeg")

    with mock.patch.object(extractor.requests, "get", side_effect=fake_get):
        extractor.main(
            [
                "--config",
                str(config),
                "--output",
                str(output),
                "--retry-failed",
            ]
        )

    assert (post_dir / "abc123.jpg").read_bytes() == b"retried-bytes"
    assert not failed.exists()


def test_post_folders_preserve_subreddit_parent_folder(tmp_path):
    media_url = "https://i.redd.it/sub123.jpg"
    posts = [make_post("sub123", media_url)]
    media = {media_url: (b"sub-image", "image/jpeg")}

    output = run_main(
        tmp_path,
        posts,
        media,
        extra_args=("--post-folders",),
        url="https://www.reddit.com/r/testsub/",
    )

    post_dir = output / "r_testsub" / "sub123"
    assert (post_dir / "sub123.jpg").is_file()
    assert (post_dir / "sub123.json").is_file()


def test_post_folders_with_permalink_source(tmp_path):
    media_url = "https://i.redd.it/abc123.jpg"
    posts = [make_post("abc123", media_url)]
    media = {media_url: (b"image-bytes", "image/jpeg")}

    output = run_main(
        tmp_path,
        posts,
        media,
        extra_args=("--post-folders",),
        url="https://www.reddit.com/comments/abc123/",
    )

    # get_source_name() keeps the existing post_<id> parent folder for permalinks
    post_dir = output / "post_abc123" / "abc123"
    assert (post_dir / "abc123.jpg").is_file()
    assert (post_dir / "abc123.json").is_file()


def test_previously_failed_url_is_skipped_but_metadata_survives(tmp_path):
    media_url = "https://i.redd.it/abc123.jpg"
    output = tmp_path / "downloads"
    output.mkdir()
    idx = extractor.Md5Index(str(output / ".md5_index.sqlite"))
    idx.add_failed_url(extractor.normalize_media_url(media_url))
    idx.close()

    posts = [make_post("abc123", media_url)]

    output = run_main(tmp_path, posts, {}, extra_args=("--post-folders",))

    post_dir = output / SOURCE_NAME / "abc123"
    # The failed media is skipped, but the submission keeps its metadata JSON
    assert (post_dir / "abc123.json").is_file()
    assert not list(post_dir.glob("*.jpg"))
