#!/usr/bin/env python3
"""Find duplicate pictures and videos in two directories.

The hash is dHash (difference hash), a perceptual hash made for pictures.
It compares neighboring pixels on a tiny grayscale version of the image, so
the same picture still matches after a resize, a re-save, or a metadata
change. A re-save usually flips only a few bits. The default keeps a match
within 8 bits of the 256-bit hash. Unrelated pictures land much farther
apart. Videos use that same picture hash on several frames spread through
the file. A small 4x4 brightness check stops different flat colors from
matching.

The first directory is the Source drive, the master copy. It is never
modified. The second directory is the Scanned drive. Both are hashed in
memory. A scanned file that matches the Source drive is marked
Tag_Duplicated. A scanned file that matches nothing on the Source drive is
marked Tag_NotOnSource. The folder layout under those tags matches the
Scanned drive.

Each tag folder gets a MarkedFiles list. Files stay where they are until
--relocateFiles is set. Relocation only moves files on the Scanned drive.
Nothing is deleted.

Finished hashes are written immediately to DirSyncCache.sqlite beside this
script. A later run reuses a saved hash when the file size and modified time
are unchanged, so those files are not hashed again.

On startup the script installs missing Python packages for the interpreter
that launched it. Pillow is installed when pictures cannot be read. If
ffmpeg is not already on the command path, imageio-ffmpeg is installed and
supplies a matching ffmpeg for Windows, macOS, or Linux.

Run with no folders to open the window:
  py media_dedup.py
  python media_dedup.py E:\\Source F:\\Scanned
  python media_dedup.py E:\\Source F:\\Scanned --relocateFiles
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


def _reexec_with_project_venv() -> None:
    """Run under the project venv when `python3 media_dedup.py` has no Pillow.

    The venv Python is a symlink to the same MacPorts interpreter, so compare
    sys.prefix with the venv directory rather than the resolved binary.
    """
    if os.environ.get("DIRSYNC_VENV") == "1":
        return
    venv_root = Path(__file__).resolve().parent / ".venv"
    venv_python = None
    for relative in (Path("bin") / "python", Path("Scripts") / "python.exe"):
        candidate = venv_root / relative
        if candidate.is_file():
            venv_python = candidate
            break
    if venv_python is None:
        return
    try:
        if Path(sys.prefix).resolve() == venv_root.resolve():
            return
    except OSError:
        return
    os.environ["DIRSYNC_VENV"] = "1"
    os.execv(str(venv_python), [str(venv_python), *sys.argv])


try:
    from PIL import Image, ImageOps
except ImportError:
    _reexec_with_project_venv()
    try:
        from PIL import Image, ImageOps
    except ImportError:  # Pillow is the fast path. ffmpeg covers pictures if it is missing.
        Image = None
        ImageOps = None

if Image is not None:
    # Panoramas and scans can exceed Pillow's default pixel cap. Still capped.
    Image.MAX_IMAGE_PIXELS = 500_000_000
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass


IMAGE_EXT = frozenset({
    ".jpg", ".jpeg", ".jpe", ".jfif",
    ".png", ".gif", ".webp", ".bmp",
    ".tif", ".tiff", ".heic", ".heif", ".avif",
})
VIDEO_EXT = frozenset({
    ".mp4", ".m4v", ".mov", ".qt", ".avi", ".mkv", ".wmv", ".flv",
    ".webm", ".mpeg", ".mpg", ".mpe", ".m2ts", ".mts", ".m2t",
    ".3gp", ".3g2", ".vob", ".ogv", ".asf", ".divx", ".f4v", ".hevc",
})
MEDIA_EXT = IMAGE_EXT | VIDEO_EXT

# Directory names that are not part of a library. Compared case-insensitively.
TAG_DUPLICATED = "Tag_Duplicated"
TAG_NOT_ON_SOURCE = "Tag_NotOnSource"
MARKED_FILES = "MarkedFiles"
CACHE_NAME = "DirSyncCache.sqlite"
TAG_NAMES = frozenset({TAG_DUPLICATED.lower(), TAG_NOT_ON_SOURCE.lower(), "tobedelete"})

SKIP_DIR_NAMES = frozenset({
    "tobedelete",
    "tag_duplicated",
    "tag_notonsource",
    ".trashes",
    ".trash",
    ".spotlight-v100",
    ".fseventsd",
    ".temporaryitems",
    "$recycle.bin",
    "system volume information",
    "@eadir",
    "#recycle",
})

FORBIDDEN_ROOTS = frozenset({
    "/", "/system", "/usr", "/bin", "/sbin", "/private", "/users",
    "/volumes", "/applications", "/library", "/opt", "/var", "/etc",
    "/tmp", "/dev",
})

DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
LIST_CAP = 40


@dataclass(frozen=True)
class Config:
    hash_size: int
    samples: int
    threshold: int
    mae_max: float
    workers: int
    ffmpeg: str | None
    ffprobe: str | None
    sips: str | None


@dataclass(frozen=True)
class MediaFile:
    path: Path
    root: Path
    kind: str
    dhashes: tuple[str, ...]
    thumb: bytes
    duration: float | None
    size: int


@dataclass(frozen=True)
class HashError:
    path: Path
    message: str


@dataclass(frozen=True)
class Move:
    source: Path
    dest: Path
    root: Path
    kind: str
    note: str
    hash_hex: str
    tag: str
    keep: Path | None


@dataclass
class Plan:
    duplicated: list[Move]
    not_on_source: list[Move]
    source_only: int


def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    exe = name + ".exe"
    beside = Path(__file__).resolve().parent / ".tools" / exe
    if beside.is_file() and os.access(beside, os.X_OK):
        return str(beside)
    return None


def bundled_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    try:
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None
    if exe and os.path.isfile(exe):
        return exe
    return None


def find_ffmpeg() -> str | None:
    found = find_tool("ffmpeg")
    if found:
        return found
    return bundled_ffmpeg()


def _module_available(name: str) -> bool:
    try:
        __import__(name)
    except ImportError:
        return False
    return True


def ensure_requirements() -> None:
    """Install Pillow, and ffmpeg support when the system has no ffmpeg.

    pip chooses the wheel for the Python that launched the script, so the
    same command covers Windows, macOS, and Linux.
    """
    pillow_ok = _module_available("PIL")
    ffmpeg_ok = find_tool("ffmpeg") is not None or bundled_ffmpeg() is not None
    if pillow_ok and ffmpeg_ok:
        return
    if os.environ.get("DIRSYNC_BOOTSTRAP") == "1":
        print("DirSync could not install its requirements for this Python.", file=sys.stderr)
        print(f"Python: {sys.executable}", file=sys.stderr)
        req = Path(__file__).resolve().parent / "requirements.txt"
        print(f"Try: {sys.executable} -m pip install -r {req}", file=sys.stderr)
        raise SystemExit(1)
    if not pillow_ok:
        _reexec_with_project_venv()
        pillow_ok = _module_available("PIL")
        ffmpeg_ok = find_tool("ffmpeg") is not None or bundled_ffmpeg() is not None
        if pillow_ok and ffmpeg_ok:
            return
    wanted: list[str] = []
    if not pillow_ok:
        wanted.append("Pillow>=10")
    if not ffmpeg_ok:
        wanted.append("imageio-ffmpeg>=0.5")
    print(f"Installing {', '.join(wanted)} for {sys.executable}", flush=True)
    failed: list[str] = []
    for package in wanted:
        attempts = [
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", package],
            [sys.executable, "-m", "pip", "install", "--user", "--disable-pip-version-check", package],
        ]
        if not any(subprocess.run(command).returncode == 0 for command in attempts):
            failed.append(package)
    if "Pillow>=10" in failed:
        print("Pillow did not install, so picture hashing will be slower.", file=sys.stderr)
    if "imageio-ffmpeg>=0.5" in failed:
        print("ffmpeg support did not install. Videos will be reported as unreadable.", file=sys.stderr)
    if failed and len(failed) == len(wanted):
        raise SystemExit(1)
    os.environ["DIRSYNC_BOOTSTRAP"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])


def bits_to_hex(bits: list[int]) -> str:
    value = 0
    for bit in bits:
        value = (value << 1) | bit
    digits = len(bits) // 4
    return f"{value:0{digits}x}"


def thumb_4x4(pixels: list[int], width: int, height: int) -> bytes:
    """Average the grayscale frame into a 4x4 block. The extra dHash column is ignored."""
    usable = width - 1
    out = []
    for by in range(4):
        y0 = by * height // 4
        y1 = max((by + 1) * height // 4, y0 + 1)
        for bx in range(4):
            x0 = bx * usable // 4
            x1 = max((bx + 1) * usable // 4, x0 + 1)
            total = 0
            count = 0
            for y in range(y0, y1):
                row = y * width
                for x in range(x0, x1):
                    total += pixels[row + x]
                    count += 1
            out.append(total // count)
    return bytes(out)


def fingerprint(pixels: list[int], width: int, height: int, hash_size: int) -> tuple[str, bytes]:
    """dHash: bit is 1 when the pixel to the right is strictly brighter."""
    if len(pixels) != width * height:
        raise OSError(f"bad frame size {len(pixels)} (expected {width * height})")
    bits: list[int] = []
    for y in range(height):
        row = y * width
        for x in range(hash_size):
            bits.append(1 if pixels[row + x + 1] > pixels[row + x] else 0)
    return bits_to_hex(bits), thumb_4x4(pixels, width, height)


def hamming_hex(left: str, right: str) -> int:
    if len(left) != len(right):
        return 1_000_000
    return (int(left, 16) ^ int(right, 16)).bit_count()


def thumb_mae(left: bytes, right: bytes) -> float:
    if len(left) != len(right) or not left:
        return 1_000_000.0
    return sum(abs(a - b) for a, b in zip(left, right)) / len(left)


def hash_is_low_detail(digest: str) -> bool:
    bits = len(digest) * 4
    pop = int(digest, 16).bit_count()
    return pop < 8 or pop > bits - 8


def file_is_low_detail(item: MediaFile) -> bool:
    flags = [hash_is_low_detail(digest) for digest in item.dhashes]
    if item.kind == "video":
        return all(flags)
    return any(flags)


def durations_close(left: MediaFile, right: MediaFile) -> bool:
    if left.kind != "video":
        return True
    if left.duration is None or right.duration is None:
        return True
    limit = max(3.0, 0.03 * max(left.duration, right.duration))
    return abs(left.duration - right.duration) <= limit


def thumbs_close(left: MediaFile, right: MediaFile, cfg: Config) -> bool:
    return thumb_mae(left.thumb, right.thumb) <= cfg.mae_max


def pixels_from_pil(path: Path, cfg: Config) -> list[int]:
    if Image is None or ImageOps is None:
        raise OSError("Pillow is not installed")
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im) or im
        im = im.convert("L")
        im = im.resize((cfg.hash_size + 1, cfg.hash_size), Image.Resampling.BILINEAR)
        # getdata() warns on Pillow 13 and is removed in Pillow 14.
        pixels = im.get_flattened_data() if hasattr(im, "get_flattened_data") else im.getdata()
        return list(pixels)


def pixels_from_raw(raw: bytes, expected: int) -> list[int]:
    if len(raw) < expected:
        raise OSError(f"short frame ({len(raw)} bytes, expected {expected})")
    return list(raw[:expected])


class ScanStopped(Exception):
    """The window asked the scan to end. Hashes already saved stay in the cache."""


def run_command(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[bytes]:
    """Run a command. Stop kills it within a fraction of a second."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    deadline = time.monotonic() + timeout
    stopped = False
    timed_out = False
    while proc.poll() is None:
        if UI.cancel.is_set():
            stopped = True
            proc.kill()
            break
        if time.monotonic() >= deadline:
            timed_out = True
            proc.kill()
            break
        time.sleep(0.05)
    try:
        stdout, stderr = proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
    if stopped:
        raise ScanStopped()
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout)
    return subprocess.CompletedProcess(cmd, proc.returncode or 0, stdout, stderr)


def pixels_from_ffmpeg_image(path: Path, cfg: Config) -> list[int]:
    if not cfg.ffmpeg:
        raise OSError("ffmpeg not found")
    width = cfg.hash_size + 1
    height = cfg.hash_size
    cmd = [
        cfg.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path),
        "-frames:v", "1",
        "-an", "-sn", "-dn",
        "-vf", f"scale={width}:{height}:flags=bilinear,format=gray",
        "-f", "rawvideo", "-",
    ]
    proc = run_command(cmd, timeout=180)
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="replace").strip().splitlines()
        message = detail[-1] if detail else f"ffmpeg exit {proc.returncode}"
        raise OSError(message[:300])
    return pixels_from_raw(proc.stdout, width * height)


def pixels_from_sips(path: Path, cfg: Config) -> list[int]:
    if not cfg.sips:
        raise OSError("sips not found")
    with tempfile.TemporaryDirectory(prefix="media-dedup-") as tmp:
        dest = Path(tmp) / "frame.jpg"
        proc = run_command(
            [cfg.sips, "-s", "format", "jpeg", str(path), "--out", str(dest)],
            timeout=180,
        )
        if proc.returncode != 0 or not dest.is_file():
            detail = proc.stderr.decode(errors="replace").strip().splitlines()
            message = detail[-1] if detail else "sips failed"
            raise OSError(message[:300])
        if Image is not None:
            return pixels_from_pil(dest, cfg)
        return pixels_from_ffmpeg_image(dest, cfg)


def hash_image(path: Path, cfg: Config) -> tuple[tuple[str, ...], bytes]:
    width = cfg.hash_size + 1
    height = cfg.hash_size
    errors: list[str] = []
    pixels: list[int] | None = None
    if Image is not None:
        try:
            pixels = pixels_from_pil(path, cfg)
        except ScanStopped:
            raise
        except Exception as exc:  # decode failures fall through to sips, then ffmpeg
            errors.append(f"pillow: {exc}")
    if pixels is None and cfg.sips and path.suffix.lower() in {".heic", ".heif", ".tif", ".tiff", ".avif"}:
        try:
            pixels = pixels_from_sips(path, cfg)
        except ScanStopped:
            raise
        except Exception as exc:
            errors.append(f"sips: {exc}")
    if pixels is None and cfg.ffmpeg:
        try:
            pixels = pixels_from_ffmpeg_image(path, cfg)
        except ScanStopped:
            raise
        except Exception as exc:
            errors.append(f"ffmpeg: {exc}")
    if pixels is None:
        detail = "; ".join(errors) if errors else "no picture decoder available"
        raise OSError(detail[:500])
    digest, thumb = fingerprint(pixels, width, height, cfg.hash_size)
    return (digest,), thumb


def parse_duration_text(text: str) -> float | None:
    match = DURATION_RE.search(text)
    if not match:
        return None
    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = float(match.group(3))
    duration = hours * 3600 + minutes * 60 + seconds
    if duration <= 0:
        return None
    return duration


def probe_duration(path: Path, cfg: Config) -> float | None:
    if cfg.ffprobe:
        proc = run_command(
            [
                cfg.ffprobe, "-nostdin", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json", str(path),
            ],
            timeout=60,
        )
        if proc.returncode == 0 and proc.stdout:
            try:
                payload = json.loads(proc.stdout.decode(errors="replace"))
                raw = payload.get("format", {}).get("duration")
                if raw not in (None, "N/A", ""):
                    duration = float(raw)
                    if duration > 0:
                        return duration
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        proc = run_command(
            [
                cfg.ffprobe, "-nostdin", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=duration",
                "-of", "json", str(path),
            ],
            timeout=60,
        )
        if proc.returncode == 0 and proc.stdout:
            try:
                payload = json.loads(proc.stdout.decode(errors="replace"))
                for stream in payload.get("streams", []):
                    raw = stream.get("duration")
                    if raw not in (None, "N/A", ""):
                        duration = float(raw)
                        if duration > 0:
                            return duration
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
    if cfg.ffmpeg:
        # ffmpeg writes the container duration to stderr and exits non-zero when no output is set.
        proc = run_command(
            [cfg.ffmpeg, "-nostdin", "-hide_banner", "-i", str(path)],
            timeout=60,
        )
        return parse_duration_text(proc.stderr.decode(errors="replace"))
    return None


def frame_pixels(path: Path, timestamp: float, cfg: Config) -> list[int]:
    if not cfg.ffmpeg:
        raise OSError("ffmpeg not found")
    width = cfg.hash_size + 1
    height = cfg.hash_size
    cmd = [
        cfg.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{max(0.0, timestamp):.3f}",
        "-i", str(path),
        "-frames:v", "1",
        "-an", "-sn", "-dn",
        "-vf", f"scale={width}:{height}:flags=bilinear,format=gray",
        "-f", "rawvideo", "-",
    ]
    proc = run_command(cmd, timeout=180)
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="replace").strip().splitlines()
        message = detail[-1] if detail else f"ffmpeg exit {proc.returncode}"
        raise OSError(message[:300])
    return pixels_from_raw(proc.stdout, width * height)


def hash_video(path: Path, cfg: Config) -> tuple[tuple[str, ...], bytes, float | None]:
    duration = probe_duration(path, cfg)
    if duration is None:
        times = [0.0] * cfg.samples
        known: float | None = None
    else:
        times = [duration * (index + 1) / (cfg.samples + 1) for index in range(cfg.samples)]
        known = duration
    width = cfg.hash_size + 1
    height = cfg.hash_size
    hashes: list[str] = []
    thumbs: list[bytes] = []
    for timestamp in times:
        if UI.cancel.is_set():
            raise ScanStopped()
        pixels = frame_pixels(path, timestamp, cfg)
        digest, thumb = fingerprint(pixels, width, height, cfg.hash_size)
        hashes.append(digest)
        thumbs.append(thumb)
    return tuple(hashes), b"".join(thumbs), known


def hash_one(path: Path, root: Path, cfg: Config) -> MediaFile | HashError:
    if UI.cancel.is_set():
        raise ScanStopped()
    UI.activity(line=str(path))
    try:
        kind = "video" if path.suffix.lower() in VIDEO_EXT else "image"
        size = path.stat().st_size
        if kind == "video":
            dhashes, thumb, duration = hash_video(path, cfg)
        else:
            dhashes, thumb = hash_image(path, cfg)
            duration = None
        return MediaFile(path, root, kind, dhashes, thumb, duration, size)
    except ScanStopped:
        raise
    except Exception as exc:
        return HashError(path, str(exc)[:500])


def check_root(raw: Path) -> Path:
    try:
        resolved = raw.expanduser().resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"Directory does not exist: {raw}") from exc
    except OSError as exc:
        raise ValueError(f"Directory could not be opened: {raw} ({exc})") from exc
    if not resolved.is_dir():
        raise ValueError(f"Not a directory: {resolved}")
    if str(resolved).lower() in FORBIDDEN_ROOTS:
        raise ValueError(
            f"Refusing to scan {resolved}. Pass a folder on the drive, not a system directory."
        )
    return resolved


def validate_root(raw: Path) -> Path:
    try:
        return check_root(raw)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc


def walk_media(root: Path, label: str) -> list[Path]:
    found: list[Path] = []
    examined = 0
    last_note = 0.0

    def on_error(err: OSError) -> None:
        print(f"Cannot read {err.filename}: {err.strerror}", file=sys.stderr)

    def note(dirpath: str) -> str:
        try:
            folder = Path(dirpath).relative_to(root).as_posix()
        except ValueError:
            folder = dirpath
        if not folder or folder == ".":
            folder = root.name
        if len(folder) > 80:
            folder = "…" + folder[-79:]
        return f"Looking through {label}. {len(found)} pictures and videos found. {folder}"

    UI.activity(f"Looking through {label}. 0 pictures and videos found.")
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=on_error):
        if UI.cancel.is_set():
            raise ScanStopped()
        dirnames[:] = [name for name in dirnames if name.lower() not in SKIP_DIR_NAMES]
        now = time.monotonic()
        if now - last_note >= 0.1:
            UI.activity(note(dirpath))
            last_note = now
        for name in filenames:
            if UI.cancel.is_set():
                raise ScanStopped()
            examined += 1
            if name.startswith("._") or name == ".DS_Store":
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in MEDIA_EXT:
                if examined % 400 == 0:
                    UI.activity(note(dirpath))
                continue
            path = Path(dirpath) / name
            try:
                info = path.lstat()
            except OSError as exc:
                print(f"Cannot stat {path}: {exc}", file=sys.stderr)
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
                continue
            found.append(path.resolve())
            UI.activity(note(dirpath), line=str(path))
    UI.activity(f"Finished looking through {label}. {len(found)} pictures and videos.")
    return found


def scan_both(roots: list[Path]) -> list[tuple[Path, Path]]:
    items: list[tuple[Path, Path]] = []
    seen: dict[Path, Path] = {}
    labels = ("Source", "Scanned")
    for index, root in enumerate(roots):
        label = labels[index] if index < len(labels) else f"Folder {index + 1}"
        print(f"Scanning {root}", file=sys.stderr)
        for path in walk_media(root, label):
            owner = seen.get(path)
            if owner is not None:
                print(f"Already claimed by {owner}, skipping {path}", file=sys.stderr)
                continue
            if not path.is_relative_to(root):
                print(f"Skipping {path} because it resolves outside {root}", file=sys.stderr)
                continue
            seen[path] = root
            items.append((path, root))
    return items


def count_kinds(items: list[tuple[Path, Path]], root: Path) -> tuple[int, int]:
    images = 0
    videos = 0
    for path, owner in items:
        if owner != root:
            continue
        if path.suffix.lower() in VIDEO_EXT:
            videos += 1
        else:
            images += 1
    return images, videos


def cache_algo(cfg: Config) -> str:
    return f"dhash{cfg.hash_size}-samples{cfg.samples}"


def cache_path() -> Path:
    return Path(__file__).resolve().parent / CACHE_NAME


def clean_cache() -> str | None:
    """Delete the hash database. Pictures, videos, and MarkedFiles stay in place."""
    with UI.lock:
        if UI.running:
            return "A scan is running. Stop it before cleaning the database."
        removed: list[str] = []
        problems: list[str] = []
        base = cache_path()
        for path in (base, Path(str(base) + "-wal"), Path(str(base) + "-shm")):
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError as exc:
                problems.append(f"{path.name}: {exc.strerror or exc}")
                continue
            removed.append(path.name)
        if problems:
            message = "Could not remove " + "; ".join(problems) + ". Photos and videos were not changed."
        elif removed:
            message = (
                "Cleaned the hash database (" + ", ".join(removed) + "). "
                "The next scan hashes every picture and video again. "
                "Photos and videos were not changed."
            )
        else:
            message = "The hash database is already empty. Photos and videos were not changed."
        UI.lines.clear()
        UI.done = 0
        UI.total = 0
        UI.action = "Ready"
        UI.message = message
        UI.eta.reset()
        return message if problems else None


class HashCache:
    """Saved hashes beside the script. A matching size and mtime is reused."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hashes (
                root TEXT NOT NULL,
                relpath TEXT NOT NULL,
                size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                kind TEXT NOT NULL,
                dhashes TEXT NOT NULL,
                thumb BLOB NOT NULL,
                duration REAL,
                algo TEXT NOT NULL,
                PRIMARY KEY (root, relpath)
            )
            """
        )
        self.lock = threading.Lock()

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    def get(
        self,
        root: str,
        relpath: str,
        size: int,
        mtime_ns: int,
        algo: str,
    ) -> tuple[str, tuple[str, ...], bytes, float | None] | None:
        with self.lock:
            row = self.conn.execute(
                """
                SELECT kind, dhashes, thumb, duration
                FROM hashes
                WHERE root = ? AND relpath = ? AND size = ? AND mtime_ns = ? AND algo = ?
                """,
                (root, relpath, size, mtime_ns, algo),
            ).fetchone()
        if row is None:
            return None
        kind, dhashes, thumb, duration = row
        return kind, tuple(part for part in str(dhashes).split(",") if part), bytes(thumb), duration

    def put(
        self,
        root: str,
        relpath: str,
        size: int,
        mtime_ns: int,
        kind: str,
        dhashes: tuple[str, ...],
        thumb: bytes,
        duration: float | None,
        algo: str,
    ) -> None:
        with self.lock:
            self.conn.execute(
                """
                INSERT INTO hashes (
                    root, relpath, size, mtime_ns, kind, dhashes, thumb, duration, algo
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(root, relpath) DO UPDATE SET
                    size = excluded.size,
                    mtime_ns = excluded.mtime_ns,
                    kind = excluded.kind,
                    dhashes = excluded.dhashes,
                    thumb = excluded.thumb,
                    duration = excluded.duration,
                    algo = excluded.algo
                """,
                (root, relpath, size, mtime_ns, kind, ",".join(dhashes), thumb, duration, algo),
            )


def hash_all(
    items: list[tuple[Path, Path]],
    cfg: Config,
    cache: HashCache | None = None,
    on_progress=None,
) -> tuple[list[MediaFile], list[HashError], int]:
    files: list[MediaFile] = []
    errors: list[HashError] = []
    pending: list[tuple[Path, Path, int, int, str, str]] = []
    algo = cache_algo(cfg)
    reused = 0
    total = len(items)
    for index, (path, root) in enumerate(items, start=1):
        if UI.cancel.is_set():
            raise ScanStopped()
        try:
            info = path.stat()
        except OSError as exc:
            errors.append(HashError(path, str(exc)[:500]))
            UI.activity(
                f"Checking saved hashes. {index}/{total}. {len(pending)} need a new hash.",
                line=f"unreadable {path}",
                done=index,
                total=total,
            )
            continue
        relpath = path.relative_to(root).as_posix()
        root_key = str(root)
        hit = None
        if cache is not None:
            hit = cache.get(root_key, relpath, info.st_size, getattr(info, "st_mtime_ns", int(info.st_mtime * 1e9)), algo)
        if hit is None:
            mtime_ns = getattr(info, "st_mtime_ns", int(info.st_mtime * 1e9))
            pending.append((path, root, info.st_size, mtime_ns, relpath, root_key))
            UI.activity(
                f"Checking saved hashes. {index}/{total}. {len(pending)} need a new hash.",
                line=str(path),
                done=index,
                total=total,
            )
            continue
        kind, dhashes, thumb, duration = hit
        files.append(MediaFile(path, root, kind, dhashes, thumb, duration, info.st_size))
        reused += 1
        UI.activity(
            f"Checking saved hashes. {index}/{total}. Reused {reused}.",
            line=f"reused {path}",
            done=index,
            total=total,
        )
    fresh_total = len(pending)
    done = reused
    if fresh_total:
        workers = max(1, min(cfg.workers, fresh_total))
        print(
            f"Reused {reused} saved hash(es). Hashing {fresh_total} file(s) with {workers} worker(s).",
            file=sys.stderr,
        )
    elif total:
        print(f"Reused {reused} saved hash(es). No files need a new hash.", file=sys.stderr)
    interactive = sys.stderr.isatty()
    meta = {
        path: (size, mtime_ns, relpath, root_key)
        for path, _root, size, mtime_ns, relpath, root_key in pending
    }
    if not pending:
        if on_progress is not None:
            on_progress(done, total, reused, 0, "")
        errors.sort(key=lambda item: str(item.path))
        return files, errors, reused
    pool = ThreadPoolExecutor(max_workers=max(1, min(cfg.workers, fresh_total)))
    futures = [pool.submit(hash_one, path, root, cfg) for path, root, *_rest in pending]
    closed = False
    try:
        for future in as_completed(futures):
            if UI.cancel.is_set():
                raise ScanStopped()
            result = future.result()
            done += 1
            fresh = done - reused
            if interactive or done == total or fresh % 25 == 0:
                prefix = "\r" if interactive else ""
                end = "" if interactive else "\n"
                print(
                    f"{prefix}Hashed {done}/{total}  new {fresh}  saved {reused}  {result.path.name[:40]:<40}",
                    end=end,
                    file=sys.stderr,
                    flush=True,
                )
            if on_progress is not None:
                on_progress(done, total, reused, fresh, str(result.path))
            if isinstance(result, HashError):
                errors.append(result)
                continue
            files.append(result)
            if cache is not None and result.path in meta:
                size, mtime_ns, relpath, root_key = meta[result.path]
                cache.put(
                    root_key,
                    relpath,
                    size,
                    mtime_ns,
                    result.kind,
                    result.dhashes,
                    result.thumb,
                    result.duration,
                    algo,
                )
    except KeyboardInterrupt:
        for future in futures:
            future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        closed = True
        print(file=sys.stderr)
        print(
            f"Stopped. {done - reused} new hash(es) are already saved in {cache_path()}.",
            file=sys.stderr,
        )
        raise
    finally:
        if not closed:
            for future in futures:
                if UI.cancel.is_set():
                    future.cancel()
            pool.shutdown(wait=True, cancel_futures=UI.cancel.is_set())
    print(file=sys.stderr)
    errors.sort(key=lambda item: str(item.path))
    return files, errors, reused


def similar(left: MediaFile, right: MediaFile, cfg: Config) -> bool:
    if left.kind != right.kind or len(left.dhashes) != len(right.dhashes):
        return False
    if not durations_close(left, right):
        return False
    if not thumbs_close(left, right, cfg):
        return False
    worst = 0
    for a, b in zip(left.dhashes, right.dhashes):
        worst = max(worst, hamming_hex(a, b))
    return worst <= cfg.threshold


def bit_bands(digest: str, parts: int) -> tuple[str, ...]:
    """Split a hash into parts. A distance below `parts` always shares one part."""
    bits = len(digest) * 4
    value = int(digest, 16)
    base = bits // parts
    extra = bits % parts
    bands: list[str] = []
    shift = bits
    for index in range(parts):
        width = base + (1 if index < extra else 0)
        shift -= width
        chunk = (value >> shift) & ((1 << width) - 1)
        bands.append(f"{index}:{chunk:x}")
    return tuple(bands)


class UnionFind:
    def __init__(self, count: int) -> None:
        self.parent = list(range(count))

    def find(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def union(self, left: int, right: int) -> None:
        ra = self.find(left)
        rb = self.find(right)
        if ra != rb:
            self.parent[rb] = ra


def band_pairs(files: list[MediaFile], parts: int, max_bucket: int = 400) -> list[tuple[int, int]]:
    """Pairs that share a hash band. Large common bands are skipped."""
    if not files or parts < 1:
        return []
    slots = len(files[0].dhashes)
    if slots == 1:
        index: dict[str, list[int]] = defaultdict(list)
        for file_index, item in enumerate(files):
            for band in bit_bands(item.dhashes[0], parts):
                index[band].append(file_index)
        pairs: set[tuple[int, int]] = set()
        for bucket in index.values():
            if len(bucket) < 2 or len(bucket) > max_bucket:
                continue
            unique = list(dict.fromkeys(bucket))
            for left in range(len(unique)):
                for right in range(left + 1, len(unique)):
                    pair = (unique[left], unique[right])
                    if pair[0] > pair[1]:
                        pair = (pair[1], pair[0])
                    pairs.add(pair)
        return list(pairs)

    counts: dict[tuple[int, int], int] = defaultdict(int)
    for slot in range(slots):
        index = defaultdict(list)
        for file_index, item in enumerate(files):
            for band in bit_bands(item.dhashes[slot], parts):
                index[band].append(file_index)
        matched: set[tuple[int, int]] = set()
        for bucket in index.values():
            if len(bucket) < 2 or len(bucket) > max_bucket:
                continue
            unique = list(dict.fromkeys(bucket))
            for left in range(len(unique)):
                for right in range(left + 1, len(unique)):
                    pair = (unique[left], unique[right])
                    if pair[0] > pair[1]:
                        pair = (pair[1], pair[0])
                    matched.add(pair)
        for pair in matched:
            counts[pair] += 1
    return [pair for pair, count in counts.items() if count >= slots]


def group_similar(files: list[MediaFile], cfg: Config) -> list[list[MediaFile]]:
    """Group files that directly match. Used for reports, not for the move decision."""
    groups: list[list[MediaFile]] = []
    by_kind: dict[str, list[MediaFile]] = defaultdict(list)
    for item in files:
        by_kind[item.kind].append(item)
    for kind_files in by_kind.values():
        count = len(kind_files)
        if count < 2:
            continue
        union = UnionFind(count)
        buckets: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for index, item in enumerate(kind_files):
            buckets[item.dhashes].append(index)
        for indexes in buckets.values():
            clusters: list[list[int]] = []
            ordered = sorted(indexes, key=lambda index: str(kind_files[index].path))
            for index in ordered:
                item = kind_files[index]
                for cluster in clusters:
                    rep = kind_files[cluster[0]]
                    if thumbs_close(item, rep, cfg) and durations_close(item, rep):
                        cluster.append(index)
                        break
                else:
                    clusters.append([index])
            for cluster in clusters:
                for index in cluster[1:]:
                    union.union(cluster[0], index)
        if cfg.threshold > 0:
            for left, right in band_pairs(kind_files, cfg.threshold + 1):
                if union.find(left) == union.find(right):
                    continue
                if similar(kind_files[left], kind_files[right], cfg):
                    union.union(left, right)
        grouped: dict[int, list[MediaFile]] = defaultdict(list)
        for index, item in enumerate(kind_files):
            grouped[union.find(index)].append(item)
        groups.extend(group for group in grouped.values() if len(group) >= 2)
    return groups


class PrimaryIndex:
    """Lookup of files under the primary directory, by exact hash and by hash band."""

    def __init__(self, files: list[MediaFile], cfg: Config) -> None:
        self.files = files
        self.cfg = cfg
        self.exact: dict[tuple[str, ...], list[MediaFile]] = defaultdict(list)
        self.bands: dict[tuple[int, str], list[MediaFile]] = defaultdict(list)
        parts = cfg.threshold + 1
        for item in files:
            self.exact[item.dhashes].append(item)
            if cfg.threshold <= 0:
                continue
            for slot, digest in enumerate(item.dhashes):
                for band in bit_bands(digest, parts):
                    self.bands[(slot, band)].append(item)

    def best(self, item: MediaFile) -> MediaFile | None:
        found: list[MediaFile] = []
        seen: set[Path] = set()

        def consider(other: MediaFile) -> None:
            if other.path in seen:
                return
            seen.add(other.path)
            if similar(item, other, self.cfg):
                found.append(other)

        for other in self.exact.get(item.dhashes, []):
            consider(other)
        if self.cfg.threshold > 0:
            for other in self._band_hits(item):
                consider(other)
        if not found:
            return None
        return min(found, key=lambda other: str(other.path))

    def _band_hits(self, item: MediaFile, max_bucket: int = 400) -> list[MediaFile]:
        parts = self.cfg.threshold + 1
        if len(item.dhashes) == 1:
            hits: list[MediaFile] = []
            for band in bit_bands(item.dhashes[0], parts):
                bucket = self.bands.get((0, band), [])
                if 0 < len(bucket) <= max_bucket:
                    hits.extend(bucket)
            return hits
        counts: dict[Path, int] = defaultdict(int)
        objects: dict[Path, MediaFile] = {}
        for slot, digest in enumerate(item.dhashes):
            matched: set[Path] = set()
            for band in bit_bands(digest, parts):
                bucket = self.bands.get((slot, band), [])
                if not bucket or len(bucket) > max_bucket:
                    continue
                for other in bucket:
                    matched.add(other.path)
                    objects[other.path] = other
            for path in matched:
                counts[path] += 1
        need = len(item.dhashes)
        return [objects[path] for path, count in counts.items() if count >= need]


def make_move(item: MediaFile, scanned: Path, tag: str, keep: MediaFile | None) -> Move:
    notes: list[str] = []
    if file_is_low_detail(item) or (keep is not None and file_is_low_detail(keep)):
        notes.append("LOW-DETAIL")
    if item.kind == "video" and (item.duration is None or (keep is not None and keep.duration is None)):
        notes.append("UNKNOWN-DURATION")
    relative = item.path.relative_to(scanned)
    return Move(
        source=item.path,
        dest=scanned / tag / relative,
        root=scanned,
        kind=item.kind,
        note=",".join(notes),
        hash_hex=",".join(item.dhashes),
        tag=tag,
        keep=None if keep is None else keep.path,
    )


def build_plan(files: list[MediaFile], source: Path, scanned: Path, cfg: Config) -> Plan:
    source_files = [item for item in files if item.root == source]
    scanned_files = [item for item in files if item.root == scanned]
    source_index = PrimaryIndex(source_files, cfg)
    scanned_index = PrimaryIndex(scanned_files, cfg)
    duplicated: list[Move] = []
    not_on_source: list[Move] = []
    total = len(scanned_files)
    for index, item in enumerate(scanned_files, start=1):
        if index == 1 or index == total or index % 200 == 0:
            if UI.cancel.is_set():
                raise ScanStopped()
            UI.activity(
                f"Comparing Scanned with Source. {index}/{total}.",
                done=index,
                total=total,
            )
        match = source_index.best(item)
        if match is None:
            not_on_source.append(make_move(item, scanned, TAG_NOT_ON_SOURCE, None))
        else:
            duplicated.append(make_move(item, scanned, TAG_DUPLICATED, match))
    source_only = sum(1 for item in source_files if scanned_index.best(item) is None)
    duplicated.sort(key=lambda item: str(item.source))
    not_on_source.sort(key=lambda item: str(item.source))
    return Plan(duplicated, not_on_source, source_only)


def print_capped(lines: list[str], cap: int = LIST_CAP) -> None:
    for line in lines[:cap]:
        print(line)
    extra = len(lines) - cap
    if extra > 0:
        print(f"  ... and {extra} more")


def print_plan(source: Path, scanned: Path, plan: Plan, errors: list[HashError]) -> None:
    print()
    print(f"Source (master, not modified): {source}")
    print(f"Scanned (this drive is tagged): {scanned}")
    print(f"Duplicates on Scanned, marked {TAG_DUPLICATED}: {len(plan.duplicated)}")
    print(f"On Scanned but not on Source, marked {TAG_NOT_ON_SOURCE}: {len(plan.not_on_source)}")
    print(f"Only on Source, left alone: {plan.source_only}")
    if errors:
        print()
        print(f"Unreadable media files, left in place: {len(errors)}")
        print_capped([f"  {item.path}: {item.message}" for item in errors])


def clean_field(value: object) -> str:
    return str(value).replace("\t", " ").replace("\n", " ")


def unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest
    for number in range(2, 10000):
        candidate = dest.with_name(f"{dest.stem}__{number}{dest.suffix}")
        if not candidate.exists():
            return candidate
    raise OSError(f"too many name collisions for {dest}")


def marked_text(
    source: Path,
    scanned: Path,
    tag: str,
    moves: list[Move],
    outcomes: dict[Path, str],
) -> str:
    lines = [
        "DirSync marked files",
        f"Tag: {tag}",
        f"Source (master, not modified): {source}",
        f"Scanned: {scanned}",
        f"When: {datetime.now().isoformat(timespec='seconds')}",
        f"Count: {len(moves)}",
        "",
    ]
    if tag == TAG_DUPLICATED:
        lines.append("These files on the Scanned drive match a picture or video on the Source drive.")
    else:
        lines.append("These files are on the Scanned drive and do not match anything on the Source drive.")
    lines.append("Nothing is deleted. The Source drive is not changed.")
    lines.append("")
    for item in moves:
        status = outcomes.get(item.source, "planned")
        lines.append(clean_field(item.source))
        if item.keep is not None:
            lines.append(f"  matches: {clean_field(item.keep)}")
        lines.append(f"  to: {clean_field(item.dest)}")
        lines.append(f"  status: {clean_field(status)}")
        if item.note:
            lines.append(f"  note: {item.note}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_marked(
    source: Path,
    scanned: Path,
    tag: str,
    moves: list[Move],
    outcomes: dict[Path, str],
) -> Path:
    folder = scanned / tag
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / MARKED_FILES
    path.write_text(marked_text(source, scanned, tag, moves, outcomes), encoding="utf-8")
    return path


def place(item: Move) -> Path:
    if any(part.lower() in TAG_NAMES for part in item.source.parts):
        raise OSError("refusing to move a file already inside a tag folder")
    if not item.source.is_file() or item.source.is_symlink():
        raise OSError("source is missing or not a regular file")
    folder = item.root / item.tag
    if not item.dest.is_relative_to(folder):
        raise OSError(f"destination escaped {item.tag}")
    item.dest.parent.mkdir(parents=True, exist_ok=True)
    dest = unique_dest(item.dest)
    shutil.move(str(item.source), str(dest))
    return dest


def relocate_marks(moves: list[Move]) -> dict[Path, str]:
    outcomes: dict[Path, str] = {}
    total = len(moves)
    for index, item in enumerate(moves, start=1):
        if UI.cancel.is_set():
            UI.activity(f"Move stopped. {index - 1} of {total} files were already moved.")
            break
        UI.activity(f"Moving {index}/{total}.", line=str(item.source), done=index, total=total)
        try:
            dest = place(item)
        except OSError as exc:
            print(f"FAILED {item.source}: {exc}", file=sys.stderr)
            outcomes[item.source] = f"failed: {exc}"
            continue
        outcomes[item.source] = "moved"
        print(f"moved {item.source} -> {dest}")
    return outcomes


def print_banner(source: Path, scanned: Path, relocate: bool, cfg: Config) -> None:
    mode = "RELOCATE (--relocateFiles)" if relocate else "MARK ONLY"
    print(f"DirSync  [{mode}]")
    print(f"Source (master, not modified): {source}")
    print(f"Scanned: {scanned}")
    print("Pictures and videos only. Other files are ignored.")
    print(
        f"Hash: dHash {cfg.hash_size} (perceptual difference hash for pictures) "
        f"plus a 4x4 brightness check (MAE <= {cfg.mae_max:g})."
    )
    print(
        f"Videos: {cfg.samples} frames spread through the file, each dHashed. "
        "Durations must be close."
    )
    print(f"Two files match when each hashed frame differs by at most {cfg.threshold} bits.")
    if Image is None:
        print("Pillow is not installed, so pictures are hashed with ffmpeg and this will be slower.")
    print(f"Saved hashes: {cache_path()}")
    print("A file is hashed again only when its size or modified time changed.")
    print(f"Marked lists are written to {TAG_DUPLICATED}/{MARKED_FILES} and {TAG_NOT_ON_SOURCE}/{MARKED_FILES}.")
    if relocate:
        print("Matching files on the Scanned drive will be moved into those folders. Nothing is deleted.")
    else:
        print("No files will be moved. Pass --relocateFiles to move the marked files on the Scanned drive.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="media_dedup.py",
        description=(
            "Hash pictures and videos on a Source drive and a Scanned drive. "
            "Mark duplicates and files missing from Source. "
            "Move files on the Scanned drive only when --relocateFiles is set."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  py media_dedup.py\n"
            "  python media_dedup.py D:\\Source E:\\Scanned\n"
            "  python media_dedup.py D:\\Source E:\\Scanned --relocateFiles\n"
            "\n"
            "The Source drive is never modified.\n"
            "Tag_Duplicated and Tag_NotOnSource are created on the Scanned drive.\n"
            "Each one contains MarkedFiles. Nothing is deleted.\n"
        ),
    )
    parser.add_argument("source", nargs="?", type=Path, help="Master drive. Files here are never moved or deleted.")
    parser.add_argument("scanned", nargs="?", type=Path, help="Drive to classify and, with --relocateFiles, reorganize.")
    parser.add_argument(
        "--relocateFiles",
        action="store_true",
        dest="relocate_files",
        help="Move marked files on the Scanned drive into Tag_Duplicated and Tag_NotOnSource.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Open the DirSync window. This also happens when the folders are left out.",
    )
    parser.add_argument("--port", type=int, default=8765, help="Port for --ui. Default 8765.")
    parser.add_argument(
        "--threshold",
        type=int,
        default=8,
        help=(
            "Max dHash bit distance per frame. Default 8, so a re-saved picture still matches. "
            "Use 0 for identical perceptual hashes only."
        ),
    )
    parser.add_argument(
        "--mae",
        type=float,
        default=15,
        help="Max average brightness difference on the 4x4 check. Default 15.",
    )
    parser.add_argument(
        "--hash-size",
        type=int,
        default=16,
        help="dHash width. Even number from 4 to 32. Default 16 (256 bits).",
    )
    parser.add_argument(
        "--video-samples",
        type=int,
        default=4,
        help="How many frames to hash from each video. Default 4.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(2, min(4, os.cpu_count() or 2)),
        help="How many files to hash at once. Default is up to 4.",
    )
    return parser


def make_config(args: argparse.Namespace) -> Config:
    if args.hash_size < 4 or args.hash_size > 32 or args.hash_size % 2:
        print("--hash-size must be an even number from 4 to 32.", file=sys.stderr)
        raise SystemExit(1)
    if args.video_samples < 1 or args.video_samples > 8:
        print("--video-samples must be from 1 to 8.", file=sys.stderr)
        raise SystemExit(1)
    if args.threshold < 0:
        print("--threshold must be 0 or greater.", file=sys.stderr)
        raise SystemExit(1)
    if args.threshold > 24:
        print(
            "Warning: a threshold above 24 can treat different pictures as the same.",
            file=sys.stderr,
        )
    if args.mae < 0:
        print("--mae must be 0 or greater.", file=sys.stderr)
        raise SystemExit(1)
    if args.workers < 1:
        print("--workers must be 1 or greater.", file=sys.stderr)
        raise SystemExit(1)
    sips = "/usr/bin/sips"
    return Config(
        hash_size=args.hash_size,
        samples=args.video_samples,
        threshold=args.threshold,
        mae_max=args.mae,
        workers=args.workers,
        ffmpeg=find_ffmpeg(),
        ffprobe=find_tool("ffprobe"),
        sips=sips if os.path.isfile(sips) and os.access(sips, os.X_OK) else None,
    )


def publish_marks(
    source: Path,
    scanned: Path,
    plan: Plan,
    outcomes: dict[Path, str],
) -> None:
    duplicated = write_marked(source, scanned, TAG_DUPLICATED, plan.duplicated, outcomes)
    missing = write_marked(source, scanned, TAG_NOT_ON_SOURCE, plan.not_on_source, outcomes)
    print(f"Marked files: {duplicated}")
    print(f"Marked files: {missing}")


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DirSync</title>
<style>
  body { font-family: Georgia, serif; margin: 2rem auto; max-width: 46rem; color: #1c1915; background: #f6f3ec; }
  h1 { font-weight: normal; margin-bottom: 0.2rem; }
  p.note { color: #5c564c; }
  label { display: block; margin-top: 0.8rem; }
  input[type=text] { width: 100%; box-sizing: border-box; padding: 0.45rem; font: 1rem Consolas, monospace; }
  button { margin-top: 1rem; margin-right: 0.5rem; padding: 0.45rem 0.8rem; }
  .bar { position: relative; height: 2rem; margin-top: 1rem; background: #e4ded2; color: #1c1915; overflow: hidden; }
  .bar.running { background: #3f6b4e; color: #f6f3ec; }
  .bar > div { position: absolute; left: 0; top: 0; bottom: 0; width: 0; background: rgba(255,255,255,0.28); }
  .bar > span { position: relative; z-index: 1; display: block; line-height: 2rem; padding: 0 0.7rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar.has-eta > #action { padding-right: 8.5rem; }
  #eta { position: absolute; right: 0.7rem; top: 0; z-index: 2; line-height: 2rem; }
  pre { white-space: pre-wrap; background: #fff; padding: 0.8rem; max-height: 24rem; overflow: auto; }
</style>
</head>
<body>
<h1>DirSync</h1>
<p class="note">The Source drive is not changed. Hashes are saved as each file finishes, in DirSyncCache.sqlite next to the script. Stop ends the scan and leaves MarkedFiles unchanged. Closing this page does not stop the scan. Closing the command window does.</p>
<label>Source (master)
  <input id="source" type="text" value="__SOURCE__" placeholder="Source folder">
</label>
<label>Scanned
  <input id="scanned" type="text" value="__SCANNED__" placeholder="Scanned folder">
</label>
<button id="start" type="button">Scan and write MarkedFiles</button>
<button id="stop" type="button" disabled>Stop</button>
<button id="move" type="button" disabled>Relocate marked files</button>
<button id="clean" type="button">Clean DB</button>
<div class="bar" id="bar"><div id="fill"></div><span id="action">Ready</span><span id="eta"></span></div>
<pre id="log">Ready.</pre>
<script>
const log = document.getElementById("log");
const fill = document.getElementById("fill");
const bar = document.getElementById("bar");
const action = document.getElementById("action");
const eta = document.getElementById("eta");
const move = document.getElementById("move");
const stop = document.getElementById("stop");
let slide = 0;
async function tick() {
  const data = await (await fetch("/api/status")).json();
  action.textContent = data.action || "Ready";
  eta.textContent = data.eta || "";
  bar.classList.toggle("running", !!data.running);
  bar.classList.toggle("has-eta", !!data.eta);
  if (data.total) {
    fill.style.width = Math.round(100 * data.done / data.total) + "%";
    fill.style.marginLeft = "0";
  } else if (data.running) {
    slide = (slide + 10) % 70;
    fill.style.width = "32%";
    fill.style.marginLeft = slide + "%";
  } else {
    fill.style.width = "0";
    fill.style.marginLeft = "0";
  }
  log.textContent = data.message || "Ready.";
  log.scrollTop = 0;
  move.disabled = !data.can_relocate || data.running;
  document.getElementById("start").disabled = data.running;
  document.getElementById("clean").disabled = data.running;
  stop.disabled = !data.running || data.stopping;
}
async function post(url, body) {
  const response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) log.textContent = data.error || "Request failed.";
}
document.getElementById("start").onclick = () => post("/api/start", {
  source: document.getElementById("source").value,
  scanned: document.getElementById("scanned").value
});
move.onclick = () => post("/api/relocate", {});
stop.onclick = () => post("/api/stop", {});
document.getElementById("clean").onclick = () => {
  if (!confirm("Delete saved hashes in DirSyncCache.sqlite? The next scan hashes every picture and video again. Photos and videos are not deleted.")) return;
  post("/api/clean", {});
};
setInterval(tick, 400);
tick();
</script>
</body>
</html>
"""


def task_name(action: str) -> str:
    """Stable name for one bar step, so a new step starts a new estimate."""
    first = action.split(".", 1)[0].strip().lower()
    for name in (
        "looking through source",
        "looking through scanned",
        "looking through",
        "checking saved hashes",
        "hashing",
        "comparing",
        "moving",
    ):
        if first.startswith(name):
            return name
    return first


def format_eta(seconds: float) -> str:
    """Coarse remaining time: ETA 10 Min, ETA 1 Hr, ETA 1 Hr 30 Min."""
    if seconds < 45:
        return "ETA < 1 Min"
    minutes = seconds / 60.0
    if minutes < 10:
        return f"ETA {max(1, int(round(minutes)))} Min"
    if minutes < 60:
        shown = max(10, int(minutes / 5.0 + 0.5) * 5)
        if shown >= 60:
            return "ETA 1 Hr"
        return f"ETA {shown} Min"
    hours = int(minutes // 60)
    rem = minutes - hours * 60
    if hours >= 48:
        days = max(2, int(round(hours / 24.0)))
        return f"ETA {days} Days"
    if rem >= 45:
        hours += 1
        rem = 0
        if hours >= 48:
            return "ETA 2 Days"
    elif rem >= 15:
        rem = 30
    else:
        rem = 0
    if rem:
        return f"ETA {hours} Hr {rem} Min"
    return f"ETA {hours} Hr"


def blended_rate(
    origin: tuple[float, int],
    samples: list[tuple[float, int]],
    done: int,
    now: float,
) -> float | None:
    """Items per second, averaged across the whole step, the last minute, and the last 15 seconds."""
    start_t, start_d = origin
    rates: list[float] = []
    long_span = now - start_t
    long_delta = done - start_d
    if long_span >= 2 and long_delta >= 1:
        rates.append(long_delta / long_span)
    for window, minimum in ((15.0, 8.0), (60.0, 25.0)):
        if long_span < window:
            continue
        target = now - window
        anchor_t, anchor_d = start_t, start_d
        for stamp, count in samples:
            if stamp <= target:
                anchor_t, anchor_d = stamp, count
            else:
                break
        span = now - anchor_t
        delta = done - anchor_d
        if span >= minimum and delta >= 1:
            rates.append(delta / span)
    if not rates:
        return None
    return sum(rates) / len(rates)


class ThroughputEta:
    """Remaining time from the average of a few throughput windows."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.phase = ""
        self.total = 0
        self.origin: tuple[float, int] | None = None
        self.samples: list[tuple[float, int]] = []

    def observe(self, phase: str, done: int, total: int, now: float) -> None:
        if (
            phase != self.phase
            or total != self.total
            or (self.origin is not None and done < self.origin[1])
        ):
            self.phase = phase
            self.total = total
            self.origin = None
            self.samples = []
        if total <= 0 or done >= total:
            return
        if self.origin is None:
            self.origin = (now, done)
            self.samples = [(now, done)]
            return
        if now - self.samples[-1][0] >= 0.5:
            self.samples.append((now, done))
            cutoff = now - 180.0
            if self.samples[0][0] < cutoff:
                self.samples = [item for item in self.samples if item[0] >= cutoff]

    def label(self, phase: str, done: int, total: int, now: float) -> str:
        if (
            self.origin is None
            or phase != self.phase
            or total != self.total
            or total <= 0
            or done >= total
            or done <= self.origin[1]
        ):
            return ""
        rate = blended_rate(self.origin, self.samples, done, now)
        if rate is None or rate <= 0:
            return ""
        return format_eta((total - done) / rate)


def action_from_status(status: str) -> str:
    """Short label for the bar. The box keeps the longer status and the file list."""
    first = status.split("\n", 1)[0].strip()
    lower = first.lower()
    count = re.search(r"(\d+)\s*/\s*(\d+)", first)
    counted = f"{count.group(1)} / {count.group(2)}" if count else ""

    def with_count(label: str) -> str:
        return f"{label} {counted}" if counted else label

    if lower.startswith("looking through source"):
        return "Looking through Source"
    if lower.startswith("looking through scanned"):
        return "Looking through Scanned"
    if lower.startswith("looking through"):
        return "Looking through folders"
    if lower.startswith("checking saved"):
        return with_count("Checking saved hashes")
    if lower.startswith("comparing"):
        return with_count("Comparing Scanned with Source")
    if lower.startswith("moving"):
        return with_count("Moving marked files")
    if lower.startswith("move stopped"):
        return "Move stopped"
    if lower.startswith("stopping"):
        return "Stopping"
    if lower.startswith("scan stopped"):
        return "Scan stopped"
    if lower.startswith("relocated") or lower.startswith("source:") or lower.startswith("no picture"):
        return "Finished"
    if lower.startswith("ready"):
        return "Ready"
    if lower.startswith("stopped"):
        return "Stopped"
    if "checked" in lower and count:
        return f"Hashing {counted}"
    sentence = first.split(". ", 1)[0]
    return sentence if len(sentence) <= 72 else sentence[:69] + "..."


class UiState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.running = False
        self.can_relocate = False
        self.done = 0
        self.total = 0
        self.action = "Ready"
        self.message = "Ready."
        self.lines: list[str] = []
        self.plan: Plan | None = None
        self.source: Path | None = None
        self.scanned: Path | None = None
        self.cfg: Config | None = None
        self.eta = ThroughputEta()

    def set(self, **kwargs: object) -> None:
        with self.lock:
            if kwargs.pop("clear_lines", False):
                self.lines.clear()
            if "message" in kwargs and "action" not in kwargs:
                self.action = action_from_status(str(kwargs["message"]))
            for key, value in kwargs.items():
                setattr(self, key, value)

    def activity(
        self,
        status: str | None = None,
        line: str | None = None,
        done: int | None = None,
        total: int | None = None,
        action: str | None = None,
    ) -> None:
        with self.lock:
            if status is not None:
                self.message = status
                headline = status.split("\n", 1)[0].strip()
                self.action = action if action is not None else headline
            elif action is not None:
                self.action = action
            if line:
                self.lines.append(line)
                if len(self.lines) > 100:
                    self.lines = self.lines[-100:]
            if done is not None:
                self.done = done
            if total is not None:
                self.total = total
            self.eta.observe(task_name(self.action), self.done, self.total, time.monotonic())

    def request_stop(self) -> bool:
        with self.lock:
            if not self.running:
                return False
            self.cancel.set()
            self.action = "Stopping"
            self.message = "Stopping after the current file. Hashes already saved are kept."
            return True

    def view(self) -> dict[str, object]:
        with self.lock:
            # The bar owns the status sentence. The box is only the files,
            # newest first, with no blank line before the rest of the list.
            if self.lines:
                body = "\n".join(reversed(self.lines))
            else:
                body = self.message
            eta = ""
            if self.running and not self.cancel.is_set():
                eta = self.eta.label(task_name(self.action), self.done, self.total, time.monotonic())
            return {
                "running": self.running,
                "stopping": self.cancel.is_set(),
                "can_relocate": self.can_relocate and self.plan is not None,
                "done": self.done,
                "total": self.total,
                "action": self.action,
                "eta": eta,
                "message": body,
            }


UI = UiState()


def format_status(
    source: Path,
    scanned: Path,
    plan: Plan,
    errors: list[HashError],
    reused: int,
    readable: int,
) -> str:
    return "\n".join([
        f"Source: {source}",
        f"Scanned: {scanned}",
        f"Readable hashes: {readable}",
        f"Reused from {cache_path()}: {reused}",
        f"Duplicates on Scanned: {len(plan.duplicated)}",
        f"On Scanned but not on Source: {len(plan.not_on_source)}",
        f"Only on Source: {plan.source_only}",
        f"Unreadable, left in place: {len(errors)}",
        f"Lists: {scanned / TAG_DUPLICATED / MARKED_FILES}",
        f"       {scanned / TAG_NOT_ON_SOURCE / MARKED_FILES}",
    ])


def execute_scan(source: Path, scanned: Path, cfg: Config, relocate: bool) -> int:
    """Shared by the command line and the window."""
    files: list[MediaFile] = []
    errors: list[HashError] = []
    reused = 0
    cache: HashCache | None = None
    try:
        UI.activity("Looking through the folders for pictures and videos.")
        items = scan_both([source, scanned])
        if UI.cancel.is_set():
            raise ScanStopped()
        for root, label in ((source, "Source"), (scanned, "Scanned")):
            images, videos = count_kinds(items, root)
            print(f"{label}: {images} pictures, {videos} videos")
            UI.activity(f"{label}: {images} pictures, {videos} videos.")
        if any(path.suffix.lower() in VIDEO_EXT for path, _root in items) and not cfg.ffmpeg:
            print("ffmpeg was not found. Videos will be reported as unreadable.", file=sys.stderr)
        cache = HashCache(cache_path())

        def on_progress(done: int, total: int, reused_count: int, fresh: int, name: str) -> None:
            UI.activity(
                f"Hashing {done}/{total}. Reused {reused_count}. Newly hashed {fresh}.",
                done=done,
                total=total,
            )

        try:
            if items:
                UI.activity(f"Checking saved hashes for {len(items)} files, then hashing what changed.")
                started = time.perf_counter()
                files, errors, reused = hash_all(items, cfg, cache, on_progress)
                elapsed = time.perf_counter() - started
                print(
                    f"Hash finished in {elapsed:.1f}s. Readable {len(files)}, "
                    f"reused {reused}, unreadable {len(errors)}."
                )
                print(f"Hash file: {cache.path}")
            else:
                print("No picture or video files found.")
                UI.activity("No picture or video files found.")
        finally:
            cache.close()
            cache = None
        if UI.cancel.is_set():
            raise ScanStopped()
        UI.activity("Comparing the Source drive with the Scanned drive.")
        plan = build_plan(files, source, scanned, cfg)
        if UI.cancel.is_set():
            raise ScanStopped()
        print_plan(source, scanned, plan, errors)
        outcomes = {item.source: "planned" for item in plan.duplicated + plan.not_on_source}
        if relocate:
            outcomes = relocate_marks(plan.duplicated + plan.not_on_source)
            for item in plan.duplicated + plan.not_on_source:
                outcomes.setdefault(item.source, "planned")
        publish_marks(source, scanned, plan, outcomes)
        summary = format_status(source, scanned, plan, errors, reused, len(files))
        if relocate:
            failed = sum(1 for status in outcomes.values() if status.startswith("failed"))
            moved = sum(1 for status in outcomes.values() if status == "moved")
            if UI.cancel.is_set():
                summary += (
                    f"\nMove stopped. Relocated {moved} file(s). Failed {failed}. "
                    "Files not reached were left in place."
                )
            else:
                summary += f"\nRelocated {moved} file(s). Failed {failed}."
            print(summary)
            UI.set(plan=plan, can_relocate=False, message=summary, clear_lines=True)
            print("The Source drive was not modified. Nothing was deleted.")
            return 1 if failed else 0
        summary += "\nNo files were moved. Use Relocate marked files in the window, or pass --relocateFiles."
        print(summary)
        UI.set(
            plan=plan,
            source=source,
            scanned=scanned,
            cfg=cfg,
            can_relocate=True,
            message=summary,
            clear_lines=True,
        )
        return 0
    except ScanStopped:
        print(
            "Scan stopped. MarkedFiles was not changed. Hashes already saved stay in the cache.",
            file=sys.stderr,
        )
        UI.set(
            plan=None,
            can_relocate=False,
            message=(
                "Scan stopped.\n"
                "MarkedFiles was not changed.\n"
                "Hashes already saved stay in the cache. The next scan skips those files."
            ),
        )
        return 0
    finally:
        if cache is not None:
            cache.close()


def folder_pair(source_text: str, scanned_text: str) -> tuple[Path, Path]:
    def one(text: str, label: str) -> Path:
        cleaned = text.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'":
            cleaned = cleaned[1:-1].strip()
        if not cleaned:
            raise ValueError(f"Choose the {label} folder.")
        try:
            return check_root(Path(cleaned))
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc

    source = one(source_text, "Source")
    scanned = one(scanned_text, "Scanned")
    if source == scanned or source.is_relative_to(scanned) or scanned.is_relative_to(source):
        raise ValueError(
            "Source and Scanned must be two separate folders. Neither folder may contain the other."
        )
    return source, scanned


def try_begin_scan(source_text: str, scanned_text: str) -> str | None:
    """Start a scan on a background thread. Return an error message, or None when it started."""
    with UI.lock:
        if UI.running:
            return "A scan is already running."
        UI.running = True
        UI.can_relocate = False
    try:
        source, scanned = folder_pair(source_text, scanned_text)
    except ValueError as exc:
        UI.set(running=False, message=str(exc))
        return str(exc)
    cfg = make_config(argparse.Namespace(
        hash_size=16,
        video_samples=4,
        threshold=8,
        mae=15,
        workers=max(2, min(4, os.cpu_count() or 2)),
    ))
    with UI.lock:
        UI.cancel.clear()
        UI.lines.clear()
        UI.done = 0
        UI.total = 0
        UI.plan = None
        UI.can_relocate = False
        UI.source = source
        UI.scanned = scanned
        UI.cfg = cfg
        UI.action = "Looking through folders"
        UI.message = "Starting the scan.\nLooking through the folders for pictures and videos."
        UI.eta.reset()

    def work() -> None:
        try:
            execute_scan(source, scanned, cfg, False)
        except Exception as exc:
            UI.set(message=f"Stopped: {exc}")
        finally:
            UI.set(running=False)

    threading.Thread(target=work, name="dirsync-scan", daemon=True).start()
    return None


def try_begin_relocate() -> str | None:
    with UI.lock:
        if UI.running or UI.plan is None or UI.source is None or UI.scanned is None:
            return "Scan first."
        plan = UI.plan
        source = UI.source
        scanned = UI.scanned
        UI.running = True
        UI.can_relocate = False
        UI.cancel.clear()
        UI.lines.clear()
        UI.eta.reset()

    def work() -> None:
        try:
            UI.set(message="Moving marked files on the Scanned drive.")
            outcomes = relocate_marks(plan.duplicated + plan.not_on_source)
            publish_marks(source, scanned, plan, outcomes)
            failed = sum(1 for status in outcomes.values() if str(status).startswith("failed"))
            moved = sum(1 for status in outcomes.values() if status == "moved")
            if UI.cancel.is_set():
                UI.set(
                    message=(
                        f"Move stopped. Relocated {moved} file(s). Failed {failed}. "
                        "Files not reached were left in place. Nothing was deleted."
                    ),
                    clear_lines=True,
                )
            else:
                UI.set(
                    message=f"Relocated {moved} file(s). Failed {failed}. Nothing was deleted.",
                    clear_lines=True,
                )
        except Exception as exc:
            UI.set(message=f"Stopped: {exc}")
        finally:
            UI.set(running=False)

    threading.Thread(target=work, name="dirsync-relocate", daemon=True).start()
    return None


def desktop_available() -> bool:
    try:
        import tkinter  # noqa: F401
    except Exception:
        return False
    return True


def serve_desktop(prefill_source: str, prefill_scanned: str) -> int | None:
    """Open a desktop window. Return None when this Python has no working Tk."""
    import tkinter as tk
    from tkinter import filedialog, font as tkfont, messagebox, ttk

    try:
        root = tk.Tk()
    except Exception as exc:
        print(f"Desktop window is not available ({exc}).", file=sys.stderr)
        return None
    root.title("DirSync")
    root.minsize(640, 480)

    source_var = tk.StringVar(value=prefill_source)
    scanned_var = tk.StringVar(value=prefill_scanned)
    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)
    ttk.Label(
        frame,
        wraplength=600,
        text=(
            "The Source drive is not changed. Hashes are saved as each file finishes, "
            "in DirSyncCache.sqlite next to this script. Stop ends the scan and leaves "
            "MarkedFiles unchanged. Closing this window also stops the scan."
        ),
    ).pack(anchor="w")

    def add_row(label: str, variable: tk.StringVar) -> None:
        ttk.Label(frame, text=label).pack(anchor="w", pady=(12, 0))
        line = ttk.Frame(frame)
        line.pack(fill="x")
        ttk.Entry(line, textvariable=variable).pack(side="left", fill="x", expand=True)

        def browse() -> None:
            current = variable.get().strip()
            kwargs: dict[str, object] = {"parent": root}
            if current and Path(current).is_dir():
                kwargs["initialdir"] = current
            chosen = filedialog.askdirectory(**kwargs)
            if chosen:
                variable.set(chosen)

        ttk.Button(line, text="Browse", command=browse).pack(side="left", padx=(8, 0))

    add_row("Source (master)", source_var)
    add_row("Scanned", scanned_var)

    buttons = ttk.Frame(frame)
    buttons.pack(anchor="w", pady=12)
    start = ttk.Button(buttons, text="Scan and write MarkedFiles")
    start.pack(side="left")
    stop = ttk.Button(buttons, text="Stop")
    stop.pack(side="left", padx=(8, 0))
    stop.state(["disabled"])
    move = ttk.Button(buttons, text="Relocate marked files")
    move.pack(side="left", padx=(8, 0))
    move.state(["disabled"])
    clean = ttk.Button(buttons, text="Clean DB")
    clean.pack(side="left", padx=(8, 0))
    bar = tk.Canvas(frame, height=32, highlightthickness=0, bg="#e4ded2")
    bar.pack(fill="x")
    bar_font = tkfont.Font(root, font=("", 11))
    paint = {"action": "Ready", "eta": "", "done": 0, "total": 0, "running": False, "slide": 0}

    def fit_label(text: str, limit: int) -> str:
        if bar_font.measure(text) <= limit:
            return text
        trimmed = text
        while trimmed and bar_font.measure(trimmed + "…") > limit:
            trimmed = trimmed[:-1]
        return trimmed + "…" if trimmed else ""

    def draw_bar(_event: object = None) -> None:
        width = max(bar.winfo_width(), 1)
        height = 32
        running = bool(paint["running"])
        total = int(paint["total"])
        done = int(paint["done"])
        bar.delete("all")
        background = "#3f6b4e" if running else "#e4ded2"
        ink = "#f6f3ec" if running else "#1c1915"
        bar.create_rectangle(0, 0, width, height, fill=background, outline="")
        if running and total > 0:
            filled = int(width * min(done, total) / total)
            if filled:
                bar.create_rectangle(0, 0, filled, height, fill="#2f553c", outline="")
        elif running:
            chunk = max(80, width // 3)
            slide = int(paint["slide"]) % (width + chunk)
            bar.create_rectangle(max(0, slide - chunk), 0, min(width, slide), height, fill="#d7ebe0", outline="")
            paint["slide"] = slide + max(24, width // 10)
        eta = str(paint.get("eta") or "")
        eta_width = bar_font.measure(eta) + 18 if eta else 0
        label = fit_label(str(paint["action"]), max(24, width - 12 - eta_width))
        bar.create_text(11, height / 2 + 1, text=label, anchor="w", fill="#10281c", font=bar_font)
        bar.create_text(10, height / 2, text=label, anchor="w", fill=ink, font=bar_font)
        if eta:
            bar.create_text(width - 9, height / 2 + 1, text=eta, anchor="e", fill="#10281c", font=bar_font)
            bar.create_text(width - 10, height / 2, text=eta, anchor="e", fill=ink, font=bar_font)

    bar.bind("<Configure>", draw_bar)
    log = tk.Text(frame, height=14, wrap="word", state="disabled")
    log.pack(fill="both", expand=True, pady=(12, 0))
    shown = {"text": ""}

    def show(text: str) -> None:
        if text == shown["text"]:
            return
        shown["text"] = text
        log.configure(state="normal")
        log.delete("1.0", "end")
        log.insert("end", text)
        log.see("1.0")
        log.configure(state="disabled")

    def on_start() -> None:
        error = try_begin_scan(source_var.get(), scanned_var.get())
        if error:
            show(error)

    def on_stop() -> None:
        if not UI.request_stop():
            show("Nothing is running.")

    def on_move() -> None:
        error = try_begin_relocate()
        if error:
            show(error)

    def on_clean() -> None:
        if UI.running:
            show("A scan is running. Stop it before cleaning the database.")
            return
        agreed = messagebox.askyesno(
            "Clean DB",
            "Delete saved hashes in DirSyncCache.sqlite?\n\n"
            "The next scan hashes every picture and video again. "
            "Photos and videos are not deleted.",
            parent=root,
        )
        if not agreed:
            return
        clean_cache()

    start.configure(command=on_start)
    stop.configure(command=on_stop)
    move.configure(command=on_move)
    clean.configure(command=on_clean)

    def poll() -> None:
        view = UI.view()
        total = int(view["total"] or 0)
        done = int(view["done"] or 0)
        running = bool(view["running"])
        paint["action"] = str(view.get("action") or "Ready")
        paint["eta"] = str(view.get("eta") or "")
        paint["done"] = done
        paint["total"] = total
        paint["running"] = running
        draw_bar()
        show(str(view["message"] or "Ready."))
        if running:
            start.state(["disabled"])
            move.state(["disabled"])
            clean.state(["disabled"])
            if view["stopping"]:
                stop.state(["disabled"])
            else:
                stop.state(["!disabled"])
        else:
            start.state(["!disabled"])
            stop.state(["disabled"])
            clean.state(["!disabled"])
            if view["can_relocate"]:
                move.state(["!disabled"])
            else:
                move.state(["disabled"])
        root.after(400, poll)

    UI.set(message="Ready. Choose the Source folder and the Scanned folder.")
    show("Ready. Choose the Source folder and the Scanned folder.")
    root.after(400, poll)
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, lambda: root.attributes("-topmost", False))
    root.focus_force()
    print("DirSync window is open.")
    print("Leave this command running. Closing the window stops the scan. Hashes already saved are kept.")
    print(f"Saved hashes: {cache_path()}")
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nWindow closed.", file=sys.stderr)
        return 130
    return 0


def make_handler(prefill_source: str, prefill_scanned: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/status":
                body = json.dumps(UI.view()).encode("utf-8")
                self._send(200, body, "application/json")
                return
            def shown(value: str) -> str:
                return (
                    value.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                    .replace('"', "&quot;")
                )

            page = PAGE.replace("__SOURCE__", shown(prefill_source)).replace("__SCANNED__", shown(prefill_scanned))
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            try:
                payload = self._read_json()
            except json.JSONDecodeError:
                self._send(400, b'{"error":"bad json"}', "application/json")
                return
            if self.path == "/api/start":
                self._start(payload)
                return
            if self.path == "/api/relocate":
                self._relocate()
                return
            if self.path == "/api/stop":
                if UI.request_stop():
                    self._send(200, b'{"ok":true}', "application/json")
                else:
                    self._send(409, b'{"error":"nothing is running"}', "application/json")
                return
            if self.path == "/api/clean":
                error = clean_cache()
                if error:
                    self._send(409, json.dumps({"error": error}).encode("utf-8"), "application/json")
                else:
                    self._send(200, b'{"ok":true}', "application/json")
                return
            self._send(404, b'{"error":"not found"}', "application/json")

        def _start(self, payload: dict) -> None:
            error = try_begin_scan(str(payload.get("source", "")), str(payload.get("scanned", "")))
            if error == "A scan is already running.":
                self._send(409, json.dumps({"error": error}).encode("utf-8"), "application/json")
                return
            if error:
                self._send(400, json.dumps({"error": error}).encode("utf-8"), "application/json")
                return
            self._send(200, b'{"ok":true}', "application/json")

        def _relocate(self) -> None:
            error = try_begin_relocate()
            if error:
                self._send(409, json.dumps({"error": error}).encode("utf-8"), "application/json")
                return
            self._send(200, b'{"ok":true}', "application/json")

    return Handler


class LocalServer(ThreadingHTTPServer):
    # SO_REUSEADDR on Windows can let a second process steal the same port.
    if sys.platform != "win32":
        allow_reuse_address = True


def stop_servers(servers: list[ThreadingHTTPServer]) -> None:
    for item in servers:
        threading.Thread(target=item.shutdown, daemon=True).start()
    for item in servers:
        try:
            item.server_close()
        except OSError:
            pass


def open_window_servers(
    port: int,
    prefill_source: str,
    prefill_scanned: str,
) -> list[ThreadingHTTPServer]:
    handler = make_handler(prefill_source, prefill_scanned)
    primary = LocalServer(("127.0.0.1", port), handler)
    servers: list[ThreadingHTTPServer] = [primary]
    try:
        servers.append(LocalServer(("::1", primary.server_address[1]), handler))
    except OSError:
        pass
    for item in servers:
        threading.Thread(target=item.serve_forever, name="dirsync-ui", daemon=True).start()
    return servers


def wait_for_page(url: str, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as response:
                if response.status == 200 and b"DirSync" in response.read(4000):
                    return True
        except Exception:
            time.sleep(0.05)
    return False


def launch_browser(url: str) -> None:
    # Windows `start "http://..."` treats the quoted URL as a window title and
    # opens a blank console. startfile hands the address to the real browser.
    startfile = getattr(os, "startfile", None)
    if startfile is not None:
        try:
            startfile(url)
            return
        except OSError:
            subprocess.Popen(["cmd", "/c", "start", "", url])
            return
    webbrowser.open(url)


def serve_ui(port: int, prefill_source: str, prefill_scanned: str) -> int:
    try:
        servers = open_window_servers(port, prefill_source, prefill_scanned)
    except OSError as exc:
        print(f"Could not open the window on port {port}: {exc}", file=sys.stderr)
        print("Close the other DirSync window, or run: py media_dedup.py --port 8766", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{servers[0].server_address[1]}/"
    if not wait_for_page(url):
        stop_servers(servers)
        print(f"DirSync did not answer at {url}", file=sys.stderr)
        return 1
    print(f"DirSync is at {url}")
    print("The page has the Source box, the Scanned box, and the scan button.")
    print("If the browser is blank, paste that address into the address bar.")
    print("Leave this command running. Closing the browser does not stop the scan. Closing this window does.")
    launch_browser(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        stop_servers(servers)
        print("\nWindow closed.", file=sys.stderr)
        return 130
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ensure_requirements()
    if args.ui or args.source is None or args.scanned is None:
        source_text = str(args.source) if args.source is not None else ""
        scanned_text = str(args.scanned) if args.scanned is not None else ""
        if desktop_available():
            opened = serve_desktop(source_text, scanned_text)
            if opened is not None:
                return opened
            print("Opening a browser page instead.", file=sys.stderr)
        else:
            print("This Python has no desktop toolkit, so DirSync is opening a browser page.", file=sys.stderr)
        return serve_ui(args.port, source_text, scanned_text)
    source = validate_root(args.source)
    scanned = validate_root(args.scanned)
    if source == scanned:
        print("The Source and Scanned directories are the same.", file=sys.stderr)
        return 1
    if source.is_relative_to(scanned) or scanned.is_relative_to(source):
        print(
            "Refusing to run when one directory is inside the other. "
            "That could change the Source drive.",
            file=sys.stderr,
        )
        return 1
    home = Path.home().resolve()
    for root in (source, scanned):
        if root == home:
            print(f"Warning: {root} is your home directory.", file=sys.stderr)

    cfg = make_config(args)
    print_banner(source, scanned, args.relocate_files, cfg)
    return execute_scan(source, scanned, cfg, args.relocate_files)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        raise SystemExit(130)
