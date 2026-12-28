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

Only picture and video files are read. The default mode is read only: it
prints what it would move and does not change either directory. Pass
-enableWrite to move duplicates that are not under the primary directory into
a ToBeDelete folder on the same drive. Nothing is deleted.

Low-detail hashes (almost no edges) and videos whose duration cannot be read
are listed and left in place. Review those yourself.

Run:
  /Users/adrian/Documents/GitHub/dirSync/.venv/bin/python /Users/adrian/Documents/GitHub/dirSync/media_dedup.py /Volumes/DriveA /Volumes/DriveB
  /Users/adrian/Documents/GitHub/dirSync/.venv/bin/python /Users/adrian/Documents/GitHub/dirSync/media_dedup.py /Volumes/DriveA /Volumes/DriveB -enableWrite
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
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
    venv_python = venv_root / "bin" / "python"
    if not venv_python.is_file():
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
SKIP_DIR_NAMES = frozenset({
    "tobedelete",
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
    include_low_detail: bool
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
    keep: Path
    root: Path
    kind: str
    note: str
    hash_hex: str


@dataclass
class Plan:
    moves: list[Move]
    held: list[Move]
    outside_only: list[list[MediaFile]]
    primary_extras: int


def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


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


def run_command(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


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
        except Exception as exc:  # decode failures fall through to sips, then ffmpeg
            errors.append(f"pillow: {exc}")
    if pixels is None and cfg.sips and path.suffix.lower() in {".heic", ".heif", ".tif", ".tiff", ".avif"}:
        try:
            pixels = pixels_from_sips(path, cfg)
        except Exception as exc:
            errors.append(f"sips: {exc}")
    if pixels is None and cfg.ffmpeg:
        try:
            pixels = pixels_from_ffmpeg_image(path, cfg)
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
        pixels = frame_pixels(path, timestamp, cfg)
        digest, thumb = fingerprint(pixels, width, height, cfg.hash_size)
        hashes.append(digest)
        thumbs.append(thumb)
    return tuple(hashes), b"".join(thumbs), known


def hash_one(path: Path, root: Path, cfg: Config) -> MediaFile | HashError:
    try:
        kind = "video" if path.suffix.lower() in VIDEO_EXT else "image"
        size = path.stat().st_size
        if kind == "video":
            dhashes, thumb, duration = hash_video(path, cfg)
        else:
            dhashes, thumb = hash_image(path, cfg)
            duration = None
        return MediaFile(path, root, kind, dhashes, thumb, duration, size)
    except Exception as exc:
        return HashError(path, str(exc)[:500])


def validate_root(raw: Path) -> Path:
    try:
        resolved = raw.expanduser().resolve(strict=True)
    except FileNotFoundError:
        print(f"Directory does not exist: {raw}", file=sys.stderr)
        raise SystemExit(1)
    if not resolved.is_dir():
        print(f"Not a directory: {resolved}", file=sys.stderr)
        raise SystemExit(1)
    if str(resolved).lower() in FORBIDDEN_ROOTS:
        print(
            f"Refusing to scan {resolved}. Pass a folder on the drive, not a system directory.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return resolved


def walk_media(root: Path) -> list[Path]:
    found: list[Path] = []

    def on_error(err: OSError) -> None:
        print(f"Cannot read {err.filename}: {err.strerror}", file=sys.stderr)

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=on_error):
        dirnames[:] = [name for name in dirnames if name.lower() not in SKIP_DIR_NAMES]
        for name in filenames:
            if name.startswith("._") or name == ".DS_Store":
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in MEDIA_EXT:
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
    return found


def scan_both(roots: list[Path]) -> list[tuple[Path, Path]]:
    items: list[tuple[Path, Path]] = []
    seen: dict[Path, Path] = {}
    for root in roots:
        print(f"Scanning {root}", file=sys.stderr)
        for path in walk_media(root):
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


def hash_all(
    items: list[tuple[Path, Path]],
    cfg: Config,
) -> tuple[list[MediaFile], list[HashError]]:
    files: list[MediaFile] = []
    errors: list[HashError] = []
    total = len(items)
    done = 0
    lock = threading.Lock()
    workers = max(1, min(cfg.workers, total))
    interactive = sys.stderr.isatty()
    print(f"Hashing {total} file(s) with {workers} worker(s).", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(hash_one, path, root, cfg) for path, root in items]
        try:
            for future in as_completed(futures):
                result = future.result()
                with lock:
                    done += 1
                    if interactive or done == total or done % 50 == 0:
                        name = result.path.name
                        prefix = "\r" if interactive else ""
                        end = "" if interactive else "\n"
                        print(
                            f"{prefix}Hashed {done}/{total}  {name[:48]:<48}",
                            end=end,
                            file=sys.stderr,
                            flush=True,
                        )
                if isinstance(result, HashError):
                    errors.append(result)
                else:
                    files.append(result)
        except KeyboardInterrupt:
            pool.shutdown(cancel_futures=True, wait=False)
            print(file=sys.stderr)
            raise
    print(file=sys.stderr)
    errors.sort(key=lambda item: str(item.path))
    return files, errors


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


def make_move(item: MediaFile, keep: MediaFile, low: bool) -> Move:
    notes: list[str] = []
    if low:
        notes.append("LOW-DETAIL")
    unknown = item.kind == "video" and (item.duration is None or keep.duration is None)
    if unknown:
        notes.append("UNKNOWN-DURATION")
    rel = item.path.relative_to(item.root)
    return Move(
        source=item.path,
        dest=item.root / "ToBeDelete" / rel,
        keep=keep.path,
        root=item.root,
        kind=item.kind,
        note=",".join(notes),
        hash_hex=",".join(item.dhashes),
    )


def build_plan(files: list[MediaFile], primary: Path, cfg: Config) -> Plan:
    primary_files = [item for item in files if item.root == primary]
    others = [item for item in files if item.root != primary]
    index = PrimaryIndex(primary_files, cfg)
    moves: list[Move] = []
    held: list[Move] = []
    unmatched: list[MediaFile] = []
    for item in others:
        keep = index.best(item)
        if keep is None:
            unmatched.append(item)
            continue
        low = file_is_low_detail(item) or file_is_low_detail(keep)
        unknown = item.kind == "video" and (item.duration is None or keep.duration is None)
        move = make_move(item, keep, low)
        # Flat images and unreadable durations are where a perceptual hash can collide.
        if unknown or (low and not cfg.include_low_detail):
            held.append(move)
        else:
            moves.append(move)
    moves.sort(key=lambda item: str(item.source))
    held.sort(key=lambda item: str(item.source))
    outside_only = [
        sorted(group, key=lambda item: str(item.path))
        for group in group_similar(unmatched, cfg)
    ]
    primary_groups = group_similar(primary_files, cfg)
    primary_extras = sum(len(group) - 1 for group in primary_groups)
    return Plan(moves, held, outside_only, primary_extras)


def print_capped(lines: list[str], cap: int = LIST_CAP) -> None:
    for line in lines[:cap]:
        print(line)
    extra = len(lines) - cap
    if extra > 0:
        print(f"  ... and {extra} more")


def print_plan(
    primary: Path,
    roots: list[Path],
    plan: Plan,
    errors: list[HashError],
    file_count: int,
) -> None:
    other = [root for root in roots if root != primary]
    print()
    print(f"Primary (files here are kept): {primary}")
    if other:
        print(f"Other directory: {other[0]}")
    print(f"Readable media files: {file_count}")
    print(f"Duplicates to relocate: {len(plan.moves)}")
    print(f"Held for manual review: {len(plan.held)}")
    print(f"Extra copies inside the primary, left in place: {plan.primary_extras}")
    print(f"Duplicate groups only outside the primary: {len(plan.outside_only)}")
    if plan.moves:
        print()
        print("Would relocate:")
        for item in plan.moves:
            print(f"  {item.source}")
            print(f"    keep: {item.keep}")
            print(f"    to:   {item.dest}")
            if item.note:
                print(f"    note: {item.note}")
    if plan.held:
        print()
        print("Not relocated. Low-detail hash or unknown video duration:")
        lines = []
        for item in plan.held:
            lines.append(f"  {item.source}")
            lines.append(f"    keep: {item.keep}")
            if item.note:
                lines.append(f"    note: {item.note}")
        print_capped(lines)
        print("Pass --include-low-detail to relocate LOW-DETAIL matches too.")
        print("UNKNOWN-DURATION videos stay in place.")
    if plan.outside_only:
        print()
        print("Left in place. The primary directory has no copy of these duplicates:")
        lines = []
        for group in plan.outside_only:
            lines.append(f"  group ({len(group)} files):")
            for item in group:
                lines.append(f"    {item.path}")
        print_capped(lines)
    if errors:
        print()
        print(f"Unreadable media files: {len(errors)}")
        lines = [f"  {item.path}: {item.message}" for item in errors]
        print_capped(lines)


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


def append_manifest(item: Move, dest: Path) -> None:
    manifest = item.root / "ToBeDelete" / "MANIFEST.tsv"
    is_new = not manifest.exists()
    when = datetime.now().isoformat(timespec="seconds")
    line = "\t".join([
        when,
        clean_field(item.source),
        clean_field(dest),
        clean_field(item.keep),
        item.kind,
        item.note,
        item.hash_hex,
    ])
    with manifest.open("a", encoding="utf-8") as handle:
        if is_new:
            handle.write("when\toriginal\trelocated\tkept\tkind\tnote\thash\n")
        handle.write(line + "\n")


def place(item: Move) -> Path:
    if "ToBeDelete" in item.source.parts:
        raise OSError("refusing to move a file already in ToBeDelete")
    if not item.source.is_file() or item.source.is_symlink():
        raise OSError("source is missing or not a regular file")
    folder = item.root / "ToBeDelete"
    if not item.dest.is_relative_to(folder):
        raise OSError("destination escaped ToBeDelete")
    item.dest.parent.mkdir(parents=True, exist_ok=True)
    dest = unique_dest(item.dest)
    shutil.move(str(item.source), str(dest))
    try:
        append_manifest(item, dest)
    except OSError as exc:
        print(f"Moved but could not write manifest for {item.source}: {exc}", file=sys.stderr)
    return dest


def commit_moves(moves: list[Move]) -> int:
    print()
    print(f"WRITE ENABLED. This will relocate {len(moves)} file(s) into ToBeDelete.")
    print("Files are moved, not deleted. ToBeDelete is on the same drive as the file.")
    try:
        answer = input("Type YES to relocate them: ")
    except EOFError:
        print("\nAborted. No files were moved.")
        return 2
    if answer.strip() != "YES":
        print("Aborted. No files were moved.")
        return 2
    moved = 0
    failed = 0
    for item in moves:
        try:
            dest = place(item)
        except OSError as exc:
            print(f"FAILED {item.source}: {exc}", file=sys.stderr)
            failed += 1
            continue
        moved += 1
        print(f"moved {item.source} -> {dest}")
    print(f"Relocated {moved} file(s). Failed {failed}.")
    return 1 if failed else 0


def choose_primary(roots: list[Path], plans: dict[Path, Plan], preset: int | None) -> Path:
    print()
    print("Which directory do you want as primary?")
    print("Files under the primary directory are kept.")
    print("Duplicates that are not under it can be relocated to ToBeDelete.")
    for index, root in enumerate(roots, start=1):
        count = len(plans[root].moves)
        print(f"  {index}) {root}")
        print(f"     choosing this primary would relocate {count} file(s)")
    if preset is not None:
        print(f"Primary set from --primary {preset}.")
        return roots[preset - 1]
    while True:
        try:
            answer = input("Primary [1 or 2]: ").strip()
        except EOFError:
            print("\nNo primary selected. No files were moved.", file=sys.stderr)
            raise SystemExit(2)
        if answer in {"1", "2"}:
            return roots[int(answer) - 1]
        for root in roots:
            if answer == str(root):
                return root
        print("Enter 1 or 2.")


def print_banner(enable_write: bool, cfg: Config) -> None:
    mode = "WRITE ENABLED (-enableWrite)" if enable_write else "READ ONLY"
    print(f"media_dedup  [{mode}]")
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
    if enable_write:
        print("After you pick a primary, type YES to move duplicates into ToBeDelete.")
    else:
        print("No files will be moved. Pass -enableWrite to relocate duplicates into ToBeDelete.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="media_dedup.py",
        description=(
            "Compare pictures and videos in two directories with a perceptual hash "
            "and list duplicates. Read only unless -enableWrite is set."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  .venv/bin/python media_dedup.py /Volumes/DriveA /Volumes/DriveB\n"
            "  .venv/bin/python media_dedup.py /Volumes/DriveA /Volumes/DriveB -enableWrite\n"
            "\n"
            "ToBeDelete is created inside the directory that is not primary.\n"
            "The original folder layout is kept under that folder.\n"
            "Nothing is deleted."
        ),
    )
    parser.add_argument("directory", nargs=2, type=Path, help="Two directories to compare")
    parser.add_argument(
        "-enableWrite",
        action="store_true",
        dest="enable_write",
        help="Move non-primary duplicates into ToBeDelete. Default is read only.",
    )
    parser.add_argument(
        "--primary",
        type=int,
        choices=(1, 2),
        help="Skip the prompt. 1 is the first directory, 2 is the second.",
    )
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
    parser.add_argument(
        "--include-low-detail",
        action="store_true",
        help="Also relocate flat, low-detail matches. They are held back by default.",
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
        include_low_detail=args.include_low_detail,
        workers=args.workers,
        ffmpeg=find_tool("ffmpeg"),
        ffprobe=find_tool("ffprobe"),
        sips=sips if os.path.isfile(sips) and os.access(sips, os.X_OK) else None,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    roots = [validate_root(path) for path in args.directory]
    if roots[0] == roots[1]:
        print("The two directories are the same.", file=sys.stderr)
        return 1
    if roots[0].is_relative_to(roots[1]) or roots[1].is_relative_to(roots[0]):
        print(
            "Warning: one directory is inside the other. "
            "A file is assigned to the first directory that contains it.",
            file=sys.stderr,
        )
    home = Path.home().resolve()
    for root in roots:
        if root == home:
            print(f"Warning: {root} is your home directory.", file=sys.stderr)

    cfg = make_config(args)
    print_banner(args.enable_write, cfg)
    items = scan_both(roots)
    if not items:
        print("No picture or video files found.")
        return 0
    for root in roots:
        images, videos = count_kinds(items, root)
        print(f"{root}: {images} pictures, {videos} videos")
    if any(count_kinds(items, root) == (0, 0) for root in roots):
        print("One directory has no picture or video files. Nothing to compare.")
        return 0
    if any(path.suffix.lower() in VIDEO_EXT for path, _root in items) and not cfg.ffmpeg:
        print("ffmpeg was not found. Videos will be reported as unreadable.", file=sys.stderr)

    started = time.perf_counter()
    files, errors = hash_all(items, cfg)
    elapsed = time.perf_counter() - started
    print(f"Hash finished in {elapsed:.1f}s. Readable {len(files)}, unreadable {len(errors)}.")
    plans = {root: build_plan(files, root, cfg) for root in roots}
    primary = choose_primary(roots, plans, args.primary)
    plan = plans[primary]
    print_plan(primary, roots, plan, errors, len(files))
    if not args.enable_write:
        print()
        print(f"READ ONLY: no files were moved. {len(plan.moves)} file(s) would be relocated.")
        print("Run the same command with -enableWrite to move them into ToBeDelete.")
        return 0
    if not plan.moves:
        print()
        print("Nothing to relocate.")
        return 0
    return commit_moves(plan.moves)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        raise SystemExit(130)
