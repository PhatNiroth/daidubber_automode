import os
import re
import shutil
import time
import subprocess
import json
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts"}

def natural_sort_key(s: str):
    """Sort strings containing numbers naturally (e.g. EP1, EP2, ... EP10)."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))]

def get_video_files(folder_path: str) -> List[Path]:
    """Scan folder for supported video files and sort them naturally."""
    if not folder_path or not os.path.isdir(folder_path):
        return []
    
    files = []
    p = Path(folder_path)
    for f in p.iterdir():
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS:
            files.append(f)
            
    files.sort(key=lambda x: natural_sort_key(x.name))
    return files

KHMER_DIGITS_MAP = str.maketrans('០១២៣៤៥៦៧៨៩', '0123456789')

def extract_episode_number(stem: str) -> Optional[int]:
    """
    Extract episode number from filename stem.
    Supports Arabic numbers (e.g. 29, EP29, ep_29, 029) and Khmer numerals (e.g. ២៩ -> 29, ភាគ២៩ -> 29).
    """
    if not stem:
        return None
    normalized = stem.translate(KHMER_DIGITS_MAP).strip()
    # Match patterns like EP29, ep_29, ភាគ29, Episode 29, etc.
    m = re.search(r'(?:ep|episode|ភាគ|e)[_\s\-\.]*(\d+)', normalized, re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    # Match standalone numbers in stem (e.g. '29', '029', 'video_29')
    numbers = re.findall(r'\d+', normalized)
    if numbers:
        return int(numbers[-1])
    return None

def is_episode_folder(folder_name: str) -> Optional[int]:
    """
    Check if a parent directory name is an episode identifier (e.g. '29', '២៩', 'EP29', 'ភាគ២៩').
    Avoids matching general directories like 'New folder(6)'.
    """
    if not folder_name:
        return None
    normalized = folder_name.translate(KHMER_DIGITS_MAP).strip()
    m = re.match(r'^(?:ep|episode|ភាគ|e)?[_\s\-\.]*(\d+)$', normalized, re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    return None

def get_output_filename(video_file: Path, index: int, pattern: str = "prefix_index", prefix: str = "EP") -> str:
    """
    Generate output video filename based on pattern.
    If pattern is 'prefix_index', intelligently extracts episode number from filename
    or episode folder (e.g. '29.mp4' or folder '២៩' -> EP029_KH.mp4).
    Falls back to positional index if no episode number is present.
    """
    if pattern == "prefix_index":
        ep_num = extract_episode_number(video_file.stem)
        if ep_num is None:
            ep_num = is_episode_folder(video_file.parent.name)
        if ep_num is None:
            ep_num = index
        return f"{prefix}{ep_num:03d}_KH.mp4"
    else:
        # Keep original stem + _KH
        return f"{video_file.stem}_KH.mp4"

def check_video_status(input_files: List[Path], output_folder: str, pattern: str = "prefix_index", prefix: str = "EP") -> Tuple[int, int, List[Dict[str, Any]]]:
    """Check which videos are already dubbed and which are remaining."""
    if not output_folder or not os.path.isdir(output_folder):
        seen_names: set = set()
        items = []
        for i, f in enumerate(input_files):
            out_name = get_output_filename(f, i+1, pattern, prefix)
            if out_name.lower() in seen_names:
                out_name = f"{prefix}{i+1:03d}_KH.mp4"
            seen_names.add(out_name.lower())
            items.append({"file": f, "status": "pending", "out_name": out_name, "index": i + 1})
        return 0, len(input_files), items

    out_path = Path(output_folder)
    out_files = {f.name.lower() for f in out_path.iterdir() if f.is_file()}
    
    dubbed_count = 0
    items = []
    seen_names = set()
    
    for i, f in enumerate(input_files):
        out_name = get_output_filename(f, i+1, pattern, prefix)
        if out_name.lower() in seen_names:
            out_name = f"{prefix}{i+1:03d}_KH.mp4"
        seen_names.add(out_name.lower())

        is_done = out_name.lower() in out_files
        if is_done:
            dubbed_count += 1
            status = "done"
        else:
            status = "pending"
            
        items.append({
            "file": f,
            "status": status,
            "out_name": out_name,
            "index": i + 1
        })
        
    remaining_count = len(input_files) - dubbed_count
    return dubbed_count, remaining_count, items

def get_media_duration(file_path: str) -> float:
    """Get accurate duration of audio/video file using ffprobe."""
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(file_path)
        ]
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True
        )
        return float(res.stdout.strip())
    except Exception:
        return 0.0

def has_audio_stream(file_path: str) -> bool:
    """Check if media file has at least one audio stream using ffprobe."""
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            str(file_path)
        ]
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        return "audio" in res.stdout.lower()
    except Exception:
        return False

def create_temp_dir(base_dir: str = None) -> Path:
    """Create a temporary workspace directory."""
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent / "temp"
    else:
        base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir

def get_disk_free_gb(path: str = None) -> float:
    """Returns available disk space in GB on the drive where path is located."""
    if path is None:
        path = str(Path(__file__).resolve().parent.parent)
    try:
        usage = shutil.disk_usage(path)
        return usage.free / (1024 ** 3)
    except Exception:
        return 999.0

def cleanup_old_temp_jobs(max_age_hours: float = 1.0, base_dir: str = None) -> int:
    """
    Purges stale job_* or test_* directories from the temp directory to prevent disk exhaustion.
    Returns the number of cleaned directories.
    """
    temp_root = create_temp_dir(base_dir)
    now = time.time()
    max_age_seconds = max_age_hours * 3600
    cleaned_count = 0

    try:
        for entry in os.listdir(temp_root):
            if entry.startswith("job_") or entry.startswith("test_"):
                entry_path = temp_root / entry
                if entry_path.is_dir():
                    try:
                        mtime = entry_path.stat().st_mtime
                        if (now - mtime) > max_age_seconds:
                            shutil.rmtree(entry_path, ignore_errors=True)
                            cleaned_count += 1
                    except Exception:
                        pass
    except Exception:
        pass

    return cleaned_count
