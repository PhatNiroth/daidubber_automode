import asyncio
import os
import re
import random
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
import subprocess
import edge_tts
from utils.logger import logger
from utils.file_utils import get_media_duration
from core.translator import contains_chinese, fallback_translate_text

# Global Semaphore to prevent Microsoft Edge-TTS rate-limiting across concurrent videos
_global_tts_thread_limiter = threading.Semaphore(2)

_KHMER_DIGIT_TRANS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
_KHMER_UNITS = ["សូន្យ", "មួយ", "ពីរ", "បី", "បួន", "ប្រាំ", "ប្រាំមួយ", "ប្រាំពីរ", "ប្រាំបី", "ប្រាំបួន"]
_KHMER_TENS = {
    2: "ម្ភៃ",
    3: "សាមសិប",
    4: "សែសិប",
    5: "ហាសិប",
    6: "ហុកសិប",
    7: "ចិតសិប",
    8: "ប៉ែតសិប",
    9: "កៅសិប",
}


def _khmer_int_to_words(n: int) -> str:
    """Converts a non-negative integer into spaced spoken Khmer words safe for Edge-TTS G2P."""
    if n < 10:
        return _KHMER_UNITS[n]
    if n < 20:
        rem = n % 10
        return "ដប់" if rem == 0 else f"ដប់ {_KHMER_UNITS[rem]}"
    if n < 100:
        tens, rem = divmod(n, 10)
        base = _KHMER_TENS[tens]
        return base if rem == 0 else f"{base} {_KHMER_UNITS[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        base = f"{_KHMER_UNITS[hundreds]} រយ"
        return base if rem == 0 else f"{base} {_khmer_int_to_words(rem)}"
    if n < 10000:
        thousands, rem = divmod(n, 1000)
        base = f"{_KHMER_UNITS[thousands]} ពាន់"
        return base if rem == 0 else f"{base} {_khmer_int_to_words(rem)}"
    if n < 100000:
        ten_thousands, rem = divmod(n, 10000)
        base = f"{_khmer_UNITS[ten_thousands]} ម៉ឺន"
        return base if rem == 0 else f"{base} {_khmer_int_to_words(rem)}"
    if n < 1000000:
        hundred_thousands, rem = divmod(n, 100000)
        base = f"{_KHMER_UNITS[hundred_thousands]} សែន"
        return base if rem == 0 else f"{base} {_khmer_int_to_words(rem)}"
    millions, rem = divmod(n, 1000000)
    base = f"{_khmer_int_to_words(millions)} លាន"
    return base if rem == 0 else f"{base} {_khmer_int_to_words(rem)}"


def _digits_to_khmer_words(raw_digits: str) -> str:
    """Converts Khmer or ASCII digit sequence into spoken Khmer words."""
    ascii_digits = raw_digits.translate(_KHMER_DIGIT_TRANS)
    if not ascii_digits.isdigit():
        return raw_digits
    # Leading-zero codes (e.g. room 09, phone 012) or huge IDs (>999M): read digit by digit
    if (len(ascii_digits) > 1 and ascii_digits.startswith("0")) or len(ascii_digits) > 9:
        return " ".join(_KHMER_UNITS[int(ch)] for ch in ascii_digits)
    return _khmer_int_to_words(int(ascii_digits))


def normalize_khmer_pronunciation(text: str) -> str:
    """
    Normalizes Khmer colloquial spellings, G2P-breaking `-ស` / `ហ្ហ...` particles,
    common English acronyms, and Khmer/Arabic digits into standard pronounceable Khmer script
    so Azure Edge-TTS never spells words letter-by-letter (e.g. 'តាស' -> 'តា ស').
    """
    t = text

    # 1. Fix non-standard colloquial particles & slang that Azure G2P misreads letter-by-letter or drops.
    # Boundary checks: (?<!\u17d2) ensures not inside subscript cluster; (?![\u17b6-\u17d3\u17dd]) ensures
    # we do not mutate roots followed by Khmer dependent vowels, diacritics, or coeng subscripts.
    particle_rules = [
        (r'(?<!\u17d2)(?:តើស៎|តើស៍|តើស)(?![\u17b6-\u17d3\u17dd])', 'តើ'),
        (r'(?<!\u17d2)(?:តាស៎|តាស៍|តាស)(?![\u17b6-\u17d3\u17dd])', 'តាស់'),
        (r'(?<!\u17d2)(?:ណាស៎|ណាស)(?![\u17b6-\u17d3\u17dd])', 'ណាស់'),
        (r'(?<!\u17d2)(?:ហ្ហេស៎|ហ្ហេស៍|ហ្ហេស|ហ្ហេ៎|អ្ហេស៎|អ្ហេស)(?![\u17b6-\u17d3\u17dd])', 'អ្ហេ៎'),
        (r'(?<!\u17d2)(?:ហ្ហាស៎|ហ្ហាស៍|ហ្ហាស|ហ្ហា៎|ហាស៎|ហាស៍|ហាស)(?![\u17b6-\u17d3\u17dd])', 'ហា៎'),
        # Prevent bare "តោះ!" mid-sentence from crashing Edge-TTS or clipping into "ថោះ"
        (r'(?<!\u17d2)តោះ[!]+(?=\s*[\u1780-\u17ff])', 'តោះ, '),
    ]
    for pat, rep in particle_rules:
        t = re.sub(pat, rep, t)

    # 2. Transliterate common English acronyms & drama proper nouns to pure phonetic Khmer
    latin_rules = [
        (r'\bVIP\b', ' វីអាយភី '),
        (r'\bCEO\b', ' ស៊ីអ៊ីអូ '),
        (r'\b(?:OK|Okay)\b', ' អូខេ '),
        (r'\bDNA\b', ' ឌីអិនអេ '),
        (r'\bGPS\b', ' ជីភីអេស '),
        (r'\bCCTV\b', ' ស៊ីស៊ីធីវី '),
        (r'\bICU\b', ' អាយស៊ីយូ '),
        (r'\bATM\b', ' អេធីអឹម '),
        (r'\bSMS\b', ' សារ '),
        (r'\bMC\b', ' អឹមស៊ី '),
        (r'\bDJ\b', ' ឌីជេ '),
        (r'\bZhenfusi\b', ' ហ្សេនហ៊្វូស៊ី '),
        (r'\bZhenfu\b', ' ហ្សេនហ៊្វូ '),
    ]
    for pat, rep in latin_rules:
        t = re.sub(pat, rep, t, flags=re.IGNORECASE)

    # 3. Expand currency, percentages, and raw Khmer/Arabic digits into spaced spoken Khmer words
    t = re.sub(
        r'\$\s*([0-9០-៩]+(?:,[0-9០-៩]{3})*)',
        lambda m: f" {_digits_to_khmer_words(m.group(1).replace(',', ''))} ដុល្លារ ",
        t,
    )
    t = re.sub(
        r'([0-9០-៩]+(?:,[0-9០-៩]{3})*)\s*%',
        lambda m: f" {_digits_to_khmer_words(m.group(1).replace(',', ''))} ភាគរយ ",
        t,
    )
    t = re.sub(
        r'([0-9០-៩]+(?:,[0-9០-៩]{3})*)',
        lambda m: f" {_digits_to_khmer_words(m.group(1).replace(',', ''))} ",
        t,
    )

    t = re.sub(r'\s+', ' ', t).strip()
    return t


def clean_khmer_tts_text(text: str, target_voice: str = "km-KH-PisethNeural") -> str:
    """
    Sanitizes Khmer text for Microsoft Azure Edge-TTS:
    1. Removes foreign Chinese, Thai, or stray non-Khmer characters (e.g. Tagbanwa).
    2. Strips bracketed annotations and collapses punctuation crashes.
    3. Normalizes colloquial `-ស` spellings, acronyms, and digits into phonetic Khmer.
    4. Strips leading and trailing dots, ellipses (... or …), dashes, tildes (~, _, -) that crash Azure Khmer G2P.
    5. Fallbacks safely to polite affirmation if text becomes empty.
    """
    clean = text.strip()
    clean = re.sub(r'[\u4e00-\u9fff\u0e00-\u0e7f\u1700-\u177f\x00-\x1f\x7f-\x9f]', '', clean).strip()
    clean = re.sub(r'[\(\[\{（【][^\)\]\}）】]*[\)\]\}）】]', '', clean).strip()
    clean = normalize_khmer_pronunciation(clean)
    clean = re.sub(r'[^\u1780-\u17ffa-zA-Z0-9\s\.\,\!\?\:\;\-\(\)\"\'…។៕ៗ]+', '', clean).strip()
    clean = re.sub(r'[\.\…\~—\-_]+$', '', clean).strip()
    clean = re.sub(r'^[\.\…\~—\-_]+', '', clean).strip()
    clean = re.sub(r'[\.\…]{2,}', ' ', clean).strip()
    clean = re.sub(r'\s+', ' ', clean).strip()
    if not clean:
        clean = "បាទ" if "Piseth" in target_voice else "ចាស"
    return clean

def split_khmer_syllables(text: str) -> List[str]:
    """
    Splits Khmer text into atomic orthographic syllable/cluster units so a split NEVER
    cuts inside a coeng subscript (\u17d2) or dependent vowel/diacritic (\u17b6-\u17d3).
    """
    pattern = r'[\u1780-\u17b3](?:\u17d2[\u1780-\u17b3])*[\u17b6-\u17d1\u17d3\u17dd]*|[^\u1780-\u17dd\s]+|\s+'
    tokens = [t for t in re.findall(pattern, text) if t.strip()]
    return tokens

def segment_khmer_words_for_tts(text: str) -> str:
    """
    Inserts spaces at Khmer word and particle boundaries to assist Microsoft Azure G2P word-breaker.
    Prevents NoAudioReceived errors on long unsegmented compound phrases.
    """
    particles = [
        'ពួកយើង', 'យើង', 'ខ្ញុំ', 'ឯង', 'អ្នក', 'គាត់', 'គេ', 'អញ', 'បង', 'អូន', 'នាង', 'លោក',
        'ទៅ', 'មក', 'នៅ', 'ជា', 'បាន', 'មិន', 'ហើយ', 'និង', 'ដែល', 'របស់', 'ឱ្យ', 'អោយ',
        'សម', 'ទើប', 'កុំ', 'នោះ', 'នេះ', 'ណា', 'ទេ', 'ផង', 'អី', 'មែន', 'ត្រូវ', 'ប្រើ',
        'ទាហាន', 'មេទ័ព', 'ទីក្រុង', 'បរាជ័យ', 'ប្រពន្ធ', 'ជីវិត', 'ខួរក្បាល', 'សម្លាប់', 'សង្គ្រោះ'
    ]
    pattern = r'(?<!\u17d2)(' + '|'.join(re.escape(p) for p in particles) + r')(?![\u17b6-\u17d3\u17d2])'
    segmented = re.sub(pattern, r' \1 ', text)
    clean = re.sub(r'[\.\…\~—\-_]+$', '', segmented).strip()
    return re.sub(r'\s+', ' ', clean).strip()

KHMER_VOICES = {
    "km-KH-PisethNeural": "សំឡេងប្រុស (Piseth - Male)",
    "km-KH-SreymomNeural": "សំឡេងស្រី (Sreymom - Female)",
    "auto": "🤖 ចាប់សំឡេងប្រុស/ស្រីស្វ័យប្រវត្តិ (Auto Male/Female Detect)"
}

class KhmerTTSEngine:
    """Generates high quality Khmer speech with multi-threaded concurrent async synthesis."""

    def __init__(self, voice: str = "km-KH-PisethNeural", speed: str = "+0%", pitch: str = "+0Hz", max_concurrent: int = 2):
        self.voice = voice if voice in KHMER_VOICES else "km-KH-PisethNeural"
        self.speed = speed
        self.pitch = pitch
        self.max_concurrent = min(max_concurrent, 2)

    def _effective_rate(self, requested_rate: Optional[str] = None) -> str:
        """Uses crisp +14% natural drama cadence when default +0% is configured so voice never drags."""
        r = (requested_rate or self.speed or "+0%").strip()
        if r == "+0%" or r == "0%":
            return "+14%"
        return r if (r.startswith(("+", "-")) and r.endswith("%")) else "+14%"

    def set_voice(self, voice: str):
        self.voice = voice

    def set_speed(self, speed: str):
        self.speed = speed

    def set_pitch(self, pitch: str):
        self.pitch = pitch

    async def _synthesize_chunk_recursive(
        self,
        text: str,
        voice: str,
        temp_dir: Path,
        rate: str = "+14%",
        depth: int = 0
    ) -> List[str]:
        """
        Emergency fallback ONLY when an entire sentence fails 4 consecutive intact attempts.
        Splits strictly at major clauses or >= 5-syllable boundaries so phrases remain fluent
        and never stutter syllable-by-syllable.
        """
        clean_t = clean_khmer_tts_text(text, voice)
        if not clean_t:
            return []

        cf = str(temp_dir / f"rchunk_{depth}_{int(random.random()*100000)}.mp3")
        try:
            comm = edge_tts.Communicate(text=clean_t, voice=voice, rate=rate, pitch="+0Hz")
            await asyncio.wait_for(comm.save(cf), timeout=12.0)
            if os.path.exists(cf) and os.path.getsize(cf) > 100:
                return [cf]
        except Exception:
            if os.path.exists(cf):
                try: os.remove(cf)
                except Exception: pass

        if depth >= 3:
            return []

        # Split at punctuation/clause boundaries first (keep >= 2-word clauses together)
        clause_parts = [p.strip() for p in re.split(r'[\.\,\!\?។]+', clean_t) if p.strip()]
        if len(clause_parts) >= 2:
            mid = len(clause_parts) // 2
            left = " ".join(clause_parts[:mid])
            right = " ".join(clause_parts[mid:])
        else:
            space_parts = [p.strip() for p in clean_t.split() if p.strip()]
            if len(space_parts) >= 4:
                mid = len(space_parts) // 2
                left = " ".join(space_parts[:mid])
                right = " ".join(space_parts[mid:])
            else:
                syllables = split_khmer_syllables(clean_t)
                if len(syllables) < 10:
                    # Do NOT chop short phrases below 5 syllables; retry intact once after brief pause
                    await asyncio.sleep(0.8)
                    try:
                        comm = edge_tts.Communicate(text=clean_t, voice=voice, rate=rate, pitch="+0Hz")
                        await asyncio.wait_for(comm.save(cf), timeout=12.0)
                        if os.path.exists(cf) and os.path.getsize(cf) > 100:
                            return [cf]
                    except Exception:
                        if os.path.exists(cf):
                            try: os.remove(cf)
                            except Exception: pass
                    return []
                mid = len(syllables) // 2
                left = "".join(syllables[:mid])
                right = "".join(syllables[mid:])

        left_files = await self._synthesize_chunk_recursive(left, voice, temp_dir, rate=rate, depth=depth + 1)
        right_files = await self._synthesize_chunk_recursive(right, voice, temp_dir, rate=rate, depth=depth + 1)
        return left_files + right_files

    async def _synthesize_clause_concat(self, text: str, output_path: str, voice: str, rate: str = "+14%") -> bool:
        """Splits a stubborn long sentence only into large fluent clauses and stitches seamlessly."""
        temp_dir = Path(output_path).parent / "chunks"
        temp_dir.mkdir(parents=True, exist_ok=True)
        chunk_files = []
        try:
            segmented = segment_khmer_words_for_tts(text)
            chunk_files = await self._synthesize_chunk_recursive(segmented, voice, temp_dir, rate=rate, depth=0)
            if not chunk_files:
                return False

            if len(chunk_files) == 1:
                import shutil
                shutil.move(chunk_files[0], output_path)
                return os.path.exists(output_path) and os.path.getsize(output_path) > 100

            # Trim Edge-TTS dead air tightly (-52dBFS, 18ms pad) so clauses flow seamlessly without dragging
            from pydub import AudioSegment
            from pydub.silence import detect_leading_silence
            combined = AudioSegment.empty()
            for cf in chunk_files:
                seg_aud = AudioSegment.from_file(cf)
                try:
                    s_trim = max(0, detect_leading_silence(seg_aud, silence_threshold=-52.0) - 18)
                    seg_aud = seg_aud[s_trim:]
                    rev = seg_aud.reverse()
                    e_trim = max(0, detect_leading_silence(rev, silence_threshold=-52.0) - 22)
                    seg_aud = rev[e_trim:].reverse()
                except Exception:
                    pass
                if len(combined) > 0 and len(seg_aud) > 25:
                    combined = combined.append(seg_aud, crossfade=15)
                else:
                    combined += seg_aud

            combined.export(output_path, format="mp3", bitrate="64k")
            return os.path.exists(output_path) and os.path.getsize(output_path) > 100
        except Exception:
            return False
        finally:
            for cf in chunk_files:
                if os.path.exists(cf):
                    try: os.remove(cf)
                    except Exception: pass

    async def _synthesize_single(
        self,
        text: str,
        output_path: str,
        voice_name: str,
        sem: asyncio.Semaphore,
        pitch: Optional[str] = None,
        rate: Optional[str] = None
    ) -> bool:
        """
        Synthesizes an entire Khmer sentence smoothly in ONE single Edge-TTS call whenever possible.
        Retries the intact sentence with rate-limit backoff before ever attempting clause splitting,
        eliminating robotic chunk-by-chunk stuttering and dragging.
        """
        target_voice = voice_name if voice_name in ["km-KH-PisethNeural", "km-KH-SreymomNeural"] else "km-KH-PisethNeural"
        clean_text = clean_khmer_tts_text(text, target_voice)
        safe_pitch = "+0Hz"
        safe_rate = self._effective_rate(rate)

        async with sem:
            # Tiny stagger prevents simultaneous WebSocket connection spikes
            await asyncio.sleep(random.uniform(0.03, 0.12))

            for attempt_idx in range(5):
                try:
                    if os.path.exists(output_path):
                        try: os.remove(output_path)
                        except Exception: pass

                    if attempt_idx in (0, 1):
                        # Retry full intact text first (99% of errors are transient throttling/timeouts)
                        txt_to_speak = clean_text
                    elif attempt_idx == 2:
                        # Single-call word segmentation fallback
                        txt_to_speak = segment_khmer_words_for_tts(clean_text)
                    elif attempt_idx == 3:
                        # Single-call pure Khmer + punctuation normalization
                        pure_khmer = re.sub(r'[^\u1780-\u17dd\s\?\!]', ' ', segment_khmer_words_for_tts(clean_text))
                        pure_khmer = re.sub(r'\s+', ' ', pure_khmer).strip()
                        txt_to_speak = pure_khmer if len(pure_khmer) >= 2 else clean_text
                    else:
                        # Last resort ONLY: fluent >=5-syllable clause concat
                        if await self._synthesize_clause_concat(clean_text, output_path, target_voice, rate=safe_rate):
                            return True
                        return False

                    communicate = edge_tts.Communicate(
                        text=txt_to_speak,
                        voice=target_voice,
                        rate=safe_rate,
                        pitch=safe_pitch
                    )
                    await asyncio.wait_for(communicate.save(output_path), timeout=15.0)
                    if os.path.exists(output_path) and os.path.getsize(output_path) > 100:
                        return True
                except Exception as e:
                    if attempt_idx == 4:
                        logger.error(f"TTS error on [{target_voice}] '{clean_text[:25]}...': {e}")
                    else:
                        backoff = (1.2 * (attempt_idx + 1)) + random.uniform(0.15, 0.45)
                        await asyncio.sleep(backoff)

            return False

    async def _generate_all(self, segments: List[Dict[str, Any]], output_dir: str) -> List[Dict[str, Any]]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"⚡ កំពុងបង្កើតសំឡេងខ្មែរល្បឿនលឿន (Concurrent Edge-TTS: {self.max_concurrent} threads) សរុប {len(segments)} ប្រយោគ...")
        
        sem = asyncio.Semaphore(self.max_concurrent)
        is_auto_voice = self.voice == "auto"

        tasks = []
        indexed_segments = []

        for idx, seg in enumerate(segments):
            km_text = seg.get("km_text", "").strip()
            if not km_text:
                continue

            # Critical Language Guard: Edge-TTS Khmer voices fail if text contains Chinese
            if contains_chinese(km_text):
                logger.warning(f"⚠️ រកឃើញអក្សរចិនក្នុងសំឡេងខ្មែរ (#{seg.get('id', idx+1)}): '{km_text[:20]}...' -> កំពុងបកប្រែជាភាសាខ្មែរបន្ទាន់...")
                translated = fallback_translate_text(km_text)
                if translated and not contains_chinese(translated):
                    km_text = translated
                    seg["km_text"] = km_text
                else:
                    # Strip lingering Chinese characters so Edge-TTS can pronounce Khmer without failing
                    cleaned = re.sub(r'[\u4e00-\u9fff]', '', translated or km_text).strip()
                    if cleaned and len(cleaned) >= 2:
                        km_text = cleaned
                        seg["km_text"] = km_text
                    else:
                        km_text = "បាទ"
                        seg["km_text"] = km_text

            seg_id = seg.get("id", idx + 1)
            audio_file = str(output_path / f"seg_{seg_id:04d}.mp3")

            if is_auto_voice:
                voice_to_use = seg.get("assigned_voice") or "km-KH-PisethNeural"
            else:
                voice_to_use = self.voice

            seg_pitch = "+0Hz"
            seg_rate = self._effective_rate(self.speed)

            task = self._synthesize_single(km_text, audio_file, voice_to_use, sem, pitch=seg_pitch, rate=seg_rate)
            tasks.append(task)
            indexed_segments.append((seg, audio_file, voice_to_use, seg_pitch, seg_rate))

        # Acquire global TTS semaphore to prevent flooding Microsoft Edge-TTS when multi-video is active
        with _global_tts_thread_limiter:
            results_flags = await asyncio.gather(*tasks)

            final_segments = []
            for (seg, audio_file, voice_used, pitch_used, rate_used), success in zip(indexed_segments, results_flags):
                if not (success and os.path.exists(audio_file) and os.path.getsize(audio_file) > 100):
                    # Pure Edge-TTS Sequential Recovery
                    logger.warning(f"⚠️ កំពុងព្យាយាមបង្កើតសំឡេងឡើងវិញដោយប្រុងប្រយ័ត្នសម្រាប់ប្រយោគ #{seg.get('id')} ({voice_used})...")
                    try:
                        await asyncio.sleep(1.0)
                        retry_sem = asyncio.Semaphore(1)
                        await self._synthesize_single(
                            text=seg.get("km_text", ""),
                            output_path=audio_file,
                            voice_name=voice_used,
                            sem=retry_sem,
                            pitch="+0Hz",
                            rate=rate_used
                        )
                    except Exception as e_rec:
                        logger.error(f"Pure Edge-TTS recovery error for #{seg.get('id')}: {e_rec}")

                # Emergency fallback only if all recursive syllable synthesis attempts failed (network outage)
                if not (os.path.exists(audio_file) and os.path.getsize(audio_file) > 100):
                    try:
                        if os.path.exists(audio_file):
                            os.remove(audio_file)
                        fallback_word = "បាទ" if "Piseth" in voice_used else "ចាស"
                        comm_fb = edge_tts.Communicate(text=fallback_word, voice=voice_used, rate="+0%", pitch="+0Hz")
                        await asyncio.wait_for(comm_fb.save(audio_file), timeout=10.0)
                    except Exception:
                        if os.path.exists(audio_file) and os.path.getsize(audio_file) <= 100:
                            try: os.remove(audio_file)
                            except Exception: pass

                if os.path.exists(audio_file) and os.path.getsize(audio_file) > 50:
                    actual_dur = get_media_duration(audio_file)
                    seg_res = dict(seg)
                    seg_res["audio_file"] = audio_file
                    seg_res["actual_duration"] = actual_dur
                    seg_res["voice_used"] = voice_used
                    seg_res["pitch_used"] = "+0Hz"
                    seg_res["rate_used"] = rate_used
                    final_segments.append(seg_res)
                else:
                    logger.error(f"❌ មិនអាចបង្កើតសំឡេងសម្រាប់ប្រយោគ #{seg.get('id')}")

        logger.success(f"បង្កើតសំឡេងខ្មែរបានជោគជ័យល្បឿនលឿន {len(final_segments)}/{len(segments)} ប្រយោគ!")
        return final_segments

    def generate_speech(self, segments: List[Dict[str, Any]], output_dir: str) -> List[Dict[str, Any]]:
        """Synchronous wrapper to run concurrent async TTS generation."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import nest_asyncio
                nest_asyncio.apply()
                return loop.run_until_complete(self._generate_all(segments, output_dir))
            else:
                return loop.run_until_complete(self._generate_all(segments, output_dir))
        except RuntimeError:
            return asyncio.run(self._generate_all(segments, output_dir))
