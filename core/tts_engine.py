import asyncio
import os
import re
import random
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
import edge_tts
from utils.logger import logger
from utils.file_utils import get_media_duration
from core.translator import contains_chinese, fallback_translate_text

# Global Semaphore to prevent Microsoft Edge-TTS rate-limiting across concurrent videos
_global_tts_thread_limiter = threading.Semaphore(3)

def clean_khmer_tts_text(text: str, target_voice: str = "km-KH-PisethNeural") -> str:
    """
    Sanitizes Khmer text for Microsoft Azure Edge-TTS:
    1. Removes foreign Chinese or Thai characters.
    2. Strips leading and trailing dots, ellipses (... or …), dashes, tildes (~, _, -) that crash Azure Khmer G2P.
    3. Normalizes repeated dots or ellipses inside text to a single comma pause.
    4. Strips bracketed annotations.
    5. Fallbacks safely to polite affirmation if text becomes empty.
    """
    clean = text.strip()
    clean = re.sub(r'[\u4e00-\u9fff\u0e00-\u0e7f\x00-\x1f\x7f-\x9f]', '', clean).strip()
    clean = re.sub(r'[\(\[\{（【][^\)\]\}）】]*[\)\]\}）】]', '', clean).strip()
    clean = re.sub(r'[\.\…\~—\-_]+$', '', clean).strip()
    clean = re.sub(r'^[\.\…\~—\-_]+', '', clean).strip()
    clean = re.sub(r'[\.\…]{2,}', ' ', clean).strip()
    if not clean:
        clean = "បាទ" if "Piseth" in target_voice else "ចាស"
    return clean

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

    def set_voice(self, voice: str):
        self.voice = voice

    def set_speed(self, speed: str):
        self.speed = speed

    def set_pitch(self, pitch: str):
        self.pitch = pitch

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
        Synthesize a single text sentence into an audio file strictly using Microsoft Neural Edge-TTS.
        Guarantees 100% voice purity:
        - Male lines are strictly km-KH-PisethNeural.
        - Female lines are strictly km-KH-SreymomNeural.
        - ZERO third-party / robot voice fallbacks (NO gTTS).
        - Pitch is strictly locked to +0Hz and rate to +0%.
        - Progressive sanitization and exponential backoff on NoAudioReceived.
        """
        target_voice = voice_name if voice_name in ["km-KH-PisethNeural", "km-KH-SreymomNeural"] else "km-KH-PisethNeural"
        clean_text = clean_khmer_tts_text(text, target_voice)
        safe_pitch = "+0Hz"
        safe_rate = "+0%"

        async with sem:
            # 5 resilient retry attempts with exponential backoff and jitter
            for attempt_idx in range(5):
                try:
                    # Clean up any lingering 0-byte or corrupted file
                    if os.path.exists(output_path):
                        try:
                            os.remove(output_path)
                        except Exception:
                            pass

                    # On later attempts, try progressively simplified text
                    txt_to_speak = clean_text
                    if attempt_idx >= 3:
                        # Strip all punctuation and keep pure Khmer letters only
                        pure_khmer = re.sub(r'[^\u1780-\u17ff\s]', '', clean_text).strip()
                        txt_to_speak = pure_khmer if len(pure_khmer) >= 2 else ("បាទ" if "Piseth" in target_voice else "ចាស")

                    communicate = edge_tts.Communicate(
                        text=txt_to_speak,
                        voice=target_voice,
                        rate=safe_rate,
                        pitch=safe_pitch
                    )
                    await communicate.save(output_path)
                    if os.path.exists(output_path) and os.path.getsize(output_path) > 100:
                        return True
                except Exception as e:
                    if attempt_idx == 4:
                        logger.error(f"TTS error on [{target_voice}] '{clean_text[:25]}...': {e}")
                    else:
                        backoff = (1.2 * (attempt_idx + 1)) + random.uniform(0.1, 0.4)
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
            seg_rate = "+0%"

            task = self._synthesize_single(km_text, audio_file, voice_to_use, sem, pitch=seg_pitch, rate=seg_rate)
            tasks.append(task)
            indexed_segments.append((seg, audio_file, voice_to_use, seg_pitch, seg_rate))

        # Acquire global TTS semaphore to prevent flooding Microsoft Edge-TTS when multi-video is active
        with _global_tts_thread_limiter:
            results_flags = await asyncio.gather(*tasks)

        final_segments = []
        for (seg, audio_file, voice_used, pitch_used, rate_used), success in zip(indexed_segments, results_flags):
            if not (success and os.path.exists(audio_file) and os.path.getsize(audio_file) > 100):
                # Pure Edge-TTS Sequential Recovery (strictly voice_used, pitch=+0Hz, rate=+0%)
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
                        rate="+0%"
                    )
                except Exception as e_rec:
                    logger.error(f"Pure Edge-TTS recovery error for #{seg.get('id')}: {e_rec}")

            # Guaranteed fallback: If an individual sentence failed completely, synthesize polite safe affirmation so the video never breaks
            if not (os.path.exists(audio_file) and os.path.getsize(audio_file) > 50):
                try:
                    fallback_word = "បាទ" if "Piseth" in voice_used else "ចាស"
                    comm_fb = edge_tts.Communicate(text=fallback_word, voice=voice_used, rate="+0%", pitch="+0Hz")
                    await comm_fb.save(audio_file)
                except Exception:
                    pass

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
