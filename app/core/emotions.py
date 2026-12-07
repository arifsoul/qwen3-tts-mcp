"""Emotion / expression catalog and resolution helpers.

Qwen3-TTS controls style with a natural-language `instruct` (1.7B CustomVoice only).
This module maps friendly emotion names (English + Bahasa Indonesia aliases) to
rich instructions, a mild prosody (speed) hint, and supports intensity levels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

INTENSITIES = ("low", "medium", "high")
_INTENSITY_ALIASES = {
    "low": "low", "rendah": "low", "soft": "low", "ringan": "low", "subtle": "low",
    "medium": "medium", "sedang": "medium", "normal": "medium", "mid": "medium",
    "high": "high", "tinggi": "high", "strong": "high", "kuat": "high", "intense": "high",
}
_INTENSITY_PREFIX = {
    "low": "slightly, with subtle restraint",
    "medium": "clearly",
    "high": "very strongly, with intense and exaggerated expressiveness",
}
# speed multiplier is blended toward 1.0 for low and amplified a bit for high
_INTENSITY_SPEED_WEIGHT = {"low": 0.5, "medium": 1.0, "high": 1.3}


@dataclass(frozen=True)
class Emotion:
    id: str
    category: str
    instruct: str  # English description (best understood by the model)
    speed: float = 1.0  # prosody hint (used when real instruct is unavailable)
    aliases: Tuple[str, ...] = ()
    label_id: str = ""  # Bahasa Indonesia label


def _e(id: str, cat: str, instruct: str, speed: float, label_id: str, *aliases: str) -> Emotion:
    return Emotion(id=id, category=cat, instruct=instruct, speed=speed, aliases=tuple(aliases), label_id=label_id)


_CATALOG: List[Emotion] = [
    # --- Positive ---
    _e("happy", "positive", "a happy, cheerful, bright and smiling tone", 1.05, "senang", "bahagia", "gembira", "ceria", "cheerful"),
    _e("excited", "positive", "an excited, energetic, enthusiastic tone with rising pitch", 1.12, "antusias", "bersemangat", "semangat", "enthusiastic"),
    _e("joyful", "positive", "a joyful, delighted and overjoyed tone", 1.08, "riang", "suka cita", "girang"),
    _e("laughing", "positive", "speaking while laughing, amused and giggling between words", 1.0, "tertawa", "ketawa", "laugh", "giggle", "terkekeh"),
    _e("amused", "positive", "an amused, playful and lightly teasing tone", 1.02, "geli", "terhibur", "playful", "jenaka"),
    _e("proud", "positive", "a proud, confident and satisfied tone", 0.97, "bangga", "percaya diri"),
    _e("grateful", "positive", "a warm, grateful and heartfelt tone", 0.95, "bersyukur", "terima kasih", "thankful", "terharu"),
    _e("loving", "positive", "a loving, affectionate, tender and caring tone", 0.92, "penuh kasih", "sayang", "romantic", "romantis", "affectionate"),
    _e("hopeful", "positive", "a hopeful, optimistic and encouraging tone", 1.0, "berharap", "optimis", "optimistic"),
    _e("relieved", "positive", "a relieved tone, letting out a breath, relaxed after tension", 0.95, "lega"),
    _e("surprised", "positive", "a surprised, astonished tone with sudden high pitch", 1.1, "terkejut", "kaget", "takjub", "amazed", "wow"),
    # --- Negative ---
    _e("sad", "negative", "a sad, sorrowful, low and heavy tone, speaking slowly", 0.88, "sedih", "duka", "pilu", "sorrowful"),
    _e("crying", "negative", "speaking while crying, voice trembling and breaking with sobs", 0.85, "menangis", "tangis", "sobbing", "isak"),
    _e("angry", "negative", "an angry, furious and aggressive tone, loud and sharp", 1.08, "marah", "murka", "kesal", "furious"),
    _e("annoyed", "negative", "an annoyed, irritated and impatient tone", 1.04, "jengkel", "kesel", "irritated", "sebal", "gemas"),
    _e("frustrated", "negative", "a frustrated, exasperated tone with a heavy sigh", 1.03, "frustrasi", "putus asa", "exasperated"),
    _e("disappointed", "negative", "a disappointed, let-down and deflated tone", 0.9, "kecewa", "let down"),
    _e("scared", "negative", "a scared, frightened and trembling tone, breathy and fast", 1.12, "takut", "ketakutan", "afraid", "terrified", "ngeri"),
    _e("nervous", "negative", "a nervous, anxious and hesitant tone with unsteady pacing", 1.05, "gugup", "cemas", "anxious", "khawatir", "worried"),
    _e("lonely", "negative", "a lonely, melancholic and wistful tone, soft and distant", 0.88, "kesepian", "melankolis", "melancholic", "sepi"),
    _e("guilty", "negative", "a guilty, remorseful and apologetic tone, quiet and subdued", 0.9, "bersalah", "menyesal", "apologetic", "remorseful"),
    _e("disgusted", "negative", "a disgusted, repulsed tone with contempt", 0.97, "jijik", "muak"),
    _e("jealous", "negative", "a jealous, bitter and envious tone", 0.98, "cemburu", "iri", "envious"),
    _e("sarcastic", "negative", "a sarcastic, dry and mocking tone", 0.95, "sarkastik", "menyindir", "sinis", "mocking", "cynical"),
    _e("contemptuous", "negative", "a contemptuous, scornful and condescending tone", 0.93, "meremehkan", "arogan", "arrogant", "scornful"),
    # --- Calm / neutral ---
    _e("neutral", "calm", "a neutral, natural and even tone", 1.0, "netral", "normal", "biasa", "datar"),
    _e("calm", "calm", "a calm, relaxed, steady and composed tone", 0.95, "tenang", "santai", "relaxed", "kalem"),
    _e("soothing", "calm", "a soothing, gentle, comforting tone, like calming someone down", 0.9, "menenangkan", "lembut", "gentle", "comforting"),
    _e("whisper", "calm", "whispering softly, very quiet and breathy", 0.9, "berbisik", "bisik", "whispering", "hushed"),
    _e("sleepy", "calm", "a sleepy, drowsy and yawning tone, slow and slurred", 0.85, "mengantuk", "ngantuk", "drowsy", "tired", "lelah", "capek"),
    _e("serious", "calm", "a serious, firm and grave tone", 0.96, "serius", "tegas", "stern", "firm"),
    _e("thoughtful", "calm", "a thoughtful, contemplative and reflective tone, slow and pausing", 0.9, "merenung", "berpikir", "reflective", "pensive"),
    # --- Communication styles ---
    _e("professional", "style", "a professional, clear, polished and trustworthy tone", 1.0, "profesional", "formal", "corporate"),
    _e("friendly", "style", "a friendly, warm, approachable and welcoming tone", 1.02, "ramah", "hangat", "warm", "welcoming"),
    _e("confident", "style", "a confident, assertive and persuasive tone", 1.0, "percaya diri", "yakin", "assertive"),
    _e("storytelling", "style", "an engaging storyteller tone with dramatic pacing and expressive pauses", 0.95, "bercerita", "dongeng", "narrator", "narrative", "storyteller"),
    _e("dramatic", "style", "a dramatic, theatrical and highly expressive tone", 0.95, "dramatis", "teatrikal", "theatrical"),
    _e("news_anchor", "style", "a crisp, authoritative news anchor tone, clear and measured", 1.05, "penyiar berita", "berita", "news", "anchor", "reporter"),
    _e("commanding", "style", "a commanding, authoritative and powerful tone", 1.0, "memerintah", "berwibawa", "authoritative", "komando"),
    _e("urgent", "style", "an urgent, hurried and alarmed tone, fast and tense", 1.18, "mendesak", "darurat", "panik", "panicked", "panic"),
    _e("shouting", "style", "shouting loudly, projecting the voice with high volume", 1.05, "berteriak", "teriak", "yelling", "menjerit"),
    _e("sing_song", "style", "a sing-song, melodic and playful lilting tone", 1.0, "bernyanyi", "melodis", "singsong", "lilting"),
    _e("cute", "style", "a cute, sweet, high-pitched and childlike tone", 1.04, "imut", "manis", "lucu", "kawaii", "childlike"),
    _e("mysterious", "style", "a mysterious, low and suspenseful tone", 0.9, "misterius", "seram", "spooky", "creepy"),
    _e("sassy", "style", "a sassy, cheeky and confident attitude-filled tone", 1.03, "centil", "genit", "cheeky", "judes"),
    _e("motivational", "style", "an inspiring, motivational and uplifting speaker tone with strong emphasis", 1.03, "motivasi", "inspiratif", "inspiring", "memotivasi"),
    _e("empathetic", "style", "an empathetic, compassionate and understanding tone", 0.94, "empati", "peduli", "compassionate", "simpatik", "sympathetic"),
]


def _norm(key: str) -> str:
    return re.sub(r"[\s\-]+", "_", key.strip().lower())


_INDEX: Dict[str, Emotion] = {}
for _em in _CATALOG:
    for _k in (_em.id, _em.label_id, *_em.aliases):
        if _k:
            _INDEX.setdefault(_norm(_k), _em)


def list_emotions() -> List[Dict[str, object]]:
    return [
        {
            "id": e.id,
            "category": e.category,
            "label_id": e.label_id,
            "aliases": list(e.aliases),
            "instruct": e.instruct,
        }
        for e in _CATALOG
    ]


def get_emotion(name: str) -> Emotion:
    em = _INDEX.get(_norm(name))
    if em is None:
        raise ValueError(
            f"Unknown emotion '{name}'. Use GET /v1/emotions for the supported list "
            f"(e.g. {', '.join(e.id for e in _CATALOG[:8])}, ...)."
        )
    return em


def resolve_intensity(value: Optional[str]) -> str:
    if not value:
        return "medium"
    key = value.strip().lower()
    if key not in _INTENSITY_ALIASES:
        raise ValueError(f"Unknown intensity '{value}'. Use one of: low, medium, high.")
    return _INTENSITY_ALIASES[key]


def parse_emotions(spec: str) -> List[Emotion]:
    """Parse 'sad' or a blend such as 'sad+angry' / 'sad, hopeful' into emotions (max 3)."""
    parts = [p for p in re.split(r"[+,/&]|\s+dan\s+|\s+and\s+", spec) if p.strip()]
    if not parts:
        raise ValueError("Emotion must not be empty.")
    return [get_emotion(p) for p in parts[:3]]


def build_instruct(
    emotion: Optional[str],
    intensity: Optional[str] = None,
    extra_instruct: Optional[str] = None,
) -> Optional[str]:
    """Compose the final natural-language instruct (max ~500 chars)."""
    pieces: List[str] = []
    if emotion and emotion.strip():
        ems = parse_emotions(emotion)
        level = resolve_intensity(intensity)
        descr = " mixed with ".join(e.instruct for e in ems)
        pieces.append(f"Speak with {_INTENSITY_PREFIX[level]} {descr}. Keep the speech natural and fully expressive.")
    if extra_instruct and extra_instruct.strip():
        pieces.append(extra_instruct.strip())
    if not pieces:
        return None
    return " ".join(pieces)[:500]


def prosody_speed(emotion: Optional[str], intensity: Optional[str], speed: float) -> float:
    """Speed multiplier hint, used when real instruct is not available (cloned voices)."""
    if not emotion or not emotion.strip():
        return speed
    ems = parse_emotions(emotion)
    w = _INTENSITY_SPEED_WEIGHT[resolve_intensity(intensity)]
    factor = 1.0
    for e in ems:
        factor *= 1.0 + (e.speed - 1.0) * w / len(ems)
    return max(0.5, min(2.0, speed * factor))


def canonical_id(emotion: str) -> str:
    return parse_emotions(emotion)[0].id


@dataclass(frozen=True)
class EmotionSegment:
    text: str
    emotion: Optional[str] = None
    intensity: Optional[str] = None


_TAG_RE = re.compile(r"\[([^\[\]]{1,80})\]")


def _try_parse_tag(
    inner: str,
    default_emotion: Optional[str],
    default_intensity: Optional[str],
) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Try parsing `[inner]` as an emotion tag or reset tag.
    Returns `(is_tag, emotion, intensity)`. Unknown bracketed text returns `(False, None, None)`.
    """
    raw = inner.strip()
    if not raw:
        return False, None, None
    if raw == "/" or raw.startswith("/") or raw.lower() in {"reset", "default"}:
        return True, default_emotion, default_intensity

    emo_part = raw
    int_part: Optional[str] = None
    for sep in (":", "|"):
        if sep in raw:
            left, right = raw.split(sep, 1)
            emo_part, int_part = left.strip(), right.strip()
            break

    try:
        ems = parse_emotions(emo_part)
        lvl = resolve_intensity(int_part) if int_part else default_intensity
        return True, "+".join(e.id for e in ems), lvl
    except ValueError:
        return False, None, None


def parse_tagged_segments(
    text: str,
    default_emotion: Optional[str] = None,
    default_intensity: Optional[str] = None,
) -> Tuple[List[EmotionSegment], bool]:
    """
    Split text with inline `[emotion]` / `[emotion:intensity]` / `[/]` tags into segments.
    Returns `(segments, used_tags)`. Unknown `[...]` tokens are preserved as literal text.
    """
    if not text:
        return [], False

    segments: List[EmotionSegment] = []
    cur_emo = default_emotion
    cur_int = default_intensity
    pos = 0
    used_tags = False

    for match in _TAG_RE.finditer(text):
        is_tag, next_emo, next_int = _try_parse_tag(
            match.group(1), default_emotion, default_intensity
        )
        if not is_tag:
            continue
        used_tags = True
        chunk = text[pos : match.start()].strip()
        if chunk:
            segments.append(EmotionSegment(text=chunk, emotion=cur_emo, intensity=cur_int))
        cur_emo = next_emo
        cur_int = next_int
        pos = match.end()

    tail = text[pos:].strip()
    if tail:
        segments.append(EmotionSegment(text=tail, emotion=cur_emo, intensity=cur_int))

    if not used_tags:
        stripped = text.strip()
        return (
            [EmotionSegment(text=stripped, emotion=default_emotion, intensity=default_intensity)]
            if stripped
            else []
        ), False

    return segments, True

