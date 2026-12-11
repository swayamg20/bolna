"""Tone tags: how a reply should sound, carried beside its text and never spoken.

An agent that opts in (task_config.tone_tags) lets its LLM open a reply with one tag from a
closed set, e.g. "<gentle> I'm really sorry to hear that." The tag is pulled out of the
streamed reply before the text reaches the synthesizer, history or the transcript; the tone
it names travels on the packet's meta_info["tone"] and the synthesizer renders it.

A reply without a tag passes through byte for byte, so most replies sound as they do today.
"""

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Tone:
    rate: float  # multiplies the voice's configured speed
    sentence_break_ms: int  # silence after each sentence; 0 keeps the voice's own pacing
    lead_pause_ms: int  # the reply starts no sooner than this after the caller stops; 0 keeps today's gate
    style: Optional[str] = None  # provider speaking style where the voice has one (Azure express-as)
    # Told to the LLM on the next request after a reply in this tone. History never shows tags, so without it
    # the model cannot see that it was already being brisk and drifts back to normal.
    carry_over: Optional[str] = None


TONES = {
    # The caller shared something hard: a beat before speaking, slower, softer, room between sentences.
    "gentle": Tone(rate=0.9, sentence_break_ms=500, lead_pause_ms=1300, style="empathetic"),
    # The caller is short on time: quicker, and no added pauses, for as long as they are.
    "brisk": Tone(
        rate=1.12,
        sentence_break_ms=0,
        lead_pause_ms=0,
        carry_over="Your last reply was <brisk> because the caller is short on time. Start this one with <brisk> "
        "as well, unless they have since said they have time.",
    ),
}

# Only how the reply sounds: what to say stays the agent's own prompt, so turning tags on changes delivery, not words.
TONE_TAG_INSTRUCTIONS = """## How your reply should sound
Your replies are spoken aloud on a phone call, and most need nothing extra. Start a reply with a tone tag only in these two situations:
- <gentle> when the caller has just shared something hard: losing a job, illness, a death, money trouble.
- <brisk> when the caller is in a hurry or asked you to be quick, for example while driving. Keep starting replies with <brisk> until they say they have time.
Write the tag exactly as shown, once, at the very start of the reply, and never mention it. Otherwise write no tag."""

_NAMES = "|".join(TONES)
# A complete tag, plus the spaces after it so "<gentle> I'm" leaves "I'm", not " I'm".
_TAG = re.compile(rf"<\s*({_NAMES})\s*>[ \t]*", re.IGNORECASE)
# The start of a tag that the next chunk could still complete: "<", "<ge", "< gentle ".
_OPEN_TAG = re.compile(r"<\s*([A-Za-z]*)(\s*)")
_MAX_TAG_LEN = max(len(name) for name in TONES) + 8


def _could_become_tag(fragment: str) -> bool:
    if len(fragment) > _MAX_TAG_LEN:
        return False
    match = _OPEN_TAG.fullmatch(fragment)
    if not match:
        return False
    name, trailing_space = match.group(1).lower(), match.group(2)
    if name and trailing_space:
        return name in TONES  # "<gentle " can still close; "<gen " cannot
    return any(tone.startswith(name) for tone in TONES)


def strip_tone_tags(text: str) -> tuple[str, Optional[str]]:
    """Remove every complete tone tag from a whole string; returns (clean text, last tone named)."""
    tone = None

    def _drop(match):
        nonlocal tone
        tone = match.group(1).lower()
        return ""

    return _TAG.sub(_drop, text), tone


class ToneTagStream:
    """Strips tone tags from a reply that arrives in chunks split at arbitrary points.

    Holds back only a trailing fragment that could still become a tag ("<gen"), so text
    without a "<" is returned the moment it arrives and the first word is never delayed.
    """

    def __init__(self):
        self.tone: Optional[str] = None  # the last tag seen; it applies from there to the end of the reply
        self._held = ""
        self._after_tag = False  # a tag closed the last chunk, so this chunk's leading spaces belong to it

    def feed(self, chunk: str, final: bool = False) -> str:
        if self._after_tag:
            chunk = chunk.lstrip(" \t")
            self._after_tag = not chunk
        text = self._held + chunk
        self._held = ""
        if "<" not in text:
            return text

        pieces, pos = [], 0
        for match in _TAG.finditer(text):
            pieces.append(text[pos : match.start()])
            self.tone = match.group(1).lower()
            pos = match.end()
        self._after_tag = pos > 0 and pos == len(text)
        rest = text[pos:]

        cut = rest.rfind("<")
        if cut != -1 and _could_become_tag(rest[cut:]):
            if not final:
                self._held = rest[cut:]
                rest = rest[:cut]
            elif re.search(r"[A-Za-z]", rest[cut:]):
                rest = rest[:cut]  # a tag the model never closed is not speech; a lone "<" is left alone
        pieces.append(rest)
        return "".join(pieces)


def with_tone_instructions(messages: list, previous_tone: Optional[str] = None) -> list:
    """A copy of the LLM request with the tone-tag instructions added to its system prompt, plus the previous
    reply's carry-over note when its tone has one.

    Copies instead of editing in place: the caller writes `messages` back into history.
    """
    instructions = TONE_TAG_INSTRUCTIONS
    carry_over = TONES[previous_tone].carry_over if previous_tone in TONES else None
    if carry_over:
        instructions = f"{instructions}\n{carry_over}"
    for i, msg in enumerate(messages):
        if msg.get("role") == "system":
            if not isinstance(msg.get("content"), str):
                return messages
            updated = {**msg, "content": f"{msg['content']}\n\n{instructions}"}
            return messages[:i] + [updated] + messages[i + 1 :]
    return [{"role": "system", "content": instructions}] + messages


def lead_pause_ms(tone: Optional[str]) -> int:
    profile = TONES.get(tone) if tone else None
    return profile.lead_pause_ms if profile else 0
