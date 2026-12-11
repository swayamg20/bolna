"""Tone tags are pulled out of a streamed reply wherever the chunks split, and untagged text is untouched."""

import pytest

from bolna.helpers.tone_tags import (
    TONE_TAG_INSTRUCTIONS,
    TONES,
    ToneTagStream,
    lead_pause_ms,
    strip_tone_tags,
    with_tone_instructions,
)

REPLY = "<gentle> I'm really sorry to hear that. There's no pressure to sort it out today."
SPOKEN = "I'm really sorry to hear that. There's no pressure to sort it out today."


def _stream(chunks):
    parser = ToneTagStream()
    out = [parser.feed(chunk, final=i == len(chunks) - 1) for i, chunk in enumerate(chunks)]
    return out, parser.tone


@pytest.mark.parametrize("cut", range(1, len(REPLY)))
def test_a_tag_split_at_any_point_is_never_spoken(cut):
    out, tone = _stream([REPLY[:cut], REPLY[cut:]])
    assert "".join(out) == SPOKEN
    assert tone == "gentle"


def test_a_reply_streamed_one_character_at_a_time():
    out, tone = _stream(list(REPLY))
    assert "".join(out) == SPOKEN
    assert tone == "gentle"


def test_untagged_chunks_pass_through_unchanged_and_immediately():
    chunks = ["Your EMI of ₹8,500 is due", " on the 15th. Would you like", " to pay by UPI?"]
    out, tone = _stream(chunks)
    assert out == chunks  # same text, same chunk boundaries: nothing held back
    assert tone is None


def test_a_chunk_that_is_only_a_tag_yields_nothing():
    parser = ToneTagStream()
    assert parser.feed("<brisk>") == ""
    assert parser.feed("Sure, two lines.") == "Sure, two lines."
    assert parser.tone == "brisk"


def test_only_a_possible_tag_start_is_held_back():
    parser = ToneTagStream()
    assert parser.feed("Okay <ge") == "Okay "
    assert parser.feed("ntle> take your time.", final=True) == "take your time."
    assert parser.tone == "gentle"


def test_angle_brackets_that_are_not_tags_are_spoken_as_written():
    out, tone = _stream(["Pay if a < b and ", "<b>bold</b> stays."])
    assert "".join(out) == "Pay if a < b and <b>bold</b> stays."
    assert tone is None


def test_a_tag_left_unclosed_at_the_end_of_the_reply_is_dropped():
    out, _ = _stream(["That's all for now. <gen"])
    assert "".join(out) == "That's all for now. "


def test_a_lone_angle_bracket_at_the_end_is_kept():
    out, _ = _stream(["Is 3 <"])
    assert "".join(out) == "Is 3 <"


def test_a_later_tag_sets_the_tone_from_there_on():
    out, tone = _stream(["Okay. <brisk> Two things", " quickly."])
    assert "".join(out) == "Okay. Two things quickly."
    assert tone == "brisk"


def test_tags_are_case_and_space_tolerant():
    out, tone = _stream(["< Gentle >I'm so sorry."])
    assert "".join(out) == "I'm so sorry."
    assert tone == "gentle"


def test_strip_tone_tags_cleans_a_whole_reply():
    assert strip_tone_tags(REPLY) == (SPOKEN, "gentle")
    assert strip_tone_tags("No tag here.") == ("No tag here.", None)


def test_instructions_are_added_to_a_copy_of_the_system_prompt():
    messages = [{"role": "system", "content": "You are a loan agent."}, {"role": "user", "content": "hi"}]
    updated = with_tone_instructions(messages)
    assert updated[0]["content"].endswith(TONE_TAG_INSTRUCTIONS)
    assert messages[0]["content"] == "You are a loan agent."  # history's copy is untouched
    assert updated[1] is messages[1]


def test_after_a_brisk_reply_the_next_request_is_reminded_to_stay_brisk():
    messages = [{"role": "system", "content": "You are a loan agent."}]
    reminded = with_tone_instructions(messages, previous_tone="brisk")[0]["content"]
    assert reminded.endswith(TONES["brisk"].carry_over)
    for previous in (None, "gentle"):  # a gentle reply is for that moment only
        assert with_tone_instructions(messages, previous)[0]["content"].endswith(TONE_TAG_INSTRUCTIONS)


def test_lead_pause_only_for_tones_that_ask_for_one():
    assert lead_pause_ms("gentle") > 0
    assert lead_pause_ms("brisk") == 0
    assert lead_pause_ms(None) == 0
