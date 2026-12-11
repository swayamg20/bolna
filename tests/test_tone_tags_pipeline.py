"""Tone tags inside the real reply path: generation, synthesis, the default handlers and barge-in history.

A tagged reply is cut into chunks wherever the stream splits it. The tag must never reach the
synthesizer, history or the transcript; its tone rides on every packet; an interrupted reply keeps
only what the caller heard; and an untagged reply is exactly what it was before.
"""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.helpers.tone_tags import TONE_TAG_INSTRUCTIONS, TONES
from bolna.helpers.utils import format_messages
from bolna.input_handlers.default import DefaultInputHandler
from bolna.llms.types import LLMStreamChunk
from bolna.output_handlers.default import DefaultOutputHandler
from bolna.synthesizer.azure_synthesizer import AzureSynthesizer, split_sentences

SYSTEM = "You are Asha, calling about a loan repayment."
CALLER = "I lost my job last month. I can't pay this week."
SENTENCES = [
    "I'm really sorry to hear that.",
    "There's no pressure to sort it out today.",
    "I can check whether we can move the date.",
]
SPOKEN = " ".join(SENTENCES)

# The same reply cut where a stream could cut it: inside the tag, right after it, and word by word with the
# tag in pieces. The LLM wrappers cut each chunk at a space and drop it, and llm_response joins chunks with a
# space, so a pipeline test keeps that contract; ToneTagStream's own tests cut at every character.
SPLITS = {
    "inside_the_tag": ["<gen", "tle> " + SENTENCES[0], SENTENCES[1], SENTENCES[2]],
    "tag_alone": ["<gentle>", SENTENCES[0], SENTENCES[1], SENTENCES[2]],
    "word_by_word": ["<", "gen", "tle>"] + SPOKEN.split(" "),
}


def _agent(chunks, seen):
    async def generate(messages, synthesize=True, meta_info=None, **kwargs):
        seen["messages"] = messages
        for chunk in chunks:
            yield LLMStreamChunk(data=chunk, end_of_stream=False)
        yield LLMStreamChunk(data="", end_of_stream=True)

    return MagicMock(generate=generate)


def _task_manager(agent, tone_tags=True):
    tm = TaskManager.__new__(TaskManager)
    tm.tone_tags_enabled = tone_tags
    tm.task_id = 0
    tm.tools = {"input": MagicMock(), "llm_agent": agent}
    tm.conversation_history = ConversationHistory()
    tm._pending_assistant_history = {}
    tm._pending_user_input = None
    tm._sent_audio_sequences = set()
    tm._committed_assistant_sequences = set()
    tm._rendered_before_failure = {}
    tm._blocked_sequences = set()
    tm._last_spoken_assistant = None
    tm._last_spoken_user_input = None
    tm._turn_msg_map = {}
    tm.on_turn_usage = None
    tm.on_overflow = None
    tm.hangup_triggered = False
    tm.conversation_ended = False
    tm.run_id = "run"
    tm.language = "en"
    tm.stream = True
    tm.turn_based_conversation = False
    tm.llm_config = {"model": "gpt-4o-mini", "provider": "openai"}
    tm.llm_latencies = SimpleNamespace(turn_latencies=[])
    tm._stamp_llm_latency_dict = MagicMock()
    tm._inject_language_instruction = lambda messages: messages
    tm.prompt_transcript_due = lambda speculative=False: False
    tm._TaskManager__process_stop_words = lambda data, meta_info: data
    tm._turn_audio_flushed = asyncio.Event()
    tm._turn_audio_flushed.set()
    tm.turn_audio_flush_claims = 0
    tm._turn_eos_forwarded = False
    tm.synthesizer_tasks = []
    tm.forwarded = []

    async def _synthesize(packet):
        tm.forwarded.append(packet)

    tm._synthesize = _synthesize
    return tm


async def _generate(tm, history):
    meta_info = {"llm_start_time": time.time(), "sequence_id": 5, "turn_id": 2, "response_uid": "r2"}
    with patch("bolna.agent_manager.task_manager.convert_to_request_log"):
        await TaskManager._TaskManager__do_llm_generation_impl(tm, history, meta_info, "synthesizer")
    await asyncio.gather(*tm.synthesizer_tasks)
    return meta_info


def _history():
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": CALLER}]


def _spoken_packets(tm):
    return [p for p in tm.forwarded if p["data"].strip()]


# --- a reply split across chunks ---


@pytest.mark.parametrize("chunks", SPLITS.values(), ids=SPLITS.keys())
async def test_a_tag_split_across_chunks_is_never_sent_to_the_voice(chunks):
    tm = _task_manager(_agent(chunks, {}))
    await _generate(tm, _history())

    voiced = " ".join(p["data"] for p in tm.forwarded)
    assert "<" not in voiced and "gentle" not in voiced
    assert " ".join(voiced.split()) == SPOKEN


@pytest.mark.parametrize("chunks", SPLITS.values(), ids=SPLITS.keys())
async def test_every_spoken_chunk_carries_the_tone(chunks):
    tm = _task_manager(_agent(chunks, {}))
    await _generate(tm, _history())

    assert _spoken_packets(tm)
    assert all(p["meta_info"]["tone"] == "gentle" for p in _spoken_packets(tm))


@pytest.mark.parametrize("chunks", SPLITS.values(), ids=SPLITS.keys())
async def test_history_and_transcript_never_see_the_tag(chunks):
    tm = _task_manager(_agent(chunks, {}))
    history = _history()
    await _generate(tm, history)
    tm._commit_staged_assistant_history(5)

    stored = [m["content"] for m in tm.conversation_history.messages if m["role"] == "assistant"]
    assert " ".join(stored[0].split()) == SPOKEN
    for text in (format_messages(tm.conversation_history.messages), str(history)):
        assert "<gentle>" not in text and "tone" not in text


async def test_the_llm_is_told_about_tags_but_history_keeps_the_original_prompt():
    seen = {}
    tm = _task_manager(_agent(SPLITS["tag_alone"], seen))
    history = _history()
    await _generate(tm, history)

    assert seen["messages"][0]["content"] == f"{SYSTEM}\n\n{TONE_TAG_INSTRUCTIONS}"
    assert history[0]["content"] == SYSTEM


async def test_the_request_after_a_brisk_reply_carries_the_reminder_and_history_does_not():
    seen = {}
    tm = _task_manager(_agent(["<brisk> Your EMI is ₹8,500, due the 15th."], seen))
    history = _history()
    await _generate(tm, history)
    tm.tools["llm_agent"] = _agent(["It's ₹8,500."], seen)
    await _generate(tm, history + [{"role": "user", "content": "How much again?"}])

    assert seen["messages"][0]["content"].endswith(TONES["brisk"].carry_over)
    assert history[0]["content"] == SYSTEM


async def test_a_tool_follow_up_does_not_inherit_the_last_replys_tone():
    tm = _task_manager(_agent(["Done, your new date is the 22nd."], {}))
    meta_info = {"llm_start_time": time.time(), "sequence_id": 6, "turn_id": 3, "tone": "gentle"}
    with patch("bolna.agent_manager.task_manager.convert_to_request_log"):
        await TaskManager._TaskManager__do_llm_generation_impl(tm, _history(), meta_info, "synthesizer")
    await asyncio.gather(*tm.synthesizer_tasks)

    assert all("tone" not in p["meta_info"] for p in tm.forwarded)


# --- untagged replies are untouched ---


@pytest.mark.parametrize("tone_tags", [False, True], ids=["flag_off", "flag_on"])
async def test_an_untagged_reply_reaches_the_voice_exactly_as_before(tone_tags):
    chunks = ["Your EMI of ₹8,500 is due", " on the 15th. Would you like", " to pay by UPI?"]
    tm = _task_manager(_agent(chunks, {}), tone_tags=tone_tags)
    await _generate(tm, _history())

    assert [p["data"] for p in tm.forwarded] == chunks + [""]
    assert all("tone" not in p["meta_info"] for p in tm.forwarded)


# --- an interrupted reply, through the default output and input handlers ---


class _FakeWebSocket:
    def __init__(self):
        self.marks = []

    async def send_text(self, text):
        self.marks.append(json.loads(text)["name"])

    async def send_json(self, payload):
        pass


def _as_tts_audio(packet):
    """What a per-request synthesizer (Azure) emits for one pushed chunk: audio whose mark carries its text."""
    meta = {**packet["meta_info"], "type": "audio", "format": "wav", "text_synthesized": f"{packet['data']} "}
    return {"data": b"\x01\x00" * 4000, "meta_info": meta}


async def test_an_interrupted_reply_keeps_only_what_the_caller_heard():
    tm = _task_manager(_agent(SPLITS["inside_the_tag"], {}))
    tm.conversation_history.append_user(CALLER, turn_id=2)
    await _generate(tm, _history())
    tm._commit_staged_assistant_history(5)  # the first audio went out

    marks = MarkEventMetaData()
    websocket = _FakeWebSocket()
    output = DefaultOutputHandler(websocket=websocket, mark_event_meta_data=marks)
    caller = DefaultInputHandler(queues={"transcriber": asyncio.Queue()}, mark_event_meta_data=marks)
    tm.tools["input"], tm.tools["output"] = caller, output
    tm.mark_event_meta_data = marks

    for packet in _spoken_packets(tm):
        await output.handle(_as_tts_audio(packet))
    # Playback acks the first sentence's marks, then the caller cuts in.
    for mark_id in websocket.marks[:2]:
        caller.process_mark_message({"name": mark_id})
    await output.handle_interruption()
    await tm.sync_history(marks.fetch_cleared_mark_event_data().items(), time.time())

    kept = [m["content"] for m in tm.conversation_history.messages if m["role"] == "assistant"]
    assert kept == [SENTENCES[0]]
    transcript = format_messages(tm.conversation_history.messages)
    assert SENTENCES[1].strip() not in transcript and "<gentle>" not in transcript


async def test_default_output_handler_marks_carry_the_ids_barge_in_trimming_needs():
    marks = MarkEventMetaData()
    websocket = _FakeWebSocket()
    output = DefaultOutputHandler(websocket=websocket, mark_event_meta_data=marks)
    packet = {"data": "Hello.", "meta_info": {"sequence_id": 5, "turn_id": 2, "response_uid": "r2"}}

    await output.handle(_as_tts_audio(packet))

    post_mark = marks.fetch_data(websocket.marks[-1])
    assert (post_mark["turn_id"], post_mark["response_uid"]) == (2, "r2")


# --- the beat before a gentle reply ---


def _caller_stopped(ms_ago):
    im = InterruptionManager()
    im.sequence_ids = {5}
    im.utterance_end_time = time.time() * 1000 - ms_ago
    return im


def test_a_gentle_reply_waits_for_its_beat_after_the_caller_stops():
    assert _caller_stopped(400).get_audio_send_status(5, 0, lead_pause_ms=1300) == "WAIT"
    assert _caller_stopped(1400).get_audio_send_status(5, 0, lead_pause_ms=1300) == "SEND"


def test_latency_already_spent_counts_toward_the_beat():
    # Reply audio ready 1.2 s after the caller stopped: it waits 0.1 s, not another 1.3 s.
    im = _caller_stopped(1200)
    assert im.get_audio_send_status(5, 0, lead_pause_ms=1300) == "WAIT"
    im.utterance_end_time -= 100
    assert im.get_audio_send_status(5, 0, lead_pause_ms=1300) == "SEND"


@pytest.mark.parametrize("ms_ago", [0, 50, 400, 2000])
def test_an_untoned_reply_is_never_held(ms_ago):
    assert _caller_stopped(ms_ago).get_audio_send_status(5, 0) == "SEND"


# --- the voice renders the tone ---


def _azure(speed=None):
    synth = AzureSynthesizer.__new__(AzureSynthesizer)
    synth.speed = speed
    synth.language = "en-IN"
    synth.voice = "en-IN-NeerjaNeural"
    return synth


def test_azure_without_a_tone_builds_the_same_request_as_before():
    assert _azure()._build_ssml("Hello there.") is None
    assert _azure(1.2)._build_ssml("Hello <there>.") == (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-IN">'
        '<voice name="en-IN-NeerjaNeural"><prosody rate="1.2">Hello &lt;there&gt;.</prosody></voice></speak>'
    )


def test_azure_gentle_is_slower_and_softer():
    ssml = _azure()._build_ssml("I'm really sorry to hear that.", "gentle")
    assert '<mstts:express-as style="empathetic"><prosody rate="0.9">' in ssml


def test_azure_brisk_is_quicker_in_the_voices_own_style():
    ssml = _azure(1.1)._build_ssml("Two things. Quickly.", "brisk")
    assert '<prosody rate="1.232">' in ssml
    assert "express-as" not in ssml


def test_sentences_split_without_breaking_titles_or_rupee_amounts():
    assert split_sentences("Mr. Sharma, Rs. 500 is due. Pay today! Thanks?") == [
        "Mr. Sharma, Rs. 500 is due.",
        "Pay today!",
        "Thanks?",
    ]


class _Signal:
    def __init__(self):
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)

    def fire(self, event):
        for callback in self.callbacks:
            callback(event)


class _FakeSpeechSynthesizer:
    """The Azure SDK's callback shape: each request yields its audio in two pieces, then completes."""

    requests = []
    SECONDS = 1.0

    def __init__(self, speech_config=None, audio_config=None):
        self.synthesizing, self.synthesis_completed, self.synthesis_canceled = _Signal(), _Signal(), _Signal()

    def speak_ssml_async(self, request):
        self._speak(request)

    def speak_text_async(self, request):
        self._speak(request)

    def _speak(self, request):
        _FakeSpeechSynthesizer.requests.append(request)
        audio = bytes(2 * int(24000 * self.SECONDS))
        for piece in (audio[: len(audio) // 2], audio[len(audio) // 2 :]):
            self.synthesizing.fire(SimpleNamespace(result=SimpleNamespace(audio_data=piece)))
        self.synthesis_completed.fire(None)


def _live_azure():
    synth = _azure()
    synth.internal_queue = asyncio.Queue()
    synth.should_synthesize_response = lambda sequence_id: True
    synth.speech_config = None
    synth.loop = asyncio.get_running_loop()
    synth.caching = False
    synth.sample_rate = "24000"
    synth.connection_time = None
    synth.first_chunk_generated = False
    synth.synthesized_characters = 0
    synth.latency_stats = {"request_count": 0, "total_first_byte_latency": 0, "min_latency": 1e9, "max_latency": 0}
    return synth


async def _render(text, tone):
    """The packets AzureSynthesizer.generate yields for one push that ends the reply."""
    _FakeSpeechSynthesizer.requests = []
    synth = _live_azure()
    meta = {"sequence_id": 5, "turn_id": 2, "response_uid": "r2", "end_of_llm_stream": True, "type": "audio"}
    synth.internal_queue.put_nowait({"data": text, "meta_info": {**meta, **({"tone": tone} if tone else {})}})
    packets, stream = [], synth.generate()
    with patch("bolna.synthesizer.azure_synthesizer.speechsdk.SpeechSynthesizer", _FakeSpeechSynthesizer):
        while True:
            try:
                packets.append(await asyncio.wait_for(stream.__anext__(), timeout=0.3))
            except (asyncio.TimeoutError, StopAsyncIteration):
                break
    return packets


def _seconds(packet):
    return len(packet["data"]) / 2 / 24000


async def test_a_toned_reply_is_one_request_per_sentence_each_closed_by_its_pause():
    packets = await _render(SPOKEN, "gentle")

    assert len(_FakeSpeechSynthesizer.requests) == 3
    assert all("<gentle>" not in request and "empathetic" in request for request in _FakeSpeechSynthesizer.requests)
    closing = [p for p in packets if p["meta_info"]["text_synthesized"]]
    assert [p["meta_info"]["text_synthesized"] for p in closing] == [s.strip() + " " for s in SENTENCES]
    assert [round(_seconds(p), 3) for p in closing] == [0.5, 0.5, 0.02]  # the tone's pause; one frame to end on
    assert all(p["meta_info"]["closing_pause_ms"] == 0 and not any(p["data"]) for p in closing)
    assert [p["meta_info"].get("end_of_synthesizer_stream", False) for p in packets][-1] is True
    assert sum(bool(p["meta_info"].get("end_of_synthesizer_stream")) for p in packets) == 1


async def test_an_untoned_reply_is_still_one_request_with_no_added_silence():
    packets = await _render(SPOKEN, None)

    assert _FakeSpeechSynthesizer.requests == [SPOKEN]
    assert all("closing_pause_ms" not in p["meta_info"] for p in packets)
    assert round(sum(_seconds(p) for p in packets), 3) == _FakeSpeechSynthesizer.SECONDS


async def _history_after_barge_in(tone, seconds_in):
    """The reply rendered by Azure, played through the default output handler, cut off `seconds_in` after it began."""
    tm = _task_manager(_agent(SPLITS["tag_alone"], {}))
    tm.conversation_history.append_user(CALLER, turn_id=2)
    await _generate(tm, _history())
    tm._commit_staged_assistant_history(5)

    marks = MarkEventMetaData()
    output = DefaultOutputHandler(websocket=_FakeWebSocket(), mark_event_meta_data=marks)
    tm.tools["input"] = DefaultInputHandler(queues={"transcriber": asyncio.Queue()}, mark_event_meta_data=marks)
    tm.mark_event_meta_data = marks
    for packet in await _render(SPOKEN, tone):
        await output.handle(packet)
    started = min(m["sent_ts"] for m in marks.mark_event_meta_data.values() if m.get("sent_ts"))

    await output.handle_interruption()
    await tm.sync_history(marks.fetch_cleared_mark_event_data().items(), started + seconds_in)
    return [m["content"] for m in tm.conversation_history.messages if m["role"] == "assistant"]


# Each sentence is 1 s of speech, then the gentle 0.5 s pause: s1 0-1, pause 1-1.5, s2 1.5-2.5, pause 2.5-3, s3 3-4.
async def test_a_barge_in_inside_the_second_sentence_keeps_the_first():
    assert await _history_after_barge_in("gentle", 2.0) == [SENTENCES[0]]


async def test_a_barge_in_inside_a_pause_keeps_the_sentence_before_it():
    assert await _history_after_barge_in("gentle", 2.7) == [f"{SENTENCES[0]} {SENTENCES[1]}"]


async def test_a_barge_in_inside_the_first_sentence_keeps_nothing():
    # bolna credits a sentence once its speech has played; a half-heard first sentence is not kept.
    assert await _history_after_barge_in("gentle", 0.5) == []


# --- every spoken string, and the reply cache ---


def _synth_tm(tone_tags=True):
    tm = TaskManager.__new__(TaskManager)
    tm.tone_tags_enabled = tone_tags
    tm.turn_based_conversation = False
    tm.conversation_ended = False
    tm.conversation_start_init_ts = time.time() * 1000
    tm.interruption_manager = MagicMock(is_valid_sequence=MagicMock(return_value=True))
    tm.synthesizer_provider = "azuretts"
    tm.synthesizer_characters = 0
    tm.run_id = "run"
    tm.task_config = {"tools_config": {"output": {"provider": "default"}}}
    tm.tools = {"synthesizer": MagicMock(push=AsyncMock(), get_engine=MagicMock(return_value="neural"))}
    tm._TaskManager__replay_cached_reply = AsyncMock(return_value=False)
    return tm


async def _synthesize(tm, text, **meta):
    packet = {"data": text, "meta_info": {"sequence_id": 5, "is_md5_hash": False, **meta}}
    with patch("bolna.agent_manager.task_manager.convert_to_request_log"):
        await TaskManager._synthesize(tm, packet)
    return tm.tools["synthesizer"].push.call_args.args[0]


async def test_a_tag_on_a_path_that_skipped_the_parser_is_still_not_voiced():
    pushed = await _synthesize(_synth_tm(), "<gentle> Sorry about that.")
    assert pushed["data"] == "Sorry about that."


async def test_a_toned_reply_skips_the_reply_cache():
    tm = _synth_tm()
    await _synthesize(tm, "Sorry about that.", tone="gentle")
    tm._TaskManager__replay_cached_reply.assert_not_called()


async def test_an_untoned_reply_still_uses_the_reply_cache():
    tm = _synth_tm()
    await _synthesize(tm, "Your EMI is due on the 15th.")
    tm._TaskManager__replay_cached_reply.assert_awaited_once()
