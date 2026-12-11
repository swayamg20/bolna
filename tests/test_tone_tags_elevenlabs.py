"""Tone tags on ElevenLabs' multi-stream socket (turbo and flash v2.5, multilingual v2). No network.

ElevenLabs reads voice settings only from the first message of a context, and each reply gets a context of its
own, so a toned reply opens its context with the tone's speed and stability, on the message that carries its
first words. An untoned reply sends exactly what it did before, and one-shot renders and the dialogue socket
(v3, v4) take no tone.
"""

import asyncio
import base64
import json
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.protocol import State

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.helpers.tone_tags import TONES
from bolna.helpers.utils import format_messages
from bolna.input_handlers.default import DefaultInputHandler
from bolna.llms.types import LLMStreamChunk
from bolna.output_handlers.default import DefaultOutputHandler
from bolna.providers import elevenlabs_synthesizer as build_elevenlabs_synthesizer
from bolna.synthesizer import elevenlabs_synthesizer

# The agent's own settings as the socket sends them, for a synthesizer built with the defaults.
AGENT = {"stability": 0.5, "similarity_boost": 0.75, "speed": 1.0, "style": 0}

SYSTEM = "You are Asha, calling about a loan repayment."
CALLER = "I lost my job last month. I can't pay this week."
SENTENCES = [
    "I'm really sorry to hear that.",
    "There's no pressure to sort it out today.",
    "I can check whether we can move the date.",
]
SPOKEN = " ".join(SENTENCES)
# The LLM stream cut inside the tag, right after it, and word by word with the tag in pieces.
SPLITS = {
    "inside_the_tag": ["<gen", "tle> " + SENTENCES[0], SENTENCES[1], SENTENCES[2]],
    "tag_alone": ["<gentle>", SENTENCES[0], SENTENCES[1], SENTENCES[2]],
    "word_by_word": ["<", "gen", "tle>"] + SPOKEN.split(" "),
}


def _tone_table():
    # Looked up per test rather than imported, so a missing table fails the tests that need it, not the module.
    table = getattr(elevenlabs_synthesizer, "ELEVENLABS_TONES", None)
    assert table is not None, "ElevenLabs has no tone table"
    return table


def _toned(tone, speed=1.0, stability=0.5):
    """The agent's settings as `tone` moves them, for a speed and stability the tone keeps within range."""
    adjustment = _tone_table()[tone]
    return {
        "stability": round(stability + adjustment.stability_offset, 3),
        "similarity_boost": 0.75,
        "speed": round(speed * adjustment.speed_multiplier, 3),
        "style": 0,
    }


def _tone_records(synth):
    records = getattr(synth, "context_tones", None)
    assert records is not None, "the synthesizer keeps no tone per context"
    return records


class StubTaskManager:
    def is_sequence_id_in_current_ids(self, sequence_id):
        return True


class FakeWS:
    """The multi-stream socket: records every message sent, and hands the receiver the frames queued on it."""

    def __init__(self):
        self.sent = []
        self.frames = deque()
        self.state = State.OPEN

    async def send(self, data):
        self.sent.append(json.loads(data))

    async def recv(self):
        while not self.frames:
            await asyncio.sleep(0.01)
        return self.frames.popleft()


class ClosingWS(FakeWS):
    """A socket the server is closing: the next send fails the way websockets fails it."""

    def __init__(self):
        super().__init__()
        self.state = State.CLOSING

    async def send(self, data):
        self.state = State.CLOSED
        raise ConnectionClosedError(None, None)


class _FakeResponse:
    status = 200

    async def read(self):
        return b"audio"

    async def text(self):
        return ""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeSession:
    """Stands in for aiohttp.ClientSession and records every JSON body posted."""

    def __init__(self, bodies):
        self.bodies = bodies

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, headers=None, json=None):
        self.bodies.append(json)
        return _FakeResponse()


@pytest.fixture
def posted_bodies(monkeypatch):
    bodies = []
    monkeypatch.setattr(elevenlabs_synthesizer.aiohttp, "ClientSession", lambda *a, **k: _FakeSession(bodies))
    return bodies


@pytest.fixture
def fake_connect(monkeypatch):
    sockets = []

    async def connect(url, **kwargs):
        sockets.append(FakeWS())
        return sockets[-1]

    monkeypatch.setattr(elevenlabs_synthesizer.websockets, "connect", connect)
    return sockets


def _elevenlabs(model="eleven_turbo_v2_5", **kwargs):
    # The production factory, so dialogue models (v3, v4) land on the dialogue socket as they do live.
    return build_elevenlabs_synthesizer(
        voice="George",
        voice_id="voice-id",
        model=model,
        synthesizer_key="test-key",
        caching=False,
        task_manager_instance=StubTaskManager(),
        **kwargs,
    )


async def _push(synth, text, sequence_id=1, tone=None, end=False):
    """One push as TaskManager makes it: every push of a toned reply carries the tone."""
    meta_info = {"sequence_id": sequence_id, "turn_id": sequence_id}
    if tone is not None:
        meta_info["tone"] = tone
    if end:
        meta_info["end_of_llm_stream"] = True
    await synth.push({"data": text, "meta_info": meta_info})
    await synth.sender_task  # the fake socket never blocks, so this is the push's whole send


async def _reply(synth, chunks, sequence_id=1, tone=None):
    for chunk in chunks:
        await _push(synth, chunk, sequence_id, tone)
    await _push(synth, "", sequence_id, tone, end=True)


def _opening(ws, context_id):
    """A context's first message, the only one ElevenLabs reads its voice settings from."""
    return next(m for m in ws.sent if m.get("context_id") == context_id)


def _frames(context_id, spoken, size):
    """ElevenLabs speaking `spoken`: one audio frame per `size` characters, its alignment naming them."""
    audio = base64.b64encode(bytes(4800)).decode()  # 0.1 s of 24 kHz PCM
    return [
        json.dumps({"audio": audio, "alignment": {"chars": list(spoken[i : i + size])}, "contextId": context_id})
        for i in range(0, len(spoken), size)
    ]


# --- the tone on the wire ---


@pytest.mark.parametrize("tone", ["gentle", "brisk"])
async def test_a_toned_reply_opens_its_context_in_the_tones_voice(tone):
    synth = _elevenlabs(temperature=0.45, speed=0.95)
    synth.websocket = FakeWS()

    await _reply(synth, [SENTENCES[0], SENTENCES[1]], tone=tone)

    context = synth.current_turn_context_id
    assert _opening(synth.websocket, context) == {
        "text": f"{SENTENCES[0]} ",
        "context_id": context,
        "flush": True,
        "voice_settings": _toned(tone, speed=0.95, stability=0.45),
    }


async def test_the_next_untoned_reply_opens_in_the_agents_own_voice_again():
    synth = _elevenlabs(temperature=0.45, speed=0.95)
    synth.websocket = FakeWS()

    contexts = []
    for sequence_id, tone in enumerate(["gentle", "brisk", None], start=1):
        await _reply(synth, ["Let me check that for you."], sequence_id, tone)
        contexts.append(synth.current_turn_context_id)

    assert [_opening(synth.websocket, context)["voice_settings"] for context in contexts] == [
        _toned("gentle", speed=0.95, stability=0.45),
        _toned("brisk", speed=0.95, stability=0.45),
        {"stability": 0.45, "similarity_boost": 0.75, "speed": 0.95, "style": 0},
    ]


@pytest.mark.parametrize("tone", [None, "whisper"], ids=["no_tone", "unknown_tone"])
async def test_an_untoned_reply_sends_exactly_what_it_did_before(tone):
    synth = _elevenlabs(temperature=0.3, similarity_boost=0.2, speed=0.92, style=0.4)
    synth.websocket = FakeWS()
    settings = {"stability": 0.3, "similarity_boost": 0.2, "speed": 0.92, "style": 0.4}

    await _reply(synth, ["Hello there. How are you?"], sequence_id=1, tone=tone)
    first = synth.current_turn_context_id
    await _reply(synth, ["Anything else?"], sequence_id=2, tone=tone)
    second = synth.current_turn_context_id

    assert synth.websocket.sent == [
        {"text": "Hello there. ", "context_id": first, "flush": True, "voice_settings": settings},
        {"text": "How are you? ", "context_id": first, "flush": True},
        {"text": "", "context_id": first, "flush": True},
        {"context_id": first, "close_context": True},
        {"text": "Anything else? ", "context_id": second, "flush": True, "voice_settings": settings},
        {"text": "", "context_id": second, "flush": True},
        {"context_id": second, "close_context": True},
    ]


async def _sent_after_each_push(tone, chunks):
    synth = _elevenlabs()
    synth.websocket = FakeWS()
    after = []
    for chunk in chunks:
        await _push(synth, chunk, tone=tone)
        after.append(list(synth.websocket.sent))
    await _push(synth, "", tone=tone, end=True)
    after.append(list(synth.websocket.sent))
    return after


def _text_only(messages):
    return [{k: v for k, v in m.items() if k not in ("context_id", "voice_settings")} for m in messages]


async def test_the_tone_rides_on_the_first_words_and_adds_no_message():
    chunks = ["I'm really sorry", "to hear that. There's no", "pressure to sort it out today."]
    toned = await _sent_after_each_push("gentle", chunks)
    untoned = await _sent_after_each_push(None, chunks)

    # The same words leave after the same pushes: the tone holds nothing back and sends nothing of its own.
    assert [_text_only(sent) for sent in toned] == [_text_only(sent) for sent in untoned]
    sent = toned[-1]
    assert sent[0]["text"] == f"{SENTENCES[0]} " and sent[0]["voice_settings"] == _toned("gentle")
    assert [m for m in sent if "voice_settings" in m] == [sent[0]]


async def test_a_reconnect_mid_reply_opens_the_context_again_in_its_tone(fake_connect):
    synth = _elevenlabs()
    synth.websocket = FakeWS()
    await _push(synth, f"{SENTENCES[0]} There's no", tone="gentle")
    context = synth.context_id
    assert _opening(synth.websocket, context)["voice_settings"] == _toned("gentle")

    # The socket dropped mid-reply; monitor_connection dials a new one and the reply carries on there.
    synth.websocket = await synth.establish_connection()
    await _push(synth, "pressure to sort it out today.", tone="gentle")
    await _push(synth, "", tone="gentle", end=True)

    opening, reopened, *rest = synth.websocket.sent
    assert opening["voice_settings"] == AGENT  # the socket's own opening message is untouched
    assert reopened == {
        "text": f"{SENTENCES[1]} ",
        "context_id": context,
        "flush": True,
        "voice_settings": _toned("gentle"),
    }
    assert rest == [{"text": "", "context_id": context, "flush": True}, {"context_id": context, "close_context": True}]


# --- the settings a tone gives ---


@pytest.mark.parametrize("tone", [None, "whisper"], ids=["no_tone", "unknown_tone"])
def test_without_a_known_tone_the_settings_are_the_agents_own(tone):
    synth = _elevenlabs(temperature=0.3, similarity_boost=0.2, speed=0.92, style=0.4)
    assert list(synth._voice_settings(tone).items()) == [
        ("stability", 0.3),
        ("similarity_boost", 0.2),
        ("speed", 0.92),
        ("style", 0.4),
    ]


@pytest.mark.parametrize(("speed", "tone", "expected"), [(1.1, "brisk", 1.2), (0.75, "gentle", 0.7)])
def test_a_tone_never_takes_the_speed_out_of_elevenlabs_range(speed, tone, expected):
    assert _elevenlabs(speed=speed)._voice_settings(tone)["speed"] == expected


@pytest.mark.parametrize("stability", [0.0, 0.05, 0.5, 0.95, 1.0])
@pytest.mark.parametrize("tone", sorted(TONES))
def test_a_tone_keeps_stability_between_0_and_1(tone, stability):
    assert 0.0 <= _elevenlabs(temperature=stability)._voice_settings(tone)["stability"] <= 1.0


def test_a_tone_on_a_voice_already_at_the_edge_stays_at_the_edge():
    assert _elevenlabs(temperature=1.0)._voice_settings("brisk")["stability"] == 1.0
    assert _elevenlabs(temperature=0.0)._voice_settings("gentle")["stability"] == 0.0
    assert _elevenlabs(speed=1.2)._voice_settings("brisk")["speed"] == 1.2
    assert _elevenlabs(speed=0.7)._voice_settings("gentle")["speed"] == 0.7


def test_a_voice_without_its_own_speed_or_stability_starts_from_elevenlabs_defaults():
    synth = _elevenlabs(temperature=None, speed=None)
    assert synth._voice_settings("gentle") == _toned("gentle", speed=1.0, stability=0.5)


def test_elevenlabs_has_settings_for_exactly_the_tones_a_reply_can_carry():
    assert set(_tone_table()) == set(TONES)


def test_each_tone_moves_elevenlabs_speed_the_way_the_tone_moves_its_rate():
    for tone, profile in TONES.items():
        multiplier = _tone_table()[tone].speed_multiplier
        assert (multiplier < 1, multiplier > 1) == (profile.rate < 1, profile.rate > 1), tone


# --- the tone kept per context ---


async def test_a_barge_in_forgets_the_interrupted_replys_tone():
    synth = _elevenlabs()
    synth.websocket = FakeWS()
    await _push(synth, f"{SENTENCES[0]} There's no", tone="gentle")
    assert _tone_records(synth) == {synth.context_id: "gentle"}

    await synth.handle_interruption()

    assert _tone_records(synth) == {}
    await _reply(synth, ["Sure, go ahead."], sequence_id=2)
    assert _opening(synth.websocket, synth.current_turn_context_id)["voice_settings"] == AGENT


async def test_the_next_reply_opens_in_its_own_voice_while_the_last_ones_audio_still_arrives():
    synth = _elevenlabs()
    synth.websocket = FakeWS()
    await _reply(synth, [SENTENCES[0]], sequence_id=1, tone="gentle")
    synth.websocket.frames.extend(_frames(synth.current_turn_context_id, f"{SENTENCES[0]} ", 15))

    await synth.push({"data": "Your EMI is due on the 15th.", "meta_info": {"sequence_id": 2, "turn_id": 2}})
    stream = synth._generate_ws_loop()
    # The gentle reply's audio is read between the push and its send, moving self.meta_info back to that reply.
    await anext(stream)
    await synth.sender_task
    await stream.aclose()

    assert _opening(synth.websocket, synth.context_id)["voice_settings"] == AGENT


async def test_tone_records_do_not_pile_up_over_a_long_call():
    synth = _elevenlabs()
    for n in range(27):
        tone = [None, "gentle", "brisk"][n % 3]
        synth.websocket = FakeWS()
        await _push(synth, "Let me check that for you. One", sequence_id=n, tone=tone)
        assert _tone_records(synth).get(synth.context_id) == tone

        ending = (n // 3) % 3
        if ending == 0:  # spoken to the end
            await _push(synth, "moment, please.", sequence_id=n, tone=tone, end=True)
        elif ending == 1:  # the caller cut in
            await synth.handle_interruption()
        else:  # the socket closed under the reply's last send
            synth.websocket = ClosingWS()
            await _push(synth, "", sequence_id=n, tone=tone, end=True)
        assert _tone_records(synth) == {}, f"reply {n}"


# --- one-shot renders and the dialogue socket take no tone ---


async def test_a_one_shot_render_keeps_the_agents_settings_while_a_toned_reply_plays(posted_bodies):
    synth = _elevenlabs()
    synth.websocket = FakeWS()
    await _push(synth, SENTENCES[0], tone="gentle")

    await synth.synthesize("Welcome to Bolna")

    assert posted_bodies[0]["voice_settings"] == {**AGENT, "optimize_streaming_latency": 3}


@pytest.mark.parametrize("model", ["eleven_v3_conversational", "eleven_v4_turbo"])
async def test_the_dialogue_socket_sends_a_toned_reply_as_it_sends_any_other(fake_connect, model):
    sent = {}
    for tone in ("gentle", None):
        synth = _elevenlabs(model)
        synth.websocket = await synth.establish_connection()
        await _reply(synth, [SENTENCES[0]], tone=tone)
        sent[tone] = synth.websocket.sent

    assert sent["gentle"] == sent[None]
    assert sent["gentle"][0] == {"voices": ["voice-id"], "voice_settings": {"stability": 0.5}}


# --- through TaskManager, from the LLM stream to the socket and back ---


def _agent(chunks):
    async def generate(messages, synthesize=True, meta_info=None, **kwargs):
        for chunk in chunks:
            yield LLMStreamChunk(data=chunk, end_of_stream=False)
        yield LLMStreamChunk(data="", end_of_stream=True)

    return MagicMock(generate=generate)


def _task_manager(chunks, synth, tone_tags=True):
    """A TaskManager whose replies go through the real _synthesize to `synth`."""
    tm = TaskManager.__new__(TaskManager)
    tm.tone_tags_enabled = tone_tags
    tm.task_id = 0
    tm.tools = {"input": MagicMock(), "llm_agent": _agent(chunks), "synthesizer": synth}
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
    # What _synthesize reads on its way to the synthesizer.
    tm.conversation_start_init_ts = time.time() * 1000
    tm.interruption_manager = MagicMock(is_valid_sequence=MagicMock(return_value=True))
    tm.synthesizer_provider = "elevenlabs"
    tm.synthesizer_characters = 0
    tm._TaskManager__replay_cached_reply = AsyncMock(return_value=False)
    return tm


def _history():
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": CALLER}]


async def _generate(tm):
    """One reply from the LLM stream, every push sent on the synthesizer's socket."""
    meta_info = {"llm_start_time": time.time(), "sequence_id": 5, "turn_id": 2, "response_uid": "r2"}
    with patch("bolna.agent_manager.task_manager.convert_to_request_log"):
        await TaskManager._TaskManager__do_llm_generation_impl(tm, _history(), meta_info, "synthesizer")
        await asyncio.gather(*tm.synthesizer_tasks)
    await tm.tools["synthesizer"].sender_task  # the last push's send; the fake socket never blocks


@pytest.mark.parametrize("chunks", SPLITS.values(), ids=SPLITS.keys())
async def test_a_tag_split_across_chunks_reaches_elevenlabs_as_its_tone_and_never_as_text(chunks):
    synth = _elevenlabs()
    synth.websocket = FakeWS()
    await _generate(_task_manager(chunks, synth))

    sent = synth.websocket.sent
    texts = [m["text"] for m in sent if "text" in m]
    assert not any("<" in text or "gentle" in text for text in texts)
    assert " ".join("".join(texts).split()) == SPOKEN
    assert sent[0] == {
        "text": f"{SENTENCES[0]} ",
        "context_id": synth.current_turn_context_id,
        "flush": True,
        "voice_settings": _toned("gentle"),
    }
    assert [m for m in sent if "voice_settings" in m] == [sent[0]]


@pytest.mark.parametrize("tone_tags", [False, True], ids=["flag_off", "flag_on"])
async def test_an_untagged_reply_reaches_elevenlabs_exactly_as_before(tone_tags):
    synth = _elevenlabs()
    synth.websocket = FakeWS()
    chunks = ["Your EMI of ₹8,500 is due", " on the 15th. Would you like", " to pay by UPI?"]
    await _generate(_task_manager(chunks, synth, tone_tags=tone_tags))

    context = synth.current_turn_context_id
    opening = "Your EMI of ₹8,500 is due on the 15th. "
    assert synth.websocket.sent == [
        {"text": opening, "context_id": context, "flush": True, "voice_settings": AGENT},
        {"text": "Would you like to pay by UPI? ", "context_id": context, "flush": True},
        {"text": "", "context_id": context, "flush": True},
        {"context_id": context, "close_context": True},
    ]


class _FakeWebSocket:
    """The browser end of a web call: records the name of every mark sent to it."""

    def __init__(self):
        self.marks = []

    async def send_text(self, text):
        self.marks.append(json.loads(text)["name"])

    async def send_json(self, payload):
        pass


async def _packets(synth, count):
    """The first `count` packets of the real synthesizer loop, as TaskManager's listener receives them."""
    stream = synth._generate_ws_loop()
    try:
        return [await asyncio.wait_for(anext(stream), 1) for _ in range(count)]
    finally:
        await stream.aclose()


async def test_a_barge_in_on_a_web_call_keeps_only_the_words_the_caller_heard():
    synth = _elevenlabs(use_mulaw=False, sampling_rate="24000")  # a web call plays 24 kHz PCM
    synth.websocket = FakeWS()
    tm = _task_manager(SPLITS["inside_the_tag"], synth)
    tm.conversation_history.append_user(CALLER, turn_id=2)
    await _generate(tm)
    tm._commit_staged_assistant_history(5)  # the first audio went out
    context = synth.current_turn_context_id
    assert _opening(synth.websocket, context)["voice_settings"] == _toned("gentle")

    # ElevenLabs speaks what it was sent, 15 characters a frame, so frames end mid-word.
    spoken = "".join(m["text"] for m in synth.websocket.sent if m.get("text"))
    synth.websocket.frames.extend(_frames(context, spoken, 15))
    packets = await _packets(synth, len(synth.websocket.frames))
    assert all(p["meta_info"]["tone"] == "gentle" for p in packets)  # what the lead pause reads

    marks = MarkEventMetaData()
    websocket = _FakeWebSocket()
    output = DefaultOutputHandler(websocket=websocket, mark_event_meta_data=marks)
    caller = DefaultInputHandler(queues={"transcriber": asyncio.Queue()}, mark_event_meta_data=marks)
    tm.tools["input"], tm.tools["output"] = caller, output
    tm.mark_event_meta_data = marks
    for packet in packets:
        await output.handle(packet)

    # Playback acks three frames, "I'm really sorr", "y to hear that." and " There's no pre", then the caller
    # cuts in. Each frame went out as a pre-mark and its own mark.
    for mark_id in websocket.marks[:6]:
        caller.process_mark_message({"name": mark_id})
    await output.handle_interruption()
    synth.abandon_open_turn()
    await synth.handle_interruption()
    await tm.sync_history(marks.fetch_cleared_mark_event_data().items(), time.time())

    kept = [m["content"] for m in tm.conversation_history.messages if m["role"] == "assistant"]
    assert kept == ["I'm really sorry to hear that. There's no"]
    transcript = format_messages(tm.conversation_history.messages)
    assert "pressure" not in transcript and "<" not in transcript and "gentle" not in transcript
    assert _tone_records(synth) == {}
