"""A live call through bolna's real call pipeline: you speak into the mic and hear the agent in your headphones.

    your mic (16 kHz PCM) -> DefaultInputHandler -> Azure STT -> gpt-oss-120b (Azure)
    -> Azure TTS or ElevenLabs (--tts) -> DefaultOutputHandler -> your headphones

This script is the browser client of a web call: it streams the mic, plays the agent's audio, echoes
each mark once the audio before it has been heard, and drops unplayed audio on "clear" (a barge-in).
The TaskManager, handlers, transcriber, LLM and synthesizer are bolna's own, built the way
AssistantManager.run builds them. Both sides of the call are recorded to one WAV.

    PYTHONPATH=. .venv/bin/python -W ignore demo/live_call.py hardship --tone-tags off --tts azure       # before
    PYTHONPATH=. .venv/bin/python -W ignore demo/live_call.py hardship --tone-tags on --tts azure        # after
    PYTHONPATH=. .venv/bin/python -W ignore demo/live_call.py hardship --tone-tags on --tts elevenlabs   # after

--tts defaults to azure. Each voice's runs go to demo/audio/<tts>/ and demo/runs/<tts>/.
Wear headphones: from a speaker the agent's voice reaches the mic and it interrupts itself.
Press Enter to hang up. Needs AZURE_SPEECH_KEY, AZURE_SPEECH_REGION, AZURE_OPENAI_API_KEY and
AZURE_OPENAI_ENDPOINT in .env, and ELEVENLABS_API_KEY for --tts elevenlabs (ELEVENLABS_VOICE_ID, if set,
replaces Sarah).
"""

import argparse
import asyncio
import base64
import collections
import inspect
import json
import logging
import os
import sys
import termios
import threading
import time
import uuid
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from scipy.signal import resample_poly

load_dotenv()
# The streaming agent always builds an OpenAI client for its hang-up check, which this call leaves off
# (hangup_after_LLMCall defaults to False); it needs a key to construct, never one to call. tests/conftest.py does the same.
os.environ.setdefault("OPENAI_API_KEY", "unused-hangup-check-is-off")

from bolna.agent_manager.task_manager import TaskManager  # noqa: E402
from bolna.constants import AUDIO_STREAM_END_SENTINELS  # noqa: E402
from bolna.llms.types import LLMStreamChunk  # noqa: E402
from bolna.models import Task  # noqa: E402
from bolna.synthesizer.synthesizer_pool import SynthesizerPool  # noqa: E402

HERE = Path(__file__).parent
MIC_RATE, AGENT_RATE = 16000, 24000  # a web call's caller audio (transcriber "web_based_call") and its TTS rate
MIC_BLOCK_S = 0.1
VOICE_RMS = 500  # a mic block louder than this counts as you speaking; used only for the reply-gap figure

PROMPT = """You are Asha, a friendly collections agent from Kredit Bank, on a phone call with Rahul about his personal loan.
His EMI of ₹8,500 is due on the 15th. You can take the payment by UPI, or check whether the due date can be moved.
Keep each reply to one or two short sentences.
If Rahul shares a hardship, acknowledge it kindly, do not ask for the payment in that reply, and offer to check whether the date can be moved.
If Rahul is in a hurry, answer in one short sentence."""
WELCOME = "Hello Rahul, this is Asha from Kredit Bank. I'm calling about your loan EMI. Is this a good time to talk?"

# What to say, shown before the call. Say it the same way in the before and the after run.
SCENARIOS = {
    "hardship": ["Yes, tell me.", "I lost my job last month. I can't pay this week."],
    "driving": ["I'm driving, make it quick.", "Answer her question, for example: UPI is fine, send it."],
    "interrupted": [
        "Yes, tell me.",
        "I lost my job last month. I can't pay this week.",
        "Cut in after her first sentence: Can you move it to the twenty-second?",
    ],
}

# The voice that speaks each reply (--tts). The transcriber and the LLM are the same for both.
VOICES = {
    "azure": {"provider": "azuretts", "provider_config": {"voice": "Neerja", "model": "Neural", "language": "en-IN"}},
    # Sarah is a premade voice, so any ElevenLabs account has it. No sampling_rate: bolna sets the rate, and on a
    # web call it asks ElevenLabs for pcm_24000, the AGENT_RATE the headphones play.
    "elevenlabs": {
        "provider": "elevenlabs",
        "provider_config": {
            "voice": "Sarah",
            "voice_id": os.environ.get("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL"),
            "model": "eleven_flash_v2_5",
        },
    },
}


class Headset:
    """Your mic and headphones, standing in for the browser: the websocket DefaultOutputHandler writes to,
    and the input_queue DefaultInputHandler reads."""

    def __init__(self, loop):
        self.loop = loop
        self.input_queue = asyncio.Queue()
        self._pending = collections.deque()  # ("audio", int16 samples) and ("mark", name), in arrival order
        self._offset = 0  # samples of the first pending audio already played
        self._carry = b""  # the first byte of a sample the last audio chunk cut in two
        self._lock = threading.Lock()  # the speaker callback runs on PortAudio's thread
        self.mic_blocks, self.played_blocks = [], []
        self.mic_started_at = self.speaker_started_at = None
        self._last_voice_at = None
        self._spoke = False  # you spoke since the agent's audio last started
        self._was_playing = False
        self.reply_gaps = []  # seconds from your last word to the agent's first sound, per reply
        self._mic = sd.InputStream(
            samplerate=MIC_RATE,
            channels=1,
            dtype="int16",
            blocksize=int(MIC_RATE * MIC_BLOCK_S),
            callback=self._heard,
        )
        self._speaker = sd.OutputStream(
            samplerate=AGENT_RATE, channels=1, dtype="int16", latency="low", callback=self._play
        )

    def start(self):
        self._speaker.start()
        self._mic.start()

    def stop(self):
        for stream in (self._mic, self._speaker):
            if not stream.closed:
                stream.stop()
                stream.close()

    # --- the websocket: what DefaultOutputHandler sends ---

    async def send_json(self, payload):
        if payload.get("type") == "audio":
            audio = base64.b64decode(payload["data"])
            if audio in AUDIO_STREAM_END_SENTINELS:
                # bolna's end-of-reply marker, not sound. Carried, it would shift every later sample by a byte;
                # and the next reply starts on a whole sample, so no byte carries over to it.
                self._carry = b""
                return
            # A chunk can end mid-sample; its last byte joins the next chunk, which holds the rest of that sample.
            audio = self._carry + audio
            whole = len(audio) - len(audio) % 2
            self._carry = audio[whole:]
            samples = np.frombuffer(audio[:whole], dtype=np.int16)
            with self._lock:
                self._pending.append(("audio", samples))
        elif payload.get("type") == "clear":  # barge-in: drop everything not yet played
            with self._lock:
                self._pending.clear()
                self._offset = 0
            self._carry = b""

    async def send_text(self, text):
        message = json.loads(text)
        if message.get("type") == "mark":
            with self._lock:
                self._pending.append(("mark", message["name"]))

    async def close(self):
        pass

    # --- PortAudio callbacks: the audio clock, so both recordings are gap-free by construction ---

    def _heard(self, indata, frames, time_info, status):
        now = time.monotonic()
        if self.mic_started_at is None:  # this block's first sample was captured a block plus the input latency ago
            self.mic_started_at = now - frames / MIC_RATE - self._mic.latency
        block = indata[:, 0].copy()
        self.mic_blocks.append(block)
        if np.sqrt(np.mean(block.astype(np.float64) ** 2)) > VOICE_RMS:
            self._last_voice_at, self._spoke = now, True
        packet = {"type": "audio", "data": base64.b64encode(block.tobytes()).decode()}
        self.loop.call_soon_threadsafe(self.input_queue.put_nowait, packet)

    def _play(self, outdata, frames, time_info, status):
        out = outdata[:, 0]
        now = time.monotonic()
        if self.speaker_started_at is None:
            self.speaker_started_at = now + self._speaker.latency
        filled = 0
        with self._lock:
            while self._pending and filled < frames:
                kind, item = self._pending[0]
                if kind == "mark":
                    self._pending.popleft()
                    # Echo it when the audio before it reaches your ears, as the browser client does.
                    heard_in = self._speaker.latency + filled / AGENT_RATE
                    self.loop.call_soon_threadsafe(self._echo_mark, item, heard_in)
                    continue
                n = min(frames - filled, len(item) - self._offset)
                out[filled : filled + n] = item[self._offset : self._offset + n]
                filled += n
                self._offset += n
                if self._offset == len(item):
                    self._pending.popleft()
                    self._offset = 0
        out[filled:] = 0
        self.played_blocks.append(out.copy())
        if filled and not self._was_playing and self._spoke and self._last_voice_at is not None:
            self.reply_gaps.append(round(now + self._speaker.latency - self._last_voice_at, 2))
            self._spoke = False
        self._was_playing = bool(filled)

    def _echo_mark(self, name, delay):
        self.loop.call_later(delay, self.input_queue.put_nowait, {"type": "mark", "name": name})

    # --- the recording ---

    def save(self, path):
        """Mix both sides on one 24 kHz track, each placed at the moment its stream started."""
        tracks = []
        if self.mic_blocks:
            mic = np.concatenate(self.mic_blocks).astype(np.float64)
            tracks.append((resample_poly(mic, 3, 2), self.mic_started_at))  # 16 -> 24 kHz
        if self.played_blocks:
            tracks.append((np.concatenate(self.played_blocks).astype(np.float64), self.speaker_started_at))
        t0 = min(started for _, started in tracks)
        placed = [(audio, int((started - t0) * AGENT_RATE)) for audio, started in tracks]
        mix = np.zeros(max(start + len(audio) for audio, start in placed))
        for audio, start in placed:
            mix[start : start + len(audio)] += audio
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(AGENT_RATE)
            out.writeframes(np.clip(mix, -32768, 32767).astype(np.int16).tobytes())


def agent_config(tone_tags, tts):
    """Validated through bolna's Task model, as the server does before it stores an agent, so defaults are filled."""
    return Task(
        **{
            "task_type": "conversation",
            "tools_config": {
                "llm_agent": {
                    "agent_type": "simple_llm_agent",
                    "agent_flow_type": "streaming",
                    "llm_config": {"provider": "azure", "model": "gpt-oss-120b", "max_tokens": 300, "temperature": 0.2},
                },
                # One text buffer for both voices, so the LLM's text reaches either in the same pieces.
                "synthesizer": {**VOICES[tts], "stream": True, "audio_format": "wav", "buffer_size": 150},
                "transcriber": {"provider": "azure", "language": "en-IN", "stream": True, "encoding": "linear16"},
                "input": {"provider": "default", "format": "wav"},
                "output": {"provider": "default", "format": "wav"},
            },
            "toolchain": {"execution": "parallel", "pipelines": [["transcriber", "llm", "synthesizer"]]},
            # call_terminate: bolna caps a web call at 90 s by default, too short to talk at a human pace.
            "task_config": {
                "tone_tags": tone_tags,
                "check_if_user_online": False,
                "hangup_after_silence": 120,
                "call_terminate": 600,
            },
        }
    ).model_dump()


def record_turns(tm, log, tts):
    """Tee what the LLM wrote (tags included) and what each TTS request carried, without changing either."""
    agent = tm.tools["llm_agent"]
    generate = agent.generate

    async def tee(history, *args, **kwargs):
        since_reply = []  # everything you said since the agent's last reply; STT may split it into several messages
        for message in reversed(history):
            if message.get("role") != "user":
                break
            since_reply.insert(0, str(message.get("content")))
        if since_reply:
            print(f"  you (as transcribed): {' '.join(since_reply)}")
        raw = []
        log["llm_wrote"].append(raw)
        async for message in generate(history, *args, **kwargs):
            if isinstance(message, LLMStreamChunk) and isinstance(message.data, str):
                raw.append(message.data)
            yield message
        # bolna splits a reply at a space and drops it, then joins the chunks with one, as here.
        print(f"  agent (LLM wrote):    {' '.join(raw)}")

    agent.generate = tee

    tool = tm.tools["synthesizer"]
    # bolna holds its synthesizers in a pool when the agent has fallbacks or more than one language.
    for synth in tool.synthesizers.values() if isinstance(tool, SynthesizerPool) else [tool]:
        if tts == "azure":
            record_azure(synth, log)
        else:
            record_elevenlabs(synth, log)


def record_azure(synth, log):
    """The SSML of each Azure request, where a tone becomes a speaking style and a rate."""
    build_ssml = synth._build_ssml

    def recorded(text, tone=None):
        ssml = build_ssml(text, tone)
        log["voice_sent"].append({"text": text, "tone": tone, "ssml": ssml})
        return ssml

    synth._build_ssml = recorded


def record_elevenlabs(synth, log):
    """Each push's text, with the tone and voice settings its reply's ElevenLabs context opens with.

    Never the socket's messages: the first one on each socket carries the API key."""
    sender = synth.sender
    # Without tone support, _voice_settings() takes no argument.
    takes_tone = bool(inspect.signature(synth._voice_settings).parameters)

    async def recorded(text, sequence_id, end_of_llm_stream=False):
        # Read before sending: the sender drops a context's tone when it closes the context.
        tone = getattr(synth, "context_tones", {}).get(getattr(synth, "context_id", None))
        settings = synth._voice_settings(tone) if takes_tone else synth._voice_settings()
        log["voice_sent"].append({"text": text, "tone": tone, "voice_settings": settings})
        return await sender(text, sequence_id, end_of_llm_stream)

    synth.sender = recorded


def wait_for_enter():
    """Block until you press Enter. Anything typed or pasted before the call started is dropped first:
    otherwise the next line of a multi-line paste reads as Enter and hangs up at once."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return sys.stdin.readline()


def enter_pressed(loop):
    """A future set when you press Enter, read on a daemon thread so that a call bolna ends exits without it."""
    future = loop.create_future()

    def read():
        line = wait_for_enter()
        try:
            loop.call_soon_threadsafe(lambda: future.done() or future.set_result(line))
        except RuntimeError:  # the call already ended and the loop is closed
            pass

    threading.Thread(target=read, daemon=True).start()
    return future


def copy_history(tm, log):
    if tm.conversation_history is not None:
        log["history"] = [
            {"role": m["role"], "content": m["content"]}
            for m in tm.conversation_history.messages
            if m["role"] != "system"
        ]


async def keep_history(tm, log):
    """Copy the history every half second: when bolna ends the call itself, teardown releases it."""
    while True:
        copy_history(tm, log)
        await asyncio.sleep(0.5)


async def warn_if_mic_silent(headset):
    await asyncio.sleep(3)
    if headset.mic_blocks and not any(block.any() for block in headset.mic_blocks):
        print(
            "  !! the mic is sending pure silence: allow your terminal app in System Settings > "
            "Privacy & Security > Microphone, then restart it"
        )


async def run(scenario, tone_tags, tts, name):
    loop = asyncio.get_running_loop()
    headset = Headset(loop)
    voice = VOICES[tts]
    log = {
        "scenario": scenario,
        "tone_tags": tone_tags,
        "tts": {"provider": voice["provider"], "model": voice["provider_config"]["model"]},
        "llm_wrote": [],
        "voice_sent": [],
    }

    mic, speaker = sd.query_devices(kind="input")["name"], sd.query_devices(kind="output")["name"]
    print(f"  mic: {mic}\n  out: {speaker}")
    if "speaker" in speaker.lower():
        print("  !! playing through speakers: put on headphones, or the agent will hear itself")
    print(f"\n  Say, after she asks (tone tags {'on' if tone_tags else 'off'}, {tts} voice):")
    for i, line in enumerate(SCENARIOS[scenario], 1):
        print(f"    {i}. {line}")

    tm = TaskManager(
        "asha",
        0,
        agent_config(tone_tags, tts),
        headset,
        assistant_id="demo",
        run_id=str(uuid.uuid4()),
        input_queue=headset.input_queue,
        context_data={"recipient_data": {}},
        is_web_based_call=True,  # the default handlers' own call type: the browser client
        agent_welcome_message=WELCOME,
    )
    await tm.load_prompt("asha", 0, local=True, prompt_responses={"task_1": {"system_prompt": PROMPT}})
    record_turns(tm, log, tts)

    headset.start()
    mic_check = asyncio.create_task(warn_if_mic_silent(headset))
    call = asyncio.create_task(tm.run())
    headset.input_queue.put_nowait(
        {"type": "init", "meta_data": {"context_data": {}}}
    )  # as the browser does on connect
    print(f"\n  On the line. Press Enter to hang up.\n  agent (welcome):      {WELCOME}")
    history_copy = asyncio.create_task(keep_history(tm, log))
    try:
        hang_up = enter_pressed(loop)
        await asyncio.wait({call, hang_up}, return_when=asyncio.FIRST_COMPLETED)
        if call.done():
            # bolna hung up (its log says why); history is the last copy keep_history took.
            print("  bolna ended the call (see the log for why).")
            output = call.result()
        else:
            copy_history(tm, log)  # history as you hung up; teardown releases it once run() returns
            headset.stop()
            tm.tools["input"]._end_input_stream("default")  # you hang up: the same path a closed websocket takes
            try:
                output = await asyncio.wait_for(call, timeout=20)
            except asyncio.TimeoutError:
                print("  (call did not finish in 20 s; reading history directly)")
                output = {"messages": TaskManager._prepare_precise_transcript_messages(tm.history)}
    finally:
        mic_check.cancel()
        history_copy.cancel()
        headset.stop()  # before the loop closes: the mic callback posts to it

    log["transcript"] = [
        {"role": m.get("role"), "content": m.get("content")}
        for m in output.get("messages", [])
        if m.get("role") != "system"
    ]
    log["seconds_from_your_last_word_to_agent_audio"] = headset.reply_gaps

    if not log["llm_wrote"]:  # keep the last good recording rather than overwrite it with a welcome
        print("  Hung up before she replied to you, so nothing was saved.")
        return
    (HERE / "audio" / tts).mkdir(parents=True, exist_ok=True)
    headset.save(HERE / "audio" / tts / f"{name}.wav")
    (HERE / "runs" / tts / f"{name}.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
    print(f"  your last word -> agent audio (s, approx): {headset.reply_gaps}")
    print(f"  wrote demo/audio/{tts}/{name}.wav, demo/runs/{tts}/{name}.json and demo/runs/{tts}/{name}.log")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--tone-tags", choices=["on", "off"], required=True)
    parser.add_argument("--tts", choices=VOICES, default="azure")
    args = parser.parse_args()
    if args.tts == "elevenlabs" and not os.environ.get("ELEVENLABS_API_KEY"):
        sys.exit("ELEVENLABS_API_KEY is not set: add it to .env to use --tts elevenlabs.")
    name = f"{args.scenario}_{'after' if args.tone_tags == 'on' else 'before'}"
    # bolna logs to the console by default; send it to a file so the console shows only the conversation.
    (HERE / "runs" / args.tts).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        force=True,
        level=logging.INFO,
        filename=HERE / "runs" / args.tts / f"{name}.log",
        filemode="w",
        format="%(asctime)s.%(msecs)03d %(levelname)s {%(module)s} [%(funcName)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    asyncio.run(run(args.scenario, args.tone_tags == "on", args.tts, name))


if __name__ == "__main__":
    main()
