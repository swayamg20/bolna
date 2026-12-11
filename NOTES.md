# Tone tags for more natural Bolna calls

Thank you for taking the time to look at this. Here is a short summary of what I built, what I tried along the way,
and where I think it still falls short.

**Where to look**
- Audio: `demo/audio/elevenlabs/` and `demo/audio/azure/`. Each has before and after clips of both moments, plus
  `interrupted_after.wav`. Every clip is one live call through bolna's web-call pipeline (Azure STT, gpt-oss-120b, then
  ElevenLabs `eleven_flash_v2_5` or Azure TTS), with me playing the caller through `demo/live_call.py`.
- The interrupted turn written out as text: `demo/INTERRUPTED_TURN.md`.
- Tests: `.venv/bin/python -m pytest tests/test_tone_tags.py tests/test_tone_tags_pipeline.py tests/test_tone_tags_elevenlabs.py`

## The two moments I picked

The first is a caller on a loan reminder saying "I lost my job last month. I can't pay this week." I felt this is
where the wrong delivery hurts the most, because a quick, upbeat reply sounds like the agent didn't really listen.
The second is "I'm driving, make it quick." It is the same idea in the other direction (faster, no extra pauses), and
it has to hold for the rest of the call, which made it a good test of whether a tone sticks.

## How it works

When `task_config.tone_tags` is on, the request (not the stored history) asks the LLM to start its reply with
`<gentle>` or `<brisk>`, only in those two situations, so there is no extra model call. A small `ToneTagStream`
(`bolna/helpers/tone_tags.py`) removes the tag in `__do_llm_generation_impl` as the text streams in. It only holds
back a fragment that could still become a tag (like `<gen`), so normal text is not delayed. The tone then travels on
`meta_info["tone"]`, and the tag itself never reaches the voice, the history or the transcript.

Each voice then does what it can with the tone, and untagged replies are sent exactly as before:
- ElevenLabs (flash, turbo and multilingual v2): the reply opens its context with its own settings. Gentle is speed
  ×0.87 with stability 0.1 lower, and brisk is ×1.15 with stability 0.1 higher. They go with the first words, so
  nothing is sent ahead of them.
- Azure: gentle uses a 0.9× rate, the `empathetic` style and 500 ms between sentences; brisk uses 1.12×.
- Both: a gentle reply starts no sooner than 1.3 s after the caller stops. This reuses bolna's existing send gate, so
  time already spent counts toward it.

For interruptions, ElevenLabs already sends character timings, which bolna turns into heard text at roughly word
level, so I mainly had to keep the tags out of it. Azure attaches text only to the last audio packet of a request, so
for toned replies I send one request per sentence, each closed by a silence packet carrying its text (as bolna
already does for OpenAI PCM). A barge-in then keeps every sentence the caller actually heard.

## What I tried and changed along the way

- My first Azure version used SSML `<break>` tags. When I interrupted a gentle reply 2.4 s in, the whole reply
  disappeared from history, which is what led me to one request per sentence.
- The default output handler was sending marks without `turn_id` and `response_uid`, so a barge-in kept the entire
  reply. This was there before my change; I added the two fields the same way telephony does.
- Brisk faded on the next reply, because history never shows tags. Rather than adding sticky state, the next request
  gets one line saying the last reply was `<brisk>`.
- My first instruction also changed the words ("don't push for payment"). To keep the comparison fair, I moved word
  guidance into the prompt both runs share, so the clips should differ only in delivery.
- ElevenLabs speed is not linear. On `eleven_flash_v2_5`, 0.9 made a reply only about 5% longer and 0.85 about 20%,
  so I measured and picked 0.87 (about 11% longer) and 1.15 (about 12% shorter). Azure's 0.9× would have been
  nearly inaudible there.
- I tried pauses on ElevenLabs too. `<break time="0.5s"/>` was read out loud on bolna's socket, and with SSML parsing
  on, the pause landed anywhere from 0.85 to 1.4 s and the tag showed up in the alignment. So on ElevenLabs, gentle
  only pauses before the reply.
- I also looked at v3/v4 audio tags like `[sighs]`. They accept only stability, first audio took 0.63–0.81 s against
  0.19–0.33 s on flash, and in my earlier work with v4 the tags came back in the alignment and their emotion carried
  into later lines. So I left them out for now.

The first word does not come later: LLM text to first audio was 0.46–0.56 s without tags and 0.48–0.62 s with them
on Azure, and 185–200 ms per reply on ElevenLabs whatever the tone.

## What is still not solved

- Azure is still sentence-level, so a half-heard sentence is dropped. Its word-boundary events could fix this.
- ElevenLabs reads voice settings once per reply, so a tag in the middle of a reply has no effect. Gentle's length
  also varies a little: of 22 live renders, 21 were 8–26% longer and one came out 4% shorter.
- Two issues came up in review that I haven't fixed yet: a reply that is only `<brisk>` before a tool call skips
  bolna's "one moment" filler, and on ElevenLabs a follow-up after a tool call written as text keeps the previous
  reply's voice settings.
- Graph agents rebuild their prompt per node, so they don't get the instruction yet (stripping still works).
- The evaluation is small: one live call per clip with me as the caller, and 15 tagging decisions (3 caller lines
  across 3 models, all correct). The 500 ms pause was set by ear.

## How I used AI tools

I used an AI coding assistant to map the codebase and draft code and tests, and a second model to review the plan
against the code before I started. That review caught the default-handler bug. One of its claims was wrong (it said
graph agents get the language instruction, but `bolna/agent_types/graph_agent.py:1729` drops it), so I checked
claims in the code rather than taking them as given. Against the original files, 24 of the 34 pipeline tests and 29
of the 37 ElevenLabs tests fail, including the split-tag and barge-in ones; the rest are guards that should pass
either way. I also checked interruptions on live calls, not only in tests.

Thanks again for reading. I'd be glad to walk through any part of it, and I'd really value hearing what you would do
differently.
