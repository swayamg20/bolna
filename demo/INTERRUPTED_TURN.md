# One interrupted turn

From a live call: `demo/live_call.py interrupted --tone-tags on`, with me as the caller on a headset. My voice goes
through Azure STT, the reply comes from gpt-oss-120b, and Azure TTS renders it, all through bolna's default input
and output handlers. Audio: `demo/audio/azure/interrupted_after.wav`. Run record:
`demo/runs/azure/interrupted_after.json`.

I say "I lost my job actually last month so I can't pay this week." The agent starts a gentle reply. During its second
sentence, about 4.9 s after its first audio, I cut in with "Can you move it to the twenty-second?"

| | Text |
|---|---|
| **What the LLM wrote** | `<gentle> I'm really sorry to hear that, Rahul. Let me see if we can move your due date.` |
| **What the voice was sent** | Request 1: `I'm really sorry to hear that, Rahul.`<br>Request 2: `Let me see if we can move your due date.`<br>Each request was wrapped in `<mstts:express-as style="empathetic"><prosody rate="0.9">…`. Each sentence was closed by a silence packet carrying its text (500 ms after request 1, one 20 ms frame after request 2). |
| **What the caller heard** | Sentence 1, the pause, and the start of sentence 2, then the barge-in. Playback stopped on `clear`. |
| **What history kept** | `I'm really sorry to hear that, Rahul.` |
| **What the transcript shows** | `assistant: I'm really sorry to hear that, Rahul.`<br>`user: Can you move it to the 22nd?`<br>`assistant: I'll check on moving your due date to the 22nd and let you know right away.` |

## How history got there

From bolna's own log (`demo/runs/azure/interrupted_after.log`, kept locally):

- `response_heard len=37`. The headset had acknowledged the mark on sentence 1's closing silence: it played sentence 1
  and its pause, so bolna knew from real playback that the caller heard it. Sentence 2's text rides on its own closing
  packet, which never played, so none of it was credited.
- `heard aligned to 37/78 chars, using LLM text 'to hear that, Rahul.'`: the 37 characters of sentence 1, out of the
  reply's 78.
- `Trimming assistant message`: history keeps sentence 1 and drops sentence 2.

The tag `<gentle>` appears only in the LLM's raw output. It is absent from what the voice was sent, from history and
from the transcript.

## Without the change

The same reply goes to Azure as a single request whose text rides only on its last audio packet. A barge-in anywhere
before that packet plays credits nothing from marks, and bolna falls back to a timing estimate. In an earlier
simulated run, before the per-sentence requests, that path removed the whole reply from history, including the
sentence the caller heard. `tests/test_tone_tags_pipeline.py::test_a_barge_in_inside_the_second_sentence_keeps_the_first`
fails on the original `azure_synthesizer.py` for this reason.
