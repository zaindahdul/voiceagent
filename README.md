# AI receptionist for a dental practice

A voice receptionist ("Maya", at the fictional Willow Creek Dental) you can talk to
through your microphone. She verifies callers, books, moves and cancels
appointments against a simulated EHR, answers practice questions, takes messages,
handles emergencies, and hangs up when you're done.

There are two voice engines behind one switch, sharing the same tools, records and
test page:

| Engine | Voice | Brain | Who manages turn-taking |
|---|---|---|---|
| **GPT-Live** (default) | `gpt-live-1.1`, full duplex | `gpt-6-luna` via Responses delegation | The model |
| GPT-Live + Claude | `gpt-live-1.1` | Claude Haiku 5.5 via client delegation | The model |
| **Cascade** | ElevenLabs Flash v2.5 | Claude Haiku 5.5 | This repo (`engines/cascade.py`) |

GPT-Live is the recommended path and the one I'd ship. The cascade is there to
answer the question "can a pipeline be made to hold a conversation as well?", and
specifically to take on the two things that are hard about cascades: interruption
handling and nudging.

## Run it

Python 3.11+ (built and tested on 3.13) and Chrome or Edge.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then add keys (see below)
python -m receptionist
```

The page opens in your browser at <http://localhost:8000>. Pick an engine, press
**Start call**, and talk. Headphones give the cleanest interruptions; open speakers
work too.

Keys, in `.env`:

- GPT-Live needs `OPENAI_API_KEY` (a project with access to `gpt-live-1.1`).
- Cascade needs `ELEVENLABS_API_KEY` and Claude credentials. For Claude, either run
  `ant auth login` once (browser sign-in, no key to manage) or set `ANTHROPIC_API_KEY`.

The page shows which engines are ready and what is missing. If something else
already holds port 8000 the launcher says so; use `--port 8001`. It also restarts
itself with the project's `.venv` when run from a Python that lacks the packages,
and `--no-browser` stops it opening the page.

**Things to try:** interrupt her mid-sentence; change your mind halfway through
booking; give a wrong date of birth; say "hold on, let me check my calendar" and go
quiet; go quiet without warning; ask for medical advice; press **Collide next
booking** and then accept a time. Lookups and bookings appear in the conversation
as they happen, and the side column shows the patients you can play, the live
schedule, and the response time for each turn.

## How it fits together

```
Browser test page ── WebRTC audio ───────────────────────────────►  OpenAI GPT-Live
   │  mic capture, playback,                                             ▲
   │  voice-activity edges, timing                     control connection│(sideband)
   │                                                                     │
   └── app WebSocket ──►  Python server ────────────────────────────────┘
        captions, tools,     ├─ engines/live.py     runs delegated tool calls, captions, nudges, hang-up
        timing, hang-up      ├─ engines/cascade.py  speech-to-text → Claude → text-to-speech, turn manager
        (+ audio, cascade)   ├─ tools.py            one tool definition, rendered per provider
                             ├─ prompts.py          voice prompt, backend prompt, cascade prompt
                             └─ ehr/                simulated practice system
```

- **GPT-Live: audio never touches this server.** The browser talks to OpenAI over
  WebRTC. The server attaches a second, control-only connection to the same session
  and does everything else there: runs the tools the backend model asks for, relays
  captions, nudges, hangs up. A phone deployment has the same shape with SIP in
  place of the browser, so none of the server code would change.
- **Prompts are split the way GPT-Live wants.** A short voice prompt (persona,
  backchannel, interruption and delegation policy, practice facts it can answer
  without a lookup) and a backend prompt (verification, booking procedure, tools,
  what to hand back). The cascade prompt carries both halves.
- **Written text is turned into speakable text in one place**, `normalize.py`, before
  any of it reaches a voice: numbers, dates, times, phone numbers, emails and web
  addresses become plain words, and unit symbols are said as the word ("$129" is
  "one hundred twenty-nine dollars", "40%" is "forty percent"). It is a pass of
  precompiled patterns, tens of microseconds a sentence. Spoken as written, the
  voice's "(415) 555-0142" was heard as "four fifteen five four two"; normalized, it
  was heard exactly.
- **Tools are defined once** and rendered for OpenAI and Anthropic. Two rules are
  enforced in code, not in a prompt: nothing on a patient's record is readable or
  changeable until two identifiers match on this call, and tools that change state
  are flagged so a drafted reply can never run them.

### Using your starter repo instead

The EHR here is a stand-in. Everything above `ehr/` only knows the tool layer, so
swapping in other tools means re-pointing the handlers in `tools.py` (name,
description, JSON schema, function, and whether it changes state). The engines,
prompts structure, test page and tests stay as they are.

## The three things this was built around

### Latency

- **GPT-Live:** the voice model answers conversational turns itself, and practice
  facts live in its prompt so common questions never wait on a lookup. Lookups go to
  `gpt-6-luna` at low reasoning effort, with tool calls executed in-process. A lookup
  costs one backend reply per step, about a second each, so the backend is told to
  verify the caller and search for times in the same step (three replies became two).
  Lower reasoning effort bought nothing; `LIVE_BACKEND_TIER=priority` bought about a
  quarter (`evals/backend_latency.py` measures both).
- **Cascade:** three models in a row is slow if each waits for the last, so they
  overlap. ElevenLabs Scribe v3 Live reports "probably finished" before "finished";
  on the first, a reply is generated all the way to audio and held, and on the
  second it is released at once (or thrown away if the caller kept talking).
  Claude runs with thinking off and a cached, pre-warmed prompt; its text is cut
  into sentences and sent to the voice as it streams; a voice connection is always
  kept warm. Lookups are covered by a short spoken line in the same turn.
- **Measured the same way for both:** the browser timestamps the caller's last
  voiced moment and the first sound of the reply, at the edges of the audio. The
  page shows last, median and slowest, and each call's log keeps the numbers.

### Personality

One persona, written as behaviour rather than adjectives: short turns, one question
at a time, at most two appointment options, dates said the way people say them,
read-backs for names and numbers, a little warmth, no scripted cheer. She says
plainly that she is an AI when asked.

### Improvisation

Mostly the prompt's job (what to do when things go off-script, and what is not hers
to handle), backed by tools that return *what to say next* when something fails:
a failed verification says which detail to ask for, a lost slot returns
alternatives. `evals/scenarios.py` plays nine difficult callers against the real
model and judges each on the resulting schedule, not on the model's own account.

## Interruptions and nudging in the cascade

This is the part GPT-Live gives you for free and a cascade has to earn.

- **Stop instantly, decide a moment later.** The browser pauses playback the moment
  the microphone hears a voice. If real words follow, the rest of the reply is
  discarded; if it was a cough or an "mm-hmm", playback resumes where it stopped.
- **Remember only what was heard.** ElevenLabs returns per-character timings and
  the player reports its exact position, so after an interruption the history holds
  only the words that were actually played, plus a note to the model saying so.
  Tool calls that already ran are kept, because they really happened.
- **A caller who isn't finished isn't cut off.** If they keep talking after a turn
  was judged complete but before any audio played, the two halves become one turn.
- **Echo is not an interruption.** A transcript that is just the agent's own recent
  words is ignored, but only when the echo-cancelled microphone heard no voice, so
  a caller who answers "Friday" while Friday is being offered is still heard.
- **Nudging.** After 8 s of silence a gentle, in-context check-in; then "are you
  still there?"; then a goodbye and hang-up. "Hold on a second" buys 25 s. The
  clock runs only while nobody is speaking and no lookup is in flight. The same
  policy drives both engines (GPT-Live is nudged through an appended instruction).

## Trade-offs and what I'd do next

- **GPT-Live vs cascade.** GPT-Live hears tone, overlaps naturally and needs far
  less code. The cascade gives a free choice of voice and brain, exact wording
  control, and text you can inspect at every stage, at the cost of owning
  turn-taking. For phone calls I'd stay on GPT-Live and keep the cascade as the
  fallback and the comparison.
- **Haiku with thinking off** is a deliberate speed-over-depth choice for a voice
  turn. `BRAIN_MODEL` and `BRAIN_EFFORT` change it.
- **The voice-activity detector in the browser is simple** (energy over an adaptive
  noise floor). It only has to be fast, because the transcript makes the real
  decision, but on a very noisy line a trained detector would pause less often.
- **Drafted replies cost a little extra** model and voice usage when a caller
  keeps talking. `SPECULATIVE_REPLIES=0` turns it off.
- **Not done:** telephony, persistence (the EHR resets on restart), multi-language,
  and recorded human callers (the spoken benchmark below uses synthesized voices).

## Tests

```bash
pip install -r requirements-dev.txt
pytest                               # 122 tests, no keys or network needed
```

The turn-taking tests (`tests/test_cascade.py`) drive the engine with fake
providers and a fake browser, and cover drafted replies, interruption and history
truncation, noise versus speech, echo, merged turns, nudges and hang-up.
`tests/test_live.py` does the same for the GPT-Live control flow against a fake
OpenAI client.

Every call writes `logs/calls/<id>.jsonl` (every event, with timings) and a
readable `<id>.txt` transcript.

## Extras

None of this is needed to run it or talk to it.

- **No keys to hand.** `python -m receptionist --mock` runs the cascade engine with
  stand-in providers (beeps instead of a voice). The tests use the same stand-ins,
  and `python evals/browser_check.py` drives the page with them in headless Chromium
  (`pip install playwright && playwright install chromium`).
- **Scripted difficult callers.** `python evals/scenarios.py` runs the nine callers
  mentioned above, in text, against the real model (needs Claude credentials).
- **Spoken synthetic calls.** `python evals/voice_calls.py --engine live` (or
  `cascade`) places ten real voice calls with no browser: a simulated caller speaks
  through ElevenLabs, audio streams both ways in real time, and every frame is
  timestamped. It reports what was heard, the time from the end of the caller's
  speech to the first sound of the reply, talk-over, and end-of-turn detection.
- **Lookup speed.** `python evals/backend_latency.py` replays typical record
  lookups against the backend model at different settings and times every reply.
- **What the voice is heard to say.** `python evals/tts_normalization.py` speaks
  written numbers, dates and addresses as written and after `normalize()`, and checks
  what GPT-Live and ElevenLabs Scribe each hear.
- **Hosting it as a link.** The repo also deploys to Vercel as it is, with `main.py`
  as the entry point. A hosted server needs the provider keys and an `ACCESS_CODE`
  of at least 12 characters as environment variables and refuses to open without
  the code; the link to share is `https://<project>.vercel.app/?code=<ACCESS_CODE>`.
  Anyone holding that link can place calls on those keys, so treat it like a
  password. Hosted calls end after 4.5 minutes (`MAX_CALL_SECONDS`), at most three
  run at once (`MAX_CONCURRENT_CALLS`), and the schedule and call logs are not kept.

## Layout

```
receptionist/
  server.py  calls.py  config.py  prompts.py  tools.py  history.py  text.py  normalize.py
  engines/   live.py  cascade.py  brain.py  stt.py  tts.py  mock.py
  ehr/       store.py
web/         index.html  app.js  audio.js  style.css  worklets/  (+ gate.html, setup.html when hosted)
main.py      entry point Vercel imports (turns on the hosted defaults)
tests/       evals/
```
