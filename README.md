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

Python 3.10+ and Chrome or Edge.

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

`python -m receptionist` works from any Python: if the one on your PATH does not
have the packages (a common slip on Windows, where the virtual environment is easy
to forget to activate), it starts itself again with the project's `.venv`. If
something else already holds port 8000 it says so; use `--port 8001`. Pass
`--no-browser` to stop it opening the page.

Keys, in `.env`:

- GPT-Live needs `OPENAI_API_KEY` (a project with access to `gpt-live-1.1`).
- Cascade needs `ELEVENLABS_API_KEY` and Claude credentials. For Claude, either run
  `ant auth login` once (browser sign-in, no key to manage) or set `ANTHROPIC_API_KEY`.

The page shows which engines are ready and what is missing. No keys at all?
`python -m receptionist --mock` runs the cascade engine with simulated providers
(you hear beeps), which is enough to see the turn-taking work.

### Or host it as a link (Vercel)

So someone can try it with one click and no setup. The repo deploys as it is:
Vercel installs `requirements.txt`, finds the app through `main.py`, and serves the
page and the call WebSocket from a single function.

1. Import the GitHub repo at <https://vercel.com/new> (it is detected as FastAPI).
2. Before the first deploy, add these environment variables:
   - `OPENAI_API_KEY`, `ELEVENLABS_API_KEY` and `ANTHROPIC_API_KEY`. Claude needs a
     real key here; the `ant auth login` sign-in only exists on your own machine.
   - `ACCESS_CODE`: a long random string, at least 12 characters, for example from
     `python -c "import secrets; print(secrets.token_urlsafe(24))"`. The server holds
     your keys, so a hosted server refuses to open without one.
3. Deploy, then share `https://<project>.vercel.app/?code=<ACCESS_CODE>`. Use the
   project's production domain; the longer per-deployment addresses sit behind a
   Vercel login.

The link opens the test page directly and remembers that browser for 30 days. The
bare address asks for the code instead.

Anyone holding the link can place calls on your keys, so treat it like a password:
set a spending limit on each provider key, and when the review is over delete the
deployment or change `ACCESS_CODE` (which signs every browser out).

What differs from running it locally:

- **Calls end after 4.5 minutes**, with a warning at 30 seconds and a note saying
  why. Vercel closes a connection at 5 minutes on the Hobby plan and would otherwise
  cut the caller off mid-sentence. On Pro, raise `MAX_CALL_SECONDS` together with the
  function's `maxDuration` (up to 800 s).
- **At most three calls run at once** (`MAX_CONCURRENT_CALLS`); a fourth is told the
  demo is busy.
- **The schedule is kept in memory**, so it returns to its starting state once the
  server has been idle for a while, as it does on a local restart.
- **Call logs are not kept.** They go to the function's temporary directory.

**Things to try:** interrupt her mid-sentence; change your mind halfway through
booking; give a wrong date of birth; say "hold on, let me check my calendar" and go
quiet; go quiet without warning; ask for medical advice; press **Make next booking
collide** and then accept a time. The right-hand column shows every tool call and
the live schedule, and the left shows the response time for each turn.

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
  `gpt-6-luna` at low reasoning effort, with tool calls executed in-process and
  several allowed per backend response to save round trips.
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
  and an audio-level benchmark that replays recorded callers through both engines.

## Tests and checks

```bash
pip install -r requirements-dev.txt
pytest                               # 87 tests, no keys or network needed
python evals/browser_check.py        # the test page in headless Chromium (pip install playwright && playwright install chromium)
python evals/scenarios.py            # nine difficult callers against the real model (needs Claude credentials)
```

The turn-taking tests (`tests/test_cascade.py`) drive the engine with fake
providers and a fake browser, and cover drafted replies, interruption and history
truncation, noise versus speech, echo, merged turns, nudges and hang-up.
`tests/test_live.py` does the same for the GPT-Live control flow against a fake
OpenAI client.

Every call writes `logs/calls/<id>.jsonl` (every event, with timings) and a
readable `<id>.txt` transcript.

## Layout

```
receptionist/
  server.py  calls.py  config.py  prompts.py  tools.py  history.py  text.py
  engines/   live.py  cascade.py  brain.py  stt.py  tts.py  mock.py
  ehr/       store.py
web/         index.html  gate.html  app.js  audio.js  style.css  worklets/
main.py      entry point Vercel imports (turns on the hosted defaults)
tests/       evals/
```
