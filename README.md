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
  overlap. The moment the caller's voice stops, a reply is generated all the way to
  audio and held; it is released when their turn is judged over, or thrown away if
  they keep talking. How long that takes is decided by their words, not by a fixed
  silence timer (see "When is the caller finished?" below). Claude runs with
  thinking off and a cached, pre-warmed prompt; its text is cut into sentences and
  sent to the voice as it streams; a voice connection is always kept warm. What
  happens while a lookup runs is its own section, "Slow lookups", below.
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

## When is the caller finished?

A silence timer cannot tell "I'd like to book a ... (thinking)" from "I'd like to
book a cleaning." Both are followed by the same quiet. Set the timer short and she
talks over people; set it long and every reply is slow. On the recorded benchmark
calls, 20 of 42 caller turns contain a pause of half a second or more. The
transcriber's own end-of-turn does not tell those pauses from the end: it said
"probably finished" during 25 of the 42 such pauses, closed the turn during 8 of the
9 longer than 1.1 s, and otherwise closed it a median 1.19 s after the last word,
which is its silence timer.

So the cascade reads the words (`receptionist/turn.py`) and lets them set the wait:

| The caller's words so far | Example | Silence before she speaks |
|---|---|---|
| A finished question, request or answer | "Do you take MetLife?" | 1.0 s |
| A finished sentence with nothing to act on yet | "Hi, Maya. I'm calling about my husband." | 1.5 s |
| An unfinished thought | "I'd like to book a", "November 2nd," (no year), "Um" | 3.0 s |

It is a few dozen word-level rules, not a model: no extra network hop, a verdict
on every transcript update, and a reason attached to each one that shows in the
call log and next to each turn on the test page. The rules know what she just asked
for, so "Sure." after "what's your date of birth?" is not an answer yet, and neither
is a date with no year or a phone number with six digits. They also lean on the
transcriber's own punctuation, which marks a word it has not finished hearing.

Three things keep an early ending safe:

- **A caller who carries on is one turn.** If they speak again before any audio has
  played, the reply is dropped and both halves are answered together.
- **Booking waits longer than speaking.** She may start talking after one second;
  nothing is booked, moved or cancelled until a second and a half of silence, about
  what the old timer needed, so "yes ... actually, wait" still arrives in time.
- **The final transcript wins.** A turn can end before the transcriber has settled
  on its words. If the words then change ("1990" becomes "1995") and the reply has
  not been heard, it is redone from the corrected ones.

Measured by replaying the ten recorded benchmark calls (42 caller turns: the same
audio, the same transcripts, the model and voice taking as long as they really did)
through both ways of ending a turn, with `python evals/turn_replay.py`:

| End of the caller's speech to first reply audio | Transcriber's end-of-turn | Caller's words |
|---|---|---|
| Median | 1.86 s | 1.62 s |
| 90th percentile | 2.93 s | 2.23 s |
| Slowest | 3.95 s | 2.94 s |
| Turns answered in under 1.5 s | 5 of 42 | 19 of 42 |
| Turns that took over 2.5 s | 9 of 42 | 1 of 42 |
| Turns where she spoke while the caller had more to say | 2 of 42 | 2 of 42 |

The slow tail went because a draft no longer waits for the transcriber's "probably
finished", which sometimes never came. What is left is the model: its first words
take about a second, so most replies cannot start before 1.5 s whatever the turn
logic does. Two limits on these numbers. The replay is not a live run: the
transcription quota ran out before one could be made. The old behaviour replayed
does match the live calls it came from (median 1.86 s replayed, 1.87 s live). And
the recorded callers are synthesized voices that never trail off mid-sentence, so
the three-second hold is covered by the engine's tests, not by this benchmark.

`TURN_COMPLETE_WAIT_MS` is the dial. At 1500 she never spoke over a caller in the
replay and the median and 90th percentile moved by 30 ms or less, but no turn was
answered in under 1.5 s. Below 1000 nothing got faster, because the audio is not
ready sooner. `TURN_DETECTION=transcriber` gives the old behaviour back.

## Interruptions and nudging in the cascade

This is the part GPT-Live gives you for free and a cascade has to earn.

- **Stop instantly, decide a moment later.** The browser pauses playback the moment
  the microphone hears a voice. If real words follow, the rest of the reply is
  discarded; if it was a cough or an "mm-hmm", playback resumes where it stopped.
- **Remember only what was heard.** ElevenLabs returns per-character timings and
  the player reports its exact position, so after an interruption the history holds
  only the words that were actually played, plus a note to the model saying so.
  Tool calls that already ran are kept, because they really happened.
- **A stray word is not an interruption.** A word or two that arrives right after
  the caller's own turn, with no voice behind it, is the tail of that turn or
  something the transcriber imagined. It does not stop the reply.
- **Echo is not an interruption.** A transcript that is just the agent's own recent
  words is ignored, but only when the echo-cancelled microphone heard no voice, so
  a caller who answers "Friday" while Friday is being offered is still heard.
- **Nudging.** After 8 s of silence a gentle, in-context check-in; then "are you
  still there?"; then a goodbye and hang-up. "Hold on a second" buys 25 s. The
  clock runs only while nobody is speaking and no lookup is in flight. The same
  policy drives both engines (GPT-Live is nudged through an appended instruction).

## Slow lookups

The simulated practice system answers at once. A real one may take seconds, and a
caller who hears "one second" followed by six seconds of nothing assumes the line
has dropped. `EHR_LATENCY_MS` slows every lookup down so this can be heard, and
`evals/dead_air.py` measures it at the audio.

Cascade engine, one lookup ("when is my next appointment?"). Times are from the
moment the caller stops speaking; "before" is the build without this section's changes.

| Lookup takes | Longest silence, before | after | First word of the result, before | after | Turn ends, before | after |
|---|---|---|---|---|---|---|
| 2 s | 1.8 s | 1.4 s | 4.5 s | 1.4 s | 16.0 s | 10.8 s |
| 6 s | 5.2 s | 1.7 s | 8.6 s | 5.1 s | 17.9 s | 13.8 s |
| 12 s | 10.6 s | 1.9 s | 14.3 s | 12.3 s | 25.4 s | 21.8 s |
| never answers | 26.9 s and counting | 1.9 s | never | 14.8 s (an offer of a text, call back or retry) | not by 30 s | 23.4 s |
| 6 s, caller's number on file | 5.2 s | 1.5 s | 8.6 s | 1.5 s | 17.9 s | 10.9 s |
| 12 s, caller's number on file | 10.6 s | 1.6 s | 14.3 s | 1.6 s | 25.4 s | 11.3 s |
| 12 s, caller asks something else 5 s in | 10.9 s | 1.8 s | 27.4 s | 15.6 s | not by 30 s | 26.2 s |

In the last row the caller's second question used to wait 7.8 s for the lookup to
finish before anything could answer it; it is now answered in 1.6 s, and the first
question is answered as soon as its lookup lands.

What changed, and which engine it applies to:

- **Say what the wait is for, at once.** Both voices are asked for one short line that
  names what is being checked ("Let me pull up your appointments"). In the cascade it
  is voiced the moment the model starts writing the tool call, about 0.3 s before the
  call is complete, and if the model wrote nothing the engine builds the line from
  the call itself ("Let me check our cleaning and checkup openings for Tuesday afternoon").
- **Check in, briefly, twice at most.** Once a lookup has run 3 s, and in any case
  before the line has been quiet for 2 s, a short line is added ("Still pulling that
  up for you."), and a second if it is still not back ("Sorry for the wait, still on
  it."). The second has a closing half ("Thanks so much for bearing with me.") that
  is only said when the wait is about to reach the time limit. They rotate, and they
  are short on purpose: a result that lands while one is being said has to wait for
  it to end. In the cascade the engine says them; GPT-Live is handed the line to
  say. When a result lands on a line that has already been quiet a while, the
  cascade says "Okay, thank you" to cover the second the model needs to phrase it.
- **The caller can talk during a lookup** (cascade; GPT-Live does this natively). A
  lookup is no longer tied to the reply that asked for it. If the caller speaks, they
  are answered straight away, the model is told the lookup is still running, and its
  result is said as soon as it lands. Before, the call could not respond until the
  lookup finished, and the first question was dropped.
- **...and what they say counts** (GPT-Live). The voice answers a caller who speaks
  mid-lookup, but the backend doing the lookup only knows what was said up to the
  hand-off: "could you make it an afternoon?" was met with the two morning times
  already on their way. Words that begin after the hand-off now go to the backend
  with the tool results, so its next step uses them. The results wait for the caller
  to finish first (their transcript trails their voice by a second or so); a lookup
  nobody spoke during is not held back.
- **Stop waiting at 13 s.** Any call to the practice system is given up on at
  `LOOKUP_TIMEOUT_S` (13, so a lookup that takes 12 s still lands). The caller is
  told plainly and offered a text or a call back from the front desk, or another try,
  with no model pass in the cascade. A change that had not gone through is abandoned,
  not left to land later.
- **Need the trip less often** (`receptionist/lookups.py`, both engines). As the call
  connects, the caller's record is read by caller ID and the schedule is read once;
  a record on hand verifies nobody, and `find_patient` still needs two matching
  identifiers. What a call has read is reused for a short while (the schedule for
  `LOOKUP_CACHE_S`, and never past a change to it); an identical request joins the
  one in flight; lookups in one model turn run side by side.
- **Start before the caller has finished** (cascade). Once a date of birth has been
  said, or a time asked for, the model is asked what it would look up for the words
  so far and those lookups start, silently. If the finished turn begins with the same
  words, nothing said since touches them, and the result is already in, that was the
  model's first pass and the reply starts from its second. Otherwise the lookup in
  flight is simply joined, or never used.
- **Skip the second model pass where its answer has one shape** (cascade). Lookup
  results carry a `say` line. For a plain search the model can set `offer_directly`,
  and the engine reads out the best two times and asks which works.

GPT-Live, the same call over a real voice session (`evals/dead_air_live.py`):

| Lookup takes | Longest silence, before | after | First word of the result, before | after |
|---|---|---|---|---|
| 6 s | 5.6 s | 2.3 s | 9.5 s | 9.2 s |
| 12 s | 12.9 s | 2.4 s | 16.0 s | 15.5 s |
| never answers | 26.7 s and counting | 2.2 s | never | 15.8 s (the offer) |

Two things about GPT-Live that the numbers hide:

- **It is not under 2 s there.** The voice takes about 1.2 s to start on a line it is
  handed, and the server learns that it has stopped speaking about half a second
  late, so a check-in cannot land much sooner than 2.3 s after the last word.
- **Never hand the voice anything as the result arrives.** On real calls, a check-in
  that landed at the moment the backend finished was spoken and the result never
  was. So nothing is handed over while the backend is writing its answer, and if a
  result does collide with a check-in the server watches what is said next and
  hands the result over again when it was not spoken.

What none of this fixes: on GPT-Live the wait is the tool plus the backend model's
own replies either side of it (about a second each, sometimes several), which no
cache shortens. The check-ins cover that wait; they do not remove it.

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
- **Drafted replies cost extra** model and voice usage when a caller keeps
  talking, and drafting at every pause costs more than drafting when the transcriber
  suggested it: 109 model requests instead of 77 across the ten replayed calls.
  `SPECULATIVE_REPLIES=0` turns drafting off.
- **Turn detection is rules, not a trained model.** It is exact about what it
  knows (this transcriber's habits, this receptionist's questions) and blind to
  tone. A caller who pauses for more than a second after a finished sentence and
  then adds to it can still hear her start; she stops at once and answers the whole
  thing. A small end-of-turn model reading the same transcript would be the next
  step, and `TurnDetector.judge` is the one place it would go.
- **Not done:** telephony, persistence (the EHR resets on restart), multi-language,
  and recorded human callers (the spoken benchmark below uses synthesized voices).

## Testing it by hand

The same one command, `python -m receptionist`. On the page, pick a scenario under
**Test run** and press **Start call**: the script to follow appears on the right, the
call is recorded, and every turn is timed as it happens.

- **Lookup delay** adds a fixed wait to every tool call on that call (none, 2, 6, 12
  or 30 seconds), on either engine. A lookup is given up on after 13 seconds
  (`LOOKUP_TIMEOUT_S`), so 30 seconds is a lookup that never comes back.
- **What is measured.** Response time runs from the end of the caller's last sound to
  the start of the receptionist's audio. Both are read off the audio in the browser by
  the same detector on every engine: the end of the last loud 10 ms microphone frame
  (12 dB over the room's noise floor), and the first of two loud frames in her audio on
  its way to the speakers. Lookup turns add the tool's start and end, the time to her
  acknowledgment and to the result, and the longest silence while it ran. Any silence
  over 2 seconds is listed.
- **What is saved.** `logs/tests/<call id>_<engine>_delay-<n>s_<scenario>/` holds
  `recording.wav` (left channel the caller, right the receptionist), `session.json`
  (timeline, per-turn numbers, transcript, tool calls) and the engine's call log.
- **The checklist** is [MANUAL_TESTS.md](MANUAL_TESTS.md): ten scenarios, each with
  what to say and what a pass sounds like.
- **The summary.** `python evals/manual_summary.py` prints, per engine and scenario,
  p50 and p95 response time, the longest dead air, silences over 2 seconds, and any
  turn where she seemed to state a result before the lookup returned.
- **Without a microphone.** `python evals/scripted_calls.py --engine live` places the
  same ten calls with a scripted caller: the real page in headless Chromium, the
  scenario's own script spoken into its microphone by this machine's voice (Windows),
  the real engine on the other end. Three lines are timed by the rig because their
  timing is the test (speaking during a lookup, changing your mind while a
  cancellation goes through, talking over her); the rest are said when she has
  finished and nothing is being looked up. Runs are saved the same way, under
  `logs/scripted/tests/`, so they never mix with yours:
  `python evals/manual_summary.py --dir logs/scripted/tests`. It is a caller who never
  mumbles, in a room with no echo: good for checking a build and comparing two, not
  a substitute for placing the calls yourself.

Test runs are for a local server only: a shared deployment offers none of this.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                               # 245 tests, no keys or network needed
```

The turn-taking tests (`tests/test_cascade.py`) drive the engine with fake
providers and a fake browser, and cover drafted replies, pauses in the middle of a
thought, answers missing a piece, interruption and history truncation, noise versus
speech, echo, merged turns, nudges and hang-up. `tests/test_turn.py` holds the
detector to transcripts taken from recorded calls.
`tests/test_live.py` does the same for the GPT-Live control flow against a fake
OpenAI client. `tests/test_dead_air.py` and `tests/test_lookups.py` cover slow
lookups: what is said during the wait, the caller speaking during one, the time
limit, and the cache, prefetch and side-by-side batches underneath.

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
  `--turn-detection transcriber` places the cascade calls the old way, for comparison.
- **Turn-taking, replayed.** `python evals/turn_replay.py` plays the cascade calls
  recorded above (their audio and their transcripts) back into the engine both ways,
  with no keys. `--complete-wait 600,1000,1500` tries several waits side by side.
- **Dead air.** `python evals/dead_air.py --label after` places short simulated calls
  to the cascade engine with the lookup slowed to 2 s, 6 s, 12 s and never answering,
  and times every silence at the audio; `--scenario warm` is a caller whose number is
  on file and `--scenario talks` one who speaks during the lookup. Recordings go to
  `evals/out/dead_air/`. `evals/dead_air_live.py` asks the same of GPT-Live over a
  real voice session. Neither needs ElevenLabs: the voices are this machine's own
  (Windows), held to ElevenLabs' measured first-audio delay.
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
  server.py  calls.py  config.py  prompts.py  tools.py  lookups.py  history.py  text.py  normalize.py  turn.py
  testbench.py            manual test runs: lookup delay, recording, per-turn timing
  engines/   live.py  cascade.py  brain.py  stt.py  tts.py  mock.py
  ehr/       store.py
web/         index.html  app.js  audio.js  bench.js  style.css  test-scenarios.json  worklets/
             (+ gate.html, setup.html when hosted)
main.py      entry point Vercel imports (turns on the hosted defaults)
tests/       evals/       (evals/scripted_calls.py places the manual test scenarios with a scripted caller)
```
