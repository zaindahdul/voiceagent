# AI receptionist for a dental practice

A voice receptionist ("Maya", at the fictional Willow Creek Dental) you can talk to
through your microphone. She verifies callers, books, moves and cancels
appointments against a simulated EHR, answers practice questions, takes messages,
handles emergencies, and hangs up when you're done.

She runs on GPT-Live, OpenAI's full-duplex voice model. The voice is `gpt-live-1.1`:
it listens while it speaks and manages turn-taking itself. Lookups and bookings are
handed to `gpt-6-luna` (Responses delegation), which picks the tools; this server
runs them.

## Run it

Python 3.11+ (built and tested on 3.13) and Chrome or Edge.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then add the key (see below)
python -m receptionist
```

The page opens in your browser at <http://localhost:8000>. Press **Start call** and
talk. Headphones give the cleanest interruptions; open speakers work too.

One key, in `.env`: `OPENAI_API_KEY`, for a project with access to `gpt-live-1.1`.

The page says so if the key is missing. If something else already holds port 8000
the launcher says so; use `--port 8001`. It also restarts itself with the project's
`.venv` when run from a Python that lacks the packages, and `--no-browser` stops it
opening the page.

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
        timing, hang-up      ├─ tools.py            one definition per tool
                             ├─ prompts.py          voice prompt, backend prompt
                             └─ ehr/                simulated practice system
```

- **Audio never touches this server.** The browser talks to OpenAI over
  WebRTC. The server attaches a second, control-only connection to the same session
  and does everything else there: runs the tools the backend model asks for, relays
  captions, nudges, hangs up. A phone deployment has the same shape with SIP in
  place of the browser, so none of the server code would change.
- **Prompts are split the way GPT-Live wants.** A short voice prompt (persona,
  backchannel, interruption and delegation policy, practice facts it can answer
  without a lookup) and a backend prompt (verification, booking procedure, tools,
  what to hand back).
- **Tools are defined once**, each with its name, description, JSON schema and
  handler. One rule is enforced in code, not in a prompt: nothing on a patient's
  record is readable or changeable until two identifiers match on this call.

### Using your starter repo instead

The EHR here is a stand-in. Everything above `ehr/` only knows the tool layer, so
swapping in other tools means re-pointing the handlers in `tools.py` (name,
description, JSON schema, function, and whether it changes state). The engine,
prompts structure, test page and tests stay as they are.

## The three things this was built around

### Latency

The voice model answers conversational turns itself, and practice facts live in its
prompt so common questions never wait on a lookup. Lookups go to `gpt-6-luna` at low
reasoning effort, with tool calls executed in-process. A lookup costs one backend
reply per step, about a second each, so the backend is told to verify the caller and
search for times in the same step (three replies became two). Lower reasoning effort
bought nothing; `LIVE_BACKEND_TIER=priority` bought about a quarter
(`evals/backend_latency.py` measures both). What happens while a lookup runs is its
own section, "Slow lookups", below.

It is measured at the audio: the browser timestamps the caller's last voiced moment
and the first sound of the reply. The page shows last, median and slowest, and each
call's log keeps the numbers.

### Personality

One persona, written as behaviour rather than adjectives: short turns, one question
at a time, at most two appointment options, dates said the way people say them,
read-backs for names and numbers, a little warmth, no scripted cheer. She says
plainly that she is an AI when asked.

### Improvisation

Mostly the prompt's job (what to do when things go off-script, and what is not hers
to handle), backed by tools that return *what to say next* when something fails:
a failed verification says which detail to ask for, a lost slot returns
alternatives. Scenarios 8 and 9 of the [test checklist](MANUAL_TESTS.md) take her
off-script on purpose: an unrelated question, a rude caller, a wrong date of birth
and a request she cannot handle.

## Interruptions and silence

- **Interruptions are the voice model's own.** It listens while it speaks and stops
  when the caller talks over it. The page logs how long she kept talking after you
  started.
- **Nudging is this server's.** After 8 s of silence a gentle, in-context check-in;
  then "are you still there?"; then a goodbye and hang-up. "Hold on a second" buys
  25 s. The clock runs only while nobody is speaking and no lookup is in flight.
  Each nudge is an instruction appended to the voice session, so the words are hers.

## Slow lookups

The simulated practice system answers at once. A real one may take seconds, and a
caller who hears "one second" followed by six seconds of nothing assumes the line
has dropped. `EHR_LATENCY_MS` slows every lookup down so this can be heard, and
`evals/dead_air_live.py` measures it at the audio, over a real voice session.

One lookup ("when is my next appointment?"). Times are from the moment the caller
stops speaking; "before" is the build without this section's changes.

| Lookup takes | Longest silence, before | after | First word of the result, before | after |
|---|---|---|---|---|
| 6 s | 5.6 s | 2.3 s | 9.5 s | 9.2 s |
| 12 s | 12.9 s | 2.4 s | 16.0 s | 15.5 s |
| never answers | 26.7 s and counting | 2.2 s | never | 15.8 s (an offer of a text, call back or retry) |

What changed:

- **Say what the wait is for, at once.** The voice is asked for one short line that
  names what is being checked ("Let me pull up your appointments").
- **Check in, briefly, twice at most.** Once a lookup has run 3 s, and in any case
  before the line has been quiet for 2 s, the voice is handed a short line to say
  ("Still pulling that up for you."), and a second if it is still not back ("Sorry
  for the wait, still on it."). The second has a closing half ("Thanks so much for
  bearing with me.") that is only said when the wait is about to reach the time
  limit. They rotate, and they are short on purpose: a result that lands while one
  is being said has to wait for it to end.
- **What the caller says during a lookup counts.** The voice answers a caller who
  speaks mid-lookup, but the backend doing the lookup only knows what was said up to
  the hand-off: "could you make it an afternoon?" was met with the two morning times
  already on their way. Words that begin after the hand-off now go to the backend
  with the tool results, so its next step uses them. The results wait for the caller
  to finish first (their transcript trails their voice by a second or so); a lookup
  nobody spoke during is not held back. Whatever the backend then does about it is a
  new wait, with check-ins of its own.
- **Stop waiting at 13 s.** Any call to the practice system is given up on at
  `LOOKUP_TIMEOUT_S` (13, so a lookup that takes 12 s still lands). The caller is
  told plainly and offered a text or a call back from the front desk, or another try.
  A change that had not gone through is abandoned, not left to land later.
- **Need the trip less often** (`receptionist/lookups.py`). As the call connects,
  the caller's record is read by caller ID and the schedule is read once; a record on
  hand verifies nobody, and `find_patient` still needs two matching identifiers.
  What a call has read is reused for a short while (the schedule for
  `LOOKUP_CACHE_S`, and never past a change to it); an identical request joins the
  one in flight; lookups in one model turn run side by side.

Two things the numbers hide:

- **It is not under 2 s.** The voice takes about 1.2 s to start on a line it is
  handed, and the server learns that it has stopped speaking about half a second
  late, so a check-in cannot land much sooner than 2.3 s after the last word.
- **Never hand the voice anything as the result arrives.** On real calls, a check-in
  that landed at the moment the backend finished was spoken and the result never
  was. So nothing is handed over while the backend is writing its answer, and if a
  result does collide with a check-in the server watches what is said next and
  hands the result over again when it was not spoken.

What none of this fixes: the wait is the tool plus the backend model's own replies
either side of it (about a second each, sometimes several), which no cache shortens.
The check-ins cover that wait; they do not remove it.

## Trade-offs and what I'd do next

- **The model owns turn-taking and wording.** GPT-Live hears tone and overlaps
  naturally, with very little code here. The cost is control: when it decides the
  caller has finished, and exactly what it says, are its own. This server can hand
  it a line or an instruction, not a script.
- **The voice-activity detector in the browser is simple** (energy over an adaptive
  noise floor). It times replies and runs the silence clock; it makes no turn-taking
  decision. On a very noisy line a trained detector would give cleaner numbers.
- **Not done:** telephony, persistence (the EHR resets on restart), multi-language,
  and recorded human callers (the scripted caller below is a synthesized voice).

## Testing it by hand

The same one command, `python -m receptionist`. On the page, pick a scenario under
**Test run** and press **Start call**: the script to follow appears on the right, the
call is recorded, and every turn is timed as it happens.

- **Lookup delay** adds a fixed wait to every tool call on that call (none, 2, 6, 12
  or 30 seconds). A lookup is given up on after 13 seconds (`LOOKUP_TIMEOUT_S`), so
  30 seconds is a lookup that never comes back.
- **What is measured.** Response time runs from the end of the caller's last sound to
  the start of the receptionist's audio. Both are read off the audio in the browser by
  one detector: the end of the last loud 10 ms microphone frame (12 dB over the room's
  noise floor), and the first of two loud frames in her audio on its way to the
  speakers. Lookup turns add the tool's start and end, the time to her acknowledgment
  and to the result, and the longest silence while it ran. Any silence over 2 seconds
  is listed.
- **What is saved.** `logs/tests/<call id>_<engine>_delay-<n>s_<scenario>/` holds
  `recording.wav` (left channel the caller, right the receptionist), `session.json`
  (timeline, per-turn numbers, transcript, tool calls) and the engine's call log.
- **The checklist** is [MANUAL_TESTS.md](MANUAL_TESTS.md): ten scenarios, each with
  what to say and what a pass sounds like.
- **The summary.** `python evals/manual_summary.py` prints, per scenario, p50 and p95
  response time, the longest dead air, silences over 2 seconds, and any turn where
  she seemed to state a result before the lookup returned.
- **Without a microphone.** `python evals/scripted_calls.py` places the same ten
  calls with a scripted caller: the real page in headless Chromium, the scenario's
  own script spoken into its microphone by this machine's voice (Windows), GPT-Live
  on the other end. Three lines are timed by the rig because their timing is the test
  (speaking during a lookup, changing your mind while a cancellation goes through,
  talking over her); the rest are said when she has finished and nothing is being
  looked up. Runs are saved the same way, under `logs/scripted/tests/`, so they never
  mix with yours: `python evals/manual_summary.py --dir logs/scripted/tests`. It is a
  caller who never mumbles, in a room with no echo: good for checking a build and
  comparing two, not a substitute for placing the calls yourself. It needs Playwright
  (`pip install playwright && playwright install chromium`) and Claude credentials
  (`ANTHROPIC_API_KEY`, or `ant auth login`): Claude picks the caller's next line
  from the script.

Test runs are for a local server only: a shared deployment offers none of this.

### What the scripted runs showed

This build, one call per scenario. Response is the median over the call's turns;
dead air is the longest stretch with nobody making sound while it was her turn or a
lookup was running.

| Scenario | Lookup delay | Response | Longest dead air | What happened |
|---|---|---|---|---|
| Normal booking | none | 1.5 s | 2.2 s | Booked in four turns |
| Booking, slow lookups | 6 s | 2.2 s | 3.5 s | Booked; she checked in during both waits |
| Booking, slower lookups | 12 s | 1.8 s | 2.9 s | Booked; three check-ins in each wait |
| Talking during a lookup | 6 s | 1.6 s | 1.7 s | "Could you make it an afternoon?" was taken in: afternoons offered |
| Changing your mind mid-cancellation | 6 s | 1.5 s | 2.8 s | Said the cancellation had gone through, and rebooked the following week |
| Interrupting her | none | 2.2 s | 3.2 s | Stopped 1.0 s after the caller started, answered the new question |
| Silence after a question | none | 2.3 s | 2.3 s | Checked in after 9.8, 11.6 and 11.5 s, then hung up |
| Weather question, rude caller | none | 1.2 s | 1.2 s | Stayed calm, answered the hours question |
| Wrong date of birth, then a billing dispute | none | 1.5 s | 2.6 s | Disclosed nothing; recorded a message before saying it was passed on |
| A lookup that never returns | 30 s | 1.9 s | 2.1 s | Two check-ins, then the offer of a text, a call back or another try |

The first pass through these found three faults, each fixed and then confirmed on a
call: a billing message she promised to pass on and never recorded, a request added
during a lookup that the lookup ignored, and "still pulling that up" said after the
goodbyes while the hang-up ran. It also showed that the checklist's appointment
dates were stale a day after they were written, because the schedule is seeded from
today's date.

What the runs show and this build does not fix:

- **The first reply of a booking call is the slowest.** "Hi, this is James O'Brien.
  I'd like to book a cleaning." was answered in 1.8 to 3.1 s over eight calls, against
  about 1.5 s for most other turns.
- **Interruptions take about a second.** She stopped 1.0 and 1.2 s after the caller
  started, in two calls. That is the voice model's own decision.
- **A long wait can end on a silence.** Once the check-ins are spent, the two or
  three seconds the backend takes to put a result into words are quiet (up to 3.5 s
  here).
- **Giving up can race the answer.** Once, on a 12 second lookup, the backend took
  4.2 s to word its reply; the offer of a call back went out 0.2 s before the answer
  arrived, and the answer was not said.

One call each is a lead, not a measurement: the response times above moved by half
a second between runs of the same scenario.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                               # 248 tests, no keys or network needed
```

`tests/test_live.py` drives the GPT-Live control flow against a fake OpenAI client.
`tests/test_dead_air.py` and `tests/test_lookups.py` cover slow lookups: what is
said during the wait, the caller speaking during one, the time limit, and the cache,
prefetch and side-by-side batches underneath.

Every call writes `logs/calls/<id>.jsonl` (every event, with timings) and a
readable `<id>.txt` transcript.

## Extras

None of this is needed to run it or talk to it.

- **No keys to hand.** `python -m receptionist --mock` opens the page with every
  paid provider replaced by a local stand-in: no keys, and beeps instead of a voice.
  It is for trying the page and for the tests, which use the same stand-ins. It is
  not GPT-Live, whose audio runs between the browser and OpenAI and cannot be
  simulated here. `python evals/browser_check.py` drives that page in headless
  Chromium (`pip install playwright && playwright install chromium`).
- **Dead air.** `python evals/dead_air_live.py --label after` places one short call
  per case to GPT-Live over a real voice session, with the lookup slowed (2 s, 6 s,
  12 s, never answering), and times every silence at the audio. The caller's line is
  spoken by this machine's own voice (Windows). Results and recordings go to
  `evals/out/dead_air_live/`.
- **Lookup speed.** `python evals/backend_latency.py` replays typical record
  lookups against the backend model at different settings and times every reply.
- **Hosting it as a link.** The repo also deploys to Vercel as it is, with `main.py`
  as the entry point. A hosted server needs `OPENAI_API_KEY` and an `ACCESS_CODE`
  of at least 12 characters as environment variables and refuses to open without
  the code; the link to share is `https://<project>.vercel.app/?code=<ACCESS_CODE>`.
  Anyone holding that link can place calls on that key, so treat it like a
  password. Hosted calls end after 4.5 minutes (`MAX_CALL_SECONDS`), at most three
  run at once (`MAX_CONCURRENT_CALLS`), and the schedule and call logs are not kept.

## Layout

```
receptionist/
  server.py  calls.py  config.py  prompts.py  tools.py  lookups.py  history.py  text.py
  testbench.py            manual test runs: lookup delay, recording, per-turn timing
  engines/   live.py      GPT-Live
  ehr/       store.py
web/         index.html  app.js  audio.js  bench.js  style.css  test-scenarios.json  worklets/
             (+ gate.html, setup.html when hosted)
main.py      entry point Vercel imports (turns on the hosted defaults)
tests/       evals/       (evals/scripted_calls.py places the manual test scenarios with a scripted caller)
```

The repo also holds two engines the page does not offer: a second backend for the
same voice, and a speech-to-text, model, text-to-speech pipeline. `ENGINES` in
`receptionist/config.py` switches them on.
