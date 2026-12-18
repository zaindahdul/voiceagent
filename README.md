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
cp .env.example .env                 # then add the key
python -m receptionist
```

The page opens at <http://localhost:8000>. Press **Start call** and talk. Headphones
give the cleanest interruptions; open speakers work too.

One key, in `.env`: `OPENAI_API_KEY`, for a project with access to `gpt-live-1.1`.
The page says so if it is missing. If port 8000 is taken, use `--port 8001`.

**Things to try:** interrupt her mid-sentence; change your mind halfway through
booking; give a wrong date of birth; say "hold on, let me check my calendar" and go
quiet; ask for medical advice; press **Collide next booking** and then accept a
time. The side column shows the patients you can play, the live schedule, and the
response time for each turn.

## Approach

Built around the three things that matter most on a call:

- **Latency.** The voice model answers conversational turns itself, and practice
  facts live in its prompt, so common questions never wait on a lookup. Lookups go
  to `gpt-6-luna` at low reasoning effort with the tools run in-process, and the
  backend verifies the caller and searches for times in one step, not two. Measured
  at the audio, from the caller's last sound to her first: about 1.5 s on most turns.
- **Personality.** One persona, written as behaviour rather than adjectives: short
  turns, one question at a time, at most two appointment options, dates said the way
  people say them, read-backs for names and numbers, a little warmth, no scripted
  cheer. She says plainly that she is an AI when asked.
- **Improvisation.** Mostly the prompt's job (what to do off-script, and what is not
  hers to handle), backed by tools that return *what to say next* when something
  fails: a failed verification says which detail to ask for, a lost slot returns
  alternatives.

## Architecture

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

- **Audio never touches this server.** The browser talks to OpenAI over WebRTC. The
  server attaches a second, control-only connection to the same session and does
  everything else there: runs the tools the backend model asks for, relays captions,
  nudges, hangs up. A phone deployment has the same shape with SIP in place of the
  browser.
- **Prompts are split the way GPT-Live wants.** A short voice prompt (persona,
  interruption and delegation policy, practice facts it can answer without a lookup)
  and a backend prompt (verification, booking procedure, tools, what to hand back).
- **Tools are defined once**, each with its name, description, JSON schema and
  handler. One rule is enforced in code, not in a prompt: nothing on a patient's
  record is readable or changeable until two identifiers match on this call. The EHR
  is a stand-in, so swapping in real tools means re-pointing those handlers.

## Interruptions, silence and slow lookups

- **Interruptions are the voice model's own.** It listens while it speaks and stops
  when the caller talks over it.
- **Nudging is this server's.** After 8 s of silence a gentle, in-context check-in;
  then "are you still there?"; then a goodbye and hang-up. "Hold on a second" buys
  25 s. The clock runs only while nobody is speaking and no lookup is in flight.
- **A slow lookup is covered, not left silent.** She says what she is checking at
  once, checks in briefly (twice at most) so the line is never quiet for much more
  than two seconds, and gives up at 13 s with an offer of a text, a call back or
  another try. With a 12 s lookup the longest silence went from 12.9 s to 2.4 s.
- **What the caller says during a lookup counts.** Words added mid-lookup ("could
  you make it an afternoon?") go to the backend with the tool results, so the answer
  reflects them.

## Trade-offs and limits

- **The model owns turn-taking and wording.** GPT-Live hears tone and overlaps
  naturally, with very little code here. The cost is control: when it decides the
  caller has finished, and exactly what it says, are its own. This server can hand
  it a line or an instruction, not a script.
- **Measured limits.** Over scripted runs of ten scenarios: the first reply of a
  booking call took 1.8 to 3.1 s; she took about a second to stop when interrupted;
  a long wait can end on two to three seconds of silence while the backend words its
  result; and once, on a 12 s lookup, the offer of a call back went out just before
  a good answer arrived.
- **Not done:** telephony, persistence (the EHR resets on restart), multi-language,
  and recorded human callers (the scripted caller is a synthesized voice).

## Testing

```bash
pip install -r requirements-dev.txt
pytest                               # 248 tests, no keys or network needed
```

- **By hand.** Pick a scenario under **Test run** on the page: the call is recorded
  and every turn is timed. [MANUAL_TESTS.md](MANUAL_TESTS.md) has ten scenarios, each
  with what to say and what a pass sounds like.
- **Without a microphone.** `python evals/scripted_calls.py` places the same ten
  calls through the real page with a scripted caller.

[NOTES.md](NOTES.md) has the detail: how slow lookups are handled and measured, the
results of the scripted runs, the other eval scripts, and hosting it as a link.

## Layout

```
receptionist/
  server.py  calls.py  config.py  prompts.py  tools.py  lookups.py  history.py  text.py
  testbench.py            manual test runs: lookup delay, recording, per-turn timing
  engines/   live.py      GPT-Live
  ehr/       store.py
web/         index.html  app.js  audio.js  bench.js  style.css  test-scenarios.json  worklets/
main.py      entry point for the hosted version
tests/       evals/
```
