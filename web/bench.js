// Test runs: pick a scenario, record the call, and time it the same way on every engine.
//
// The page already watches two signals for sound starting and stopping: the caller's
// microphone and the receptionist's audio. On a test run those edges are also sent to
// the server, which puts them on one timeline with the tool calls and works out each
// turn (receptionist/testbench.py). This file only collects, records and displays.
import { AGENT_SOUND, VoiceDetector, toPageTime } from "/static/audio.js";

const $ = (id) => document.getElementById(id);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

const REMEMBERED = "receptionist-test-run";
const RECORDING_RATE = 24000; // samples a second: plenty for speech, about 6 MB a minute as a WAV file
let offered = null; // what the server offers (config.test); null where test runs are switched off

const scenarioChosen = () => (offered ? offered.scenarios.find((s) => s.id === $("test-scenario").value) : null);

function status(text) {
  $("test-status").textContent = text || "";
  window.testRun = { ...(window.testRun || {}), status: text || "" };
}

// ---------------------------------------------------------------------------
// The panel: which scenario, how slow the lookups are, and what to say
// ---------------------------------------------------------------------------

export function initTestPanel(config) {
  offered = config.test;
  if (!offered) return;
  const scenario = $("test-scenario");
  const delay = $("test-delay");
  scenario.replaceChildren(new Option("Off (an ordinary call)", ""), ...offered.scenarios.map((s) => new Option(s.title, s.id)));
  delay.replaceChildren(...offered.delays.map((d) => new Option(d.label, String(d.seconds))));
  try {
    const last = JSON.parse(localStorage.getItem(REMEMBERED) || "{}");
    if (offered.scenarios.some((s) => s.id === last.scenario)) scenario.value = last.scenario;
    if (offered.delays.some((d) => String(d.seconds) === last.delay)) delay.value = last.delay;
  } catch (_) {
    /* nothing remembered */
  }
  const remember = () => {
    try {
      localStorage.setItem(REMEMBERED, JSON.stringify({ scenario: scenario.value, delay: delay.value }));
    } catch (_) {
      /* private browsing */
    }
  };
  scenario.addEventListener("change", () => {
    const chosen = scenarioChosen();
    if (chosen && chosen.delay_s != null) delay.value = String(chosen.delay_s); // each scenario has its own delay
    showScenario();
    remember();
  });
  delay.addEventListener("change", remember);
  $("test-controls").hidden = false;
  showScenario();
}

function list(tag, items) {
  const node = el(tag);
  for (const item of items || []) node.append(el("li", "", item));
  return node;
}

function showScenario() {
  const chosen = scenarioChosen();
  $("test-card").hidden = !chosen;
  $("latency-card").hidden = Boolean(chosen); // the test card's table takes its place
  $("test-delay").disabled = !chosen || $("test-scenario").disabled;
  if (!chosen) return;
  $("test-title").textContent = chosen.title;
  const script = $("test-script");
  script.replaceChildren();
  if (chosen.note) script.append(el("p", "test-note", chosen.note));
  if (chosen.play) script.append(el("p", "", "Play: " + chosen.play));
  if (chosen.say) script.append(el("h3", "", "Say"), list("ol", chosen.say));
  if (chosen.pass) script.append(el("h3", "", "Pass sounds like"), list("ul", chosen.pass));
  if (chosen.page) script.append(el("p", "muted", "On this page: " + chosen.page));
  if (!chosen.say) script.append(el("p", "muted", "No script: say whatever you like. The call is recorded and timed the same way."));
}

function setBusy(busy) {
  if (!offered) return;
  $("test-scenario").disabled = busy;
  $("test-delay").disabled = busy || !scenarioChosen();
}

// ---------------------------------------------------------------------------
// The table
// ---------------------------------------------------------------------------

const ms = (value) => Math.round(value).toLocaleString() + " ms";
const seconds = (value) => (value / 1000).toFixed(1) + " s";
const clock = (t) => Math.floor(Math.max(0, t) / 60) + ":" + String(Math.floor(Math.max(0, t) % 60)).padStart(2, "0");

function lookupLines(lookup) {
  const tools = lookup.tools.map((tool) => {
    if (tool.cancelled) return tool.name + " (cancelled)";
    if (tool.ms == null) return tool.name + " (running\u2026)";
    return tool.name + " " + seconds(tool.ms) + (tool.ok === false ? " \u26A0" : "");
  });
  const lines = ["Lookup: " + tools.join(", ")];
  const timing = [];
  timing.push(lookup.ack_ms != null ? "ack " + ms(lookup.ack_ms) : "no acknowledgment before it returned");
  if (lookup.result_ms != null) timing.push("result " + (lookup.result_approximate ? "~" : "") + seconds(lookup.result_ms));
  else if (!lookup.running) timing.push("no result spoken yet");
  lines.push(timing.join(" \u00B7 "));
  let silence = "Longest silence: " + seconds(lookup.longest_silence_ms) + " while it ran";
  if (lookup.result_ms != null) silence += " \u00B7 " + seconds(lookup.longest_silence_to_result_ms) + " before the result";
  lines.push(silence);
  return lines;
}

function turnRow(turn, recordingStart) {
  const row = el("tr");
  let response = "\u2013";
  if (turn.response_ms != null) response = ms(turn.response_ms);
  else if (turn.no_reply) response = "no reply";
  else if (turn.waiting_ms != null) response = "waiting " + seconds(turn.waiting_ms);
  const detail = el("td", "detail");
  const add = (text, className) => detail.append(el("div", className || "", text));
  if (turn.lookup) lookupLines(turn.lookup).forEach((line) => add(line));
  if (turn.barge_in_ms != null) add("You spoke over her: she stopped in " + ms(turn.barge_in_ms) + ".");
  if (turn.overlaps) add("She started while you were still speaking (" + turn.overlaps + "\u00D7) before this answer.");
  if (turn.early_result) add("\u26A0 Possible result before " + turn.early_result.before + " returned: \u201C" + turn.early_result.text + "\u201D", "flag");
  if (turn.no_reply) add("\u26A0 The call ended before she answered.", "flag");
  row.append(el("td", "when", turn.n + "  \u00B7  " + clock(turn.eos - recordingStart)), el("td", "response", response), detail);
  if (turn.response_ms == null) row.classList.add("open");
  return row;
}

const WAITING_ON = { lookup: "waiting on the lookup", agent: "waiting on her", caller: "waiting on you" };

function silenceRow(silence, recordingStart) {
  let text = clock(silence.start - recordingStart) + "  \u00B7  " + seconds(silence.ms) + (silence.ongoing ? " so far" : "") + "  \u00B7  " + WAITING_ON[silence.waiting_on];
  if (silence.waiting_on === "caller" && silence.ended_by === "agent") text += ", then she spoke";
  return el("li", silence.waiting_on === "caller" ? "" : "dead", text);
}

function render(msg) {
  window.testRun = { ...(window.testRun || {}), last: msg };
  const recordingStart = msg.recording_starts_at_s || 0; // times are shown as positions in the recording
  $("test-turns").replaceChildren(...msg.turns.map((turn) => turnRow(turn, recordingStart)));
  $("test-results").hidden = false;
  $("test-no-turns").hidden = msg.turns.length > 0;
  const s = msg.summary;
  $("test-summary").textContent = s.response_p50_ms == null
    ? ""
    : "Response: median " + ms(s.response_p50_ms) + ", 95th percentile " + ms(s.response_p95_ms) + " over " + s.responses_ms.length + " turn" + (s.responses_ms.length === 1 ? "" : "s") + "  \u00B7  longest dead air " + seconds(s.longest_dead_air_ms);
  $("test-silences").replaceChildren(...msg.silences.map((silence) => silenceRow(silence, recordingStart)));
  $("test-silences-head").hidden = !msg.silences.length;
}

// ---------------------------------------------------------------------------
// One test call
// ---------------------------------------------------------------------------

/** 16-bit stereo PCM pieces (ArrayBuffers) as a WAV file. */
function wavFile(pieces, rate) {
  const bytes = pieces.reduce((total, piece) => total + piece.byteLength, 0);
  const header = new DataView(new ArrayBuffer(44));
  const text = (at, word) => [...word].forEach((letter, i) => header.setUint8(at + i, letter.charCodeAt(0)));
  text(0, "RIFF");
  header.setUint32(4, 36 + bytes, true);
  text(8, "WAVEfmt ");
  header.setUint32(16, 16, true); // size of the format block
  header.setUint16(20, 1, true); // PCM
  header.setUint16(22, 2, true); // channels
  header.setUint32(24, rate, true);
  header.setUint32(28, rate * 4, true); // bytes a second
  header.setUint16(32, 4, true); // bytes a frame
  header.setUint16(34, 16, true); // bits a sample
  text(36, "data");
  header.setUint32(40, bytes, true);
  return new Blob([header, ...pieces], { type: "audio/wav" });
}

/** Stands in when test runs are off, so the call code needs no conditions. */
const NO_TEST = { options: undefined, watch() {}, setAgentStream() {}, async watchPlayer() {}, begin() {}, onServer() {}, end: () => setBusy(false) };

export function startTestRun(call) {
  const chosen = scenarioChosen();
  if (offered) setBusy(true); // the choice is fixed for the length of the call
  return chosen ? new TestRun(call, chosen) : NO_TEST;
}

class TestRun {
  constructor(call, scenario) {
    this.call = call;
    this.options = { scenario: scenario.id, delay_s: Number($("test-delay").value) }; // sent with the call's start message
    this.cleanup = [];
    this.chunks = [];
    this.filledMs = 0; // silence put back where the browser's recorder had stalled
    $("test-results").hidden = true;
    status("Connecting\u2026");
  }

  send(fields) {
    // `sent` lets the server line this page's clock up with its own.
    this.call.send({ type: "bench", sent: performance.now(), ...fields });
  }

  /** Pass on the edges one of the page's sound detectors reports: when sound began, and its last loud moment. */
  watch(detector, who) {
    const port = detector.node.port;
    const listener = ({ data }) => {
      if (data.type !== "vad") return;
      if (data.event === "start") this.send({ edges: [{ who, event: "start", at: toPageTime(detector.ctx, data.time) }] });
      else if (data.event === "end") this.send({ edges: [{ who, event: "end", at: toPageTime(detector.ctx, data.lastLoud) }] });
    };
    port.addEventListener("message", listener);
    this.cleanup.push(() => port.removeEventListener("message", listener));
  }

  /** Cascade: the receptionist's audio is played by this page. Put the same detector on it that GPT-Live's audio gets. */
  async watchPlayer(player) {
    try {
      await player.ctx.audioWorklet.addModule("/static/worklets/voice-capture.js");
      const detector = new VoiceDetector(player.ctx, player.node, {}, AGENT_SOUND);
      this.watch(detector, "agent");
      this.cleanup.push(() => detector.close());
      const tap = player.ctx.createMediaStreamDestination();
      player.node.connect(tap);
      this.setAgentStream(tap.stream);
    } catch (error) {
      status("Could not listen to the receptionist's audio: " + error.message);
    }
  }

  /** The receptionist's audio as a stream, for the right-hand channel of the recording. */
  setAgentStream(stream) {
    this.agentStream = stream;
    if (this.merger) this.connectAgent();
  }

  connectAgent() {
    if (this.agentConnected) return;
    this.agentConnected = true;
    this.recordingContext.createMediaStreamSource(this.agentStream).connect(this.merger, 0, 1);
  }

  /** The call is up: start recording (left channel the microphone, right channel the receptionist). */
  begin(ready) {
    this.callId = ready.call_id;
    const info = { user_agent: navigator.userAgent, input_context_rate: this.call.ctx.sampleRate };
    const micTrack = this.call.mic.getAudioTracks()[0];
    const mic = micTrack && micTrack.getSettings ? micTrack.getSettings() : {};
    for (const key of ["echoCancellation", "noiseSuppression", "autoGainControl", "sampleRate", "latency"]) {
      if (mic[key] !== undefined) info["mic_" + key] = mic[key];
    }
    for (const [name, context] of [["input", this.call.ctx], ["output", this.call.player ? this.call.player.ctx : this.call.ctx]]) {
      if (typeof context.baseLatency === "number") info[name + "_base_latency_ms"] = Math.round(context.baseLatency * 1000);
      if (typeof context.outputLatency === "number") info[name + "_output_latency_ms"] = Math.round(context.outputLatency * 1000);
    }
    this.send({ info });
    this.record(RECORDING_RATE)
      .catch(() => this.record()) // a browser that will not mix sample rates: record at its own
      .then(() => status("Recording. Lookups are delayed by " + this.options.delay_s + " s."))
      .catch((error) => status("This browser could not record the call (" + error.message + "). Timings are still measured."));
  }

  /** A WAV file built in the page: it plays and seeks anywhere, and the two channels stay apart. */
  async record(rate) {
    if (this.recordingContext) this.recordingContext.close().catch(() => {});
    this.agentConnected = false;
    const context = (this.recordingContext = new AudioContext(rate ? { sampleRate: rate } : undefined));
    await context.audioWorklet.addModule("/static/worklets/recorder.js");
    if (this.ended) {
      context.close().catch(() => {}); // the call was over before the recorder had loaded
      return;
    }
    this.merger = context.createChannelMerger(2);
    context.createMediaStreamSource(this.call.mic).connect(this.merger, 0, 0);
    if (this.agentStream) this.connectAgent();
    const recorder = new AudioWorkletNode(context, "recorder", { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 2, channelCountMode: "explicit", channelInterpretation: "discrete" });
    let startedAt = 0; // wall clock, at the recording's first sample
    let frames = 0;
    recorder.port.onmessage = ({ data }) => {
      if (data.start !== undefined) {
        startedAt = data.wall;
        this.send({ info: { recording_started_at: toPageTime(context, data.start), recording_rate: context.sampleRate } });
        return;
      }
      // Keep the recording in step with the clock: where the browser stopped feeding the
      // recorder (it can, through a long silence), put the missing time back as silence.
      const due = Math.round(((data.wall - startedAt) / 1000) * context.sampleRate);
      const missing = Math.min(due - frames - data.pcm.byteLength / 4, context.sampleRate * 600);
      if (missing > context.sampleRate * 0.15) {
        this.chunks.push(new ArrayBuffer(missing * 4));
        frames += missing;
        this.filledMs += (missing / context.sampleRate) * 1000;
        this.send({ info: { recording_filled_ms: Math.round(this.filledMs) } }); // so the saved session says so
      }
      this.chunks.push(data.pcm);
      frames += data.pcm.byteLength / 4;
    };
    const sink = context.createGain(); // a worklet only runs while it leads to the output
    sink.gain.value = 0;
    this.merger.connect(recorder).connect(sink).connect(context.destination);
    // A context that has output nothing but silence for 30 seconds can be moved to a slower
    // clock (headless Chromium does it, and then loses a third of the audio). An inaudible
    // constant on the output keeps it on the real one.
    const awake = context.createConstantSource();
    awake.offset.value = 1e-5;
    awake.connect(context.destination);
    awake.start();
    if (context.state === "suspended") await context.resume();
    this.recorder = recorder;
  }

  onServer(msg) {
    render(msg);
  }

  end() {
    if (this.ended) return;
    this.ended = true;
    for (const undo of this.cleanup) {
      try {
        undo();
      } catch (_) {
        /* already torn down */
      }
    }
    setBusy(false);
    if (!this.callId) status(""); // the call never connected
    else if (!this.recorder) status("The call was not recorded.");
    else this.save();
  }

  async save() {
    const rate = this.recordingContext.sampleRate;
    this.recorder.port.onmessage = null;
    this.recordingContext.close().catch(() => {});
    if (!this.chunks.length) {
      status("Nothing was recorded.");
      return;
    }
    const blob = wavFile(this.chunks, rate);
    status("Saving the recording\u2026");
    try {
      const response = await fetch("/api/test/recording/" + this.callId, { method: "PUT", headers: { "Content-Type": blob.type }, body: blob });
      if (!response.ok) throw new Error("the server answered " + response.status);
      const saved = (await response.json()).saved;
      status("Saved in " + saved.replace(/[\\/][^\\/]+$/, "") + " (recording, session.json and the call log).");
    } catch (error) {
      status("The recording could not be saved: " + error.message);
    }
  }
}
