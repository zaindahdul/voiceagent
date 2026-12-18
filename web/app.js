// The test bench page: starts calls, renders what happens, measures response time.
import { AGENT_SOUND, LatencyMeter, PcmPlayer, VoiceDetector, createInputContext, openMicrophone } from "/static/audio.js";
import { initTestPanel, startTestRun } from "/static/bench.js";

const $ = (id) => document.getElementById(id);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

let config = null;
let engine = null;
let call = null;
const latencies = []; // { ms, notes }
const scheduleSeen = new Map();
const t0 = performance.now();

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function setStatus(state, text) {
  $("status").dataset.state = state;
  $("status-text").textContent = text;
}

function banner(text, kind) {
  const node = $("banner");
  node.hidden = !text;
  node.textContent = text || "";
  node.dataset.kind = kind || "info";
}

function setFloor(state) {
  const labels = { idle: "Idle", listening: "Listening", thinking: "Thinking", working: "Looking it up", speaking: "Speaking" };
  $("floor").dataset.state = state;
  $("floor").textContent = labels[state] || state;
}

function log(message, level) {
  const row = el("div", level === "error" ? "error" : "");
  const stamp = el("time", "", ((performance.now() - t0) / 1000).toFixed(1) + "s");
  row.append(stamp, document.createTextNode(message));
  $("log").prepend(row);
}

const ENGINE_NAMES = { live: "GPT-Live", "live-claude": "GPT-Live + Claude", cascade: "Cascade" };
// Mock mode runs stand-in providers, so the engine is named for what the caller gets.
const nameOf = (id) => (config.mock && id === "cascade" ? "Simulated" : ENGINE_NAMES[id] || id);
const engineName = (item) => (ENGINE_NAMES[item.id] ? nameOf(item.id) : item.label);

// One line on what an engine is, or on what it still needs before it can place a call.
function describeEngine(item) {
  if (!item.ready) {
    if (config.mock) return engineName(item) + " is not available in mock mode: its audio runs straight between the browser and OpenAI.";
    return engineName(item) + " needs " + item.missing.join(" and ") + " in " + config.keys_location + ".";
  }
  if (config.mock) return "Stand-in providers: no keys needed, and beeps instead of a voice.";
  const details = {
    live: "OpenAI's full-duplex voice model. Lookups are delegated to " + config.models.live_backend + ".",
    "live-claude": "OpenAI's full-duplex voice model. Lookups are delegated to " + config.models.claude + ".",
    cascade: "Speech-to-text, then " + config.models.claude + ", then an ElevenLabs voice. Turn-taking is handled by this app.",
  };
  return details[item.id] || item.label;
}

function renderEngines() {
  const box = $("engines");
  box.replaceChildren();
  for (const item of config.engines) {
    const button = el("button", "engine", engineName(item));
    button.type = "button";
    button.setAttribute("role", "radio");
    button.dataset.engine = item.id;
    button.setAttribute("aria-disabled", String(!item.ready));
    button.title = describeEngine(item);
    button.addEventListener("click", () => {
      if (item.ready && !call) selectEngine(item.id);
      else if (!item.ready) $("engine-hint").textContent = describeEngine(item);
    });
    box.append(button);
  }
  const firstReady = config.engines.find((item) => item.ready);
  selectEngine(firstReady ? firstReady.id : null);
  renderSetup(!firstReady);
}

function selectEngine(id) {
  engine = id;
  for (const button of $("engines").children) button.setAttribute("aria-checked", String(button.dataset.engine === id));
  $("call").disabled = !id;
  const item = config.engines.find((candidate) => candidate.id === id);
  $("engine-hint").textContent = item ? describeEngine(item) : "";
}

// With no keys at all the Start button can do nothing, so say what to do instead.
function renderSetup(needed) {
  const box = $("setup");
  box.hidden = !needed;
  if (!needed) return;
  const list = el("ul");
  for (const item of config.engines) {
    const row = el("li");
    row.append(el("strong", "", engineName(item)), el("span", "muted", "needs " + item.missing.join(" and ")));
    list.append(row);
  }
  const how = el("p");
  if (config.hosted) {
    how.append("Add them to " + config.keys_location + ", then redeploy.");
  } else {
    how.append("Put a key in ", el("code", "", ".env"), " in the project folder, then stop the server and start it again.");
  }
  const why = config.engines.length > 1 ? "The page is running, but no engine has the keys it needs yet. One engine is enough." : "The page is running, but it cannot place a call without the key below.";
  box.replaceChildren(el("h2", "", "Add an API key to place a call"), el("p", "muted", why), list, how);
  if (!config.hosted) {
    const mock = el("p", "muted");
    mock.append("No keys to hand? ", el("code", "", "python -m receptionist --mock"), " runs the whole page with simulated voices.");
    box.append(mock);
  }
  $("transcript").querySelector(".empty").textContent = "Nothing to call yet. Once the key is in place, start a call here and say hello.";
}

const WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

// "1988-03-14" -> "Mar 14, 1988": the way a caller would say it.
function shortDate(iso) {
  const parts = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso || "");
  return parts ? MONTHS[parts[2] - 1] + " " + Number(parts[3]) + ", " + parts[1] : iso;
}

// "2026-12-21T13:00-08:00" -> "Mon Dec 21, 1 PM". Read off the practice's own clock
// as written, so the time shown does not depend on this computer's time zone.
function shortWhen(start, fallback) {
  const parts = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(start || "");
  if (!parts) return fallback;
  const [year, month, day, hour, minute] = parts.slice(1).map(Number);
  const weekday = WEEKDAYS[new Date(Date.UTC(year, month - 1, day)).getUTCDay()];
  const time = (hour % 12 || 12) + (minute ? ":" + String(minute).padStart(2, "0") : "") + (hour < 12 ? " AM" : " PM");
  return weekday + " " + MONTHS[month - 1] + " " + day + ", " + time;
}

function renderCast(patients) {
  $("cast").replaceChildren(
    ...patients.map((p) => {
      const row = el("tr");
      row.append(el("td", "", p.name), el("td", "", "born " + shortDate(p.date_of_birth)), el("td", "", p.phone));
      return row;
    }),
  );
  const select = $("caller");
  const previous = select.value;
  select.replaceChildren(new Option("Unknown number", ""));
  const seen = new Set();
  for (const p of patients) {
    if (seen.has(p.phone)) continue;
    seen.add(p.phone);
    const sharing = patients.filter((other) => other.phone === p.phone).map((other) => other.name.split(" ")[0]);
    select.append(new Option(p.phone + "  (" + sharing.join(" / ") + ")", p.phone));
  }
  select.value = previous;
}

function renderSchedule(ehr) {
  const firstLook = scheduleSeen.size === 0; // nothing to compare with yet, so nothing has "changed"
  const rows = ehr.appointments.map((a) => {
    const row = el("tr", a.status === "cancelled" ? "cancelled" : "");
    const signature = a.when + "|" + a.status + "|" + a.provider;
    if (!firstLook && scheduleSeen.get(a.appointment_id) !== signature) row.classList.add("changed");
    scheduleSeen.set(a.appointment_id, signature);
    const when = el("td", "", shortWhen(a.start, a.when));
    when.title = a.when;
    if (a.status === "cancelled") when.append(el("span", "tag", "cancelled"));
    const provider = el("td", "", a.provider.split(",")[0]);
    provider.title = a.provider;
    row.append(when, el("td", "", a.patient), el("td", "", a.description), provider);
    return row;
  });
  $("schedule").replaceChildren(...rows);
  $("messages").replaceChildren(
    ...ehr.messages.map((m) =>
      el("div", "msg", "Message from " + m.caller_name + " (" + m.urgency + ", " + m.callback_number + "): " + m.message),
    ),
  );
  renderCast(ehr.patients);
}

const bubbles = new Map();

// The conversation follows new lines down the page, unless the reader has scrolled up to look back.
function followTranscript(change) {
  const box = $("transcript");
  const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
  change(box);
  if (atEnd) box.scrollTop = box.scrollHeight;
}

function addToTranscript(node) {
  followTranscript((box) => {
    const empty = box.querySelector(".empty");
    if (empty) empty.remove();
    box.append(node);
  });
}

function caption(msg) {
  followTranscript(() => writeCaption(msg));
}

function writeCaption(msg) {
  let bubble = bubbles.get(msg.id);
  if (!bubble) {
    if (msg.dismissed && !msg.text) return;
    bubble = el("div", "bubble " + msg.role);
    bubble.append(el("span", "who", msg.role === "user" ? "Caller" : config.agent), el("span", "text"));
    bubbles.set(msg.id, bubble);
    addToTranscript(bubble);
  }
  const text = bubble.querySelector(".text");
  text.textContent = msg.mode === "append" ? text.textContent + msg.text : msg.text;
  bubble.classList.toggle("partial", msg.role === "user" && msg.final === false);
  const note = (label) => {
    if (!bubble.querySelector(".mark")) bubble.append(el("span", "mark", label));
  };
  if (msg.dismissed) {
    if (!msg.text) {
      bubble.remove();
      bubbles.delete(msg.id);
      return;
    }
    bubble.classList.add("dismissed");
    note("not treated as a turn");
  }
  if (msg.interrupted) note("\u2702 interrupted here; the rest was never spoken");
}

// A lookup or booking, shown in the conversation at the moment it happened:
// one line (what, outcome, how long), which opens to the full request and answer.
function toolRow(className, name, outcome, ms, detail) {
  const row = el("details", "tool " + className);
  const head = el("summary", "tool-head");
  head.append(el("span", "tool-name", name), el("span", "outcome", outcome), el("span", "ms", ms));
  row.append(head, el("pre", "", detail));
  addToTranscript(row);
}

function addTool(msg) {
  const outcome = msg.result.error
    ? "\u26A0 " + msg.result.error + ": " + (msg.result.message || "")
    : msg.result.status || (msg.result.slots ? msg.result.slots.length + " opening(s)" : "ok");
  const detail = "asked\n" + JSON.stringify(msg.args, null, 1) + "\n\nanswered\n" + JSON.stringify(msg.result, null, 1);
  toolRow(msg.ok ? "" : "failed", msg.name, outcome, Math.round(msg.ms) + " ms", detail);
}

function addDelegation(msg) {
  if (msg.phase === "start") {
    setFloor("working");
    log("Voice model handed the request to the " + (msg.target === "client" ? "Claude" : "GPT") + " backend.");
    return;
  }
  const answer = msg.result || "(no text)";
  toolRow("delegation", "backend answer", answer, (msg.ms == null ? "?" : msg.ms) + " ms", answer);
}

function renderLatency() {
  const values = latencies.map((entry) => entry.ms);
  const sorted = [...values].sort((a, b) => a - b);
  $("latency-last").textContent = values.length ? Math.round(values[values.length - 1]).toLocaleString() : "\u2013";
  $("latency-median").textContent = values.length ? Math.round(sorted[Math.floor(sorted.length / 2)]).toLocaleString() : "\u2013";
  $("latency-max").textContent = values.length ? Math.round(sorted[sorted.length - 1]).toLocaleString() : "\u2013";
  $("latency-count").textContent = String(values.length);
  $("latency-last").parentElement.classList.toggle("waiting", !values.length);

  const scale = Math.max(1500, ...values);
  const shown = latencies.slice(-24);
  const offset = latencies.length - shown.length;
  $("latency-bars").replaceChildren(
    ...shown.map((entry, i) => {
      const bar = el("div", "bar");
      bar.style.height = Math.max(3, (entry.ms / scale) * 100) + "%";
      bar.tabIndex = 0;
      const label = "Turn " + (offset + i + 1) + ": " + Math.round(entry.ms).toLocaleString() + " ms";
      bar.setAttribute("aria-label", label);
      const show = () => {
        const tip = $("tooltip");
        tip.textContent = label;
        tip.hidden = false;
        tip.style.left = bar.offsetLeft + bar.offsetWidth / 2 + "px";
        tip.style.top = bar.offsetTop + "px";
      };
      const hide = () => ($("tooltip").hidden = true);
      bar.addEventListener("mouseenter", show);
      bar.addEventListener("focus", show);
      bar.addEventListener("mouseleave", hide);
      bar.addEventListener("blur", hide);
      return bar;
    }),
  );
  $("latency-rows").replaceChildren(
    ...latencies.map((entry, i) => {
      const row = el("tr");
      row.append(el("td", "", String(i + 1)), el("td", "", Math.round(entry.ms).toLocaleString() + " ms"), el("td", "", entry.notes || ""));
      return row;
    }),
  );
}

function describeMetric(m) {
  const parts = [];
  if (m.turn_verdict) {
    // Why she took the caller's turn as finished, and how much silence that needed.
    const silence = m.turn_silence_ms != null ? " after " + m.turn_silence_ms + " ms of silence" : "";
    const by = m.turn_ended_by === "words" ? "turn ended on the caller's words" : "turn ended by the transcriber";
    parts.push(by + silence + " (" + m.turn_why + ")");
  }
  if (m.llm_first_text_ms != null) parts.push("model wrote first words in " + m.llm_first_text_ms + " ms");
  if (m.voice_first_audio_ms != null) parts.push("voice returned audio in " + m.voice_first_audio_ms + " ms");
  if (m.head_start_ms != null && m.head_start_ms > 20) parts.push("drafted " + m.head_start_ms + " ms before the turn ended");
  if (m.commit_to_audio_ms != null) parts.push("audio left " + m.commit_to_audio_ms + " ms after end of turn");
  return parts.join("; ");
}

// Why the microphone could not be opened, in words the caller can act on.
function describeMicError(error) {
  const name = (error && error.name) || "";
  if (!navigator.mediaDevices) return "The microphone is only available on an https or localhost address.";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Microphone access is needed to place a call. Allow it for this site in the browser and try again.";
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return "No microphone was found. Connect one, or choose one in the browser's site settings, and try again.";
  }
  if (name === "NotReadableError" || name === "AbortError") {
    return "The microphone could not be started. Another app may be using it: close that app and try again.";
  }
  return "The microphone could not be opened (" + (name || "unknown error") + "). Try Chrome or Edge with a working microphone.";
}

// ---------------------------------------------------------------------------
// A call
// ---------------------------------------------------------------------------

class Call {
  constructor(engineId, callerPhone) {
    this.engine = engineId;
    this.callerPhone = callerPhone;
    this.live = engineId !== "cascade";
    this.meter = new LatencyMeter();
    this.agentAudible = false;
    this.currentResponse = 0;
    this.pausedFor = 0;
    this.noPause = new Set();
    this.stopped = false;
    this.test = startTestRun(this); // records and times the call when a test scenario is picked; otherwise does nothing
  }

  get connected() {
    return Boolean(this.ws && this.ws.readyState === WebSocket.OPEN);
  }

  send(message) {
    if (this.connected) this.ws.send(JSON.stringify(message));
  }

  async start() {
    setStatus("connecting", "Connecting\u2026");
    try {
      this.mic = await openMicrophone();
    } catch (error) {
      throw new Error(describeMicError(error));
    }
    this.ctx = await createInputContext();
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    this.ws = new WebSocket(scheme + "://" + location.host + "/ws/call");
    this.ws.binaryType = "arraybuffer";
    await new Promise((resolve, reject) => {
      this.ws.addEventListener("open", resolve, { once: true });
      this.ws.addEventListener("error", () => reject(new Error("Could not reach the server.")), { once: true });
    });
    // One at a time, in order. Setting up playback after "ready" takes a moment, and audio
    // that arrived meanwhile (the start of the greeting) used to be dropped.
    let handled = Promise.resolve();
    this.ws.addEventListener("message", (event) => {
      handled = handled.then(() => this.onMessage(event)).catch((error) => log("A message from the server could not be handled: " + error.message, "error"));
    });
    this.ws.addEventListener("close", () => this.stop("Disconnected"));

    const start = { type: "start", engine: this.engine, caller_phone: this.callerPhone || null, test: this.test.options };
    if (this.live) start.sdp = await this.offer();
    this.send(start);
  }

  // -- GPT-Live: audio goes straight to OpenAI over WebRTC ---------------------
  async offer() {
    const pc = (this.pc = new RTCPeerConnection());
    pc.addEventListener("track", (event) => {
      const stream = new MediaStream([event.track]);
      const audio = $("remote-audio");
      audio.srcObject = stream;
      audio.play().catch(() => banner("Click anywhere to allow audio playback.", "info"));
      this.test.setAgentStream(stream);
      // Watch the receptionist's audio so we know when it starts and stops speaking.
      this.monitor = new VoiceDetector(
        this.ctx,
        stream,
        {
          onStart: (t) => {
            this.send({ type: "activity", who: "agent", event: "audio_start" });
            this.agentStarted(t);
          },
          onEnd: (_t, lastLoud) => {
            this.send({ type: "activity", who: "agent", event: "audio_end" });
            this.agentStopped(lastLoud);
          },
        },
        AGENT_SOUND,
      );
      this.test.watch(this.monitor, "agent");
    });
    for (const track of this.mic.getAudioTracks()) pc.addTrack(track, this.mic);
    // The event channel must exist before the offer is created.
    this.events = pc.createDataChannel("oai-events");
    this.events.addEventListener("message", ({ data }) => {
      try {
        const event = JSON.parse(data);
        if (event.type === "session.started") log("Voice session started.");
        else if (event.type === "error") log("Voice session: " + ((event.error && event.error.message) || "error"), "error");
      } catch (_) {
        /* not JSON */
      }
    });
    await pc.setLocalDescription(await pc.createOffer());
    if (pc.iceGatheringState !== "complete") {
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 3000);
        pc.addEventListener("icegatheringstatechange", () => {
          if (pc.iceGatheringState === "complete") {
            clearTimeout(timer);
            resolve();
          }
        });
      });
    }
    return pc.localDescription.sdp;
  }

  // -- Microphone ----------------------------------------------------------------
  startMicrophone() {
    this.detector = new VoiceDetector(
      this.ctx,
      this.mic,
      {
        onAudio: (buffer) => {
          if (!this.live && this.ws.readyState === WebSocket.OPEN) this.ws.send(buffer);
        },
        onLevel: (db) => {
          $("meter-fill").style.width = Math.max(0, Math.min(100, ((db + 62) / 50) * 100)) + "%";
        },
        onStart: (t) => {
          const wasAudible = this.agentAudible;
          this.meter.callerStarted(t, wasAudible);
          let paused = false;
          if (!this.live && wasAudible && this.player && !this.pausedFor && !this.noPause.has(this.currentResponse)) {
            // Stop talking the instant the caller makes a sound. The server decides
            // within a moment whether it was a real interruption or just a noise.
            this.player.pause();
            this.pausedFor = this.currentResponse;
            paused = true;
            this.agentStopped(performance.now(), true);
          }
          this.send({ type: "activity", who: "user", event: "speech_start", paused });
        },
        onVoice: (lastLoud) => this.meter.callerVoice(lastLoud),
        onEnd: (t, lastLoud) => {
          this.meter.callerStopped(lastLoud);
          // The detector only calls it over after a stretch of quiet. Say how long, so the
          // server's silence clock starts at the last sound and not at this message.
          this.send({ type: "activity", who: "user", event: "speech_end", quiet_ms: Math.max(0, Math.round(t - lastLoud)) });
        },
      },
      { sendAudio: !this.live, chunkMs: 40 },
    );
    this.test.watch(this.detector, "caller");
  }

  agentStarted(t) {
    this.agentAudible = true;
    if (this.detector) this.detector.setBoost(6);
    setFloor("speaking");
    const ms = this.meter.agentStarted(t);
    if (ms != null && ms < 20000) {
      latencies.push({ ms, notes: "" });
      renderLatency();
      this.send({ type: "latency", ms: Math.round(ms) });
    }
  }

  agentStopped(t, interrupted) {
    this.agentAudible = false;
    if (this.detector) this.detector.setBoost(0);
    if (this.live) setFloor("listening");
    const cut = this.meter.agentStopped(t);
    // Only meaningful when the caller's voice is what stopped it. GPT-Live gives no
    // such signal, so there a quick stop after the caller starts is taken as yielding.
    if (cut != null && (interrupted || (this.live && cut < 2500))) {
      log("Receptionist stopped " + Math.round(cut) + " ms after you started talking over it.");
    }
  }

  // -- Messages from the server ----------------------------------------------------
  async onMessage(event) {
    if (event.data instanceof ArrayBuffer) {
      if (this.player && event.data.byteLength > 4) {
        const id = new DataView(event.data).getUint32(0, true);
        this.player.push(id, event.data.slice(4));
      }
      return;
    }
    const msg = JSON.parse(event.data);
    switch (msg.type) {
      case "ready":
        await this.onReady(msg);
        break;
      case "caption":
        caption(msg);
        break;
      case "state":
        if (!(msg.value === "listening" && this.agentAudible)) setFloor(msg.value);
        break;
      case "tool":
        addTool(msg);
        break;
      case "delegation":
        addDelegation(msg);
        break;
      case "ehr":
        renderSchedule(msg);
        break;
      case "event":
        log(msg.message, msg.level);
        break;
      case "metric":
        if (msg.kind === "reply" && latencies.length && !latencies[latencies.length - 1].notes) {
          latencies[latencies.length - 1].notes = describeMetric(msg);
          renderLatency();
        }
        break;
      case "audio_begin":
        this.currentResponse = msg.response_id;
        if (this.pausedFor && this.pausedFor !== msg.response_id) {
          this.player.resume();
          this.pausedFor = 0;
        }
        break;
      case "audio_end":
        if (this.player) this.player.end(msg.response_id);
        break;
      case "audio_flush":
        if (this.player) this.player.flush(msg.response_id);
        if (this.pausedFor === msg.response_id) this.pausedFor = 0;
        break;
      case "audio_resume":
        // It was only a noise: carry on, and don't pause this response again.
        this.noPause.add(msg.response_id);
        if (this.pausedFor === msg.response_id) {
          this.pausedFor = 0;
          this.player.resume();
          this.agentAudible = true;
          setFloor("speaking");
        }
        break;
      case "error":
        banner(msg.message, "error");
        log(msg.message, "error");
        break;
      case "notice":
        banner(msg.message, "info");
        log(msg.message);
        break;
      case "bench":
        this.test.onServer(msg);
        break;
      case "ended":
        this.stop(msg.reason);
        break;
    }
  }

  async onReady(msg) {
    this.callId = msg.call_id;
    if (this.live) {
      await this.pc.setRemoteDescription({ type: "answer", sdp: msg.sdp_answer });
    } else {
      this.player = await PcmPlayer.create(msg.output_sample_rate, {
        onStarted: (id, t) => {
          this.send({ type: "playback", event: "started", response_id: id, played_ms: 0 });
          this.agentStarted(t);
        },
        onPosition: (id, playedMs) => this.send({ type: "playback", event: "position", response_id: id, played_ms: playedMs }),
        onDrained: (id, playedMs) => {
          this.send({ type: "playback", event: "drained", response_id: id, played_ms: playedMs });
          this.agentStopped(performance.now());
        },
        onFlushed: (id, playedMs) => {
          this.send({ type: "playback", event: "flushed", response_id: id, played_ms: playedMs });
          this.agentStopped(performance.now());
        },
      });
      await this.test.watchPlayer(this.player);
    }
    this.startMicrophone();
    this.test.begin(msg);
    setStatus("live", "On a call");
    setFloor("listening");
    $("models").textContent = Object.entries(msg.models || {})
      .map(([role, name]) => role + ": " + name)
      .join("  \u00B7  ");
    $("say-form").hidden = !(config.mock && !this.live);
    addToTranscript(el("div", "note", "Call started on " + nameOf(this.engine)));
    log("Call " + msg.call_id + " started on " + this.engine + ".");
  }

  hangUp() {
    this.send({ type: "hangup" });
    setTimeout(() => this.stop("Call ended"), 3000); // in case the server never confirms
  }

  stop(reason) {
    if (this.stopped) return;
    this.stopped = true;
    this.test.end(); // first, while the audio it records is still there
    for (const part of [this.detector, this.monitor, this.player]) {
      try {
        if (part) part.close();
      } catch (_) {
        /* ignore */
      }
    }
    if (this.mic) this.mic.getTracks().forEach((track) => track.stop());
    if (this.pc) this.pc.close();
    if (this.ctx) this.ctx.close().catch(() => {});
    if (this.ws && this.ws.readyState <= WebSocket.OPEN) this.ws.close();
    $("remote-audio").srcObject = null;
    $("meter-fill").style.width = "0%";
    $("say-form").hidden = true;
    setStatus("idle", "Not connected");
    setFloor("idle");
    if (this.callId) addToTranscript(el("div", "note", "Call ended"));
    log("Call ended: " + (reason || "done") + ".");
    call = null;
    $("call").textContent = "Start call";
    $("call").dataset.on = "false";
    for (const button of $("engines").children) button.disabled = false;
    $("caller").disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Page wiring
// ---------------------------------------------------------------------------

$("call").addEventListener("click", async () => {
  if (call) {
    call.hangUp();
    return;
  }
  banner("");
  call = new Call(engine, $("caller").value);
  $("call").textContent = "Hang up";
  $("call").dataset.on = "true";
  for (const button of $("engines").children) button.disabled = true;
  $("caller").disabled = true;
  try {
    await call.start();
  } catch (error) {
    banner(String((error && error.message) || error), "error");
    if (call) call.stop("could not start");
  }
});

// During a call the schedule buttons go over the call's own connection, so they
// reach the same server instance as the call (a hosted deployment may run several).
$("reset").addEventListener("click", async () => {
  scheduleSeen.clear();
  if (call && call.connected) call.send({ type: "ehr", action: "reset" }); // answered with an "ehr" message
  else renderSchedule(await (await fetch("/api/ehr/reset", { method: "POST" })).json());
  log("Schedule reset to its starting state.");
});

$("conflict").addEventListener("click", async () => {
  if (call && call.connected) call.send({ type: "ehr", action: "conflict" });
  else await fetch("/api/ehr/conflict", { method: "POST" });
  log("The next booking attempt will find its time was just taken.");
});

$("say-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("say-input").value.trim();
  if (text && call) call.send({ type: "debug_say", text });
  $("say-input").value = "";
});

async function init() {
  const response = await fetch("/api/config");
  if (response.status === 401) {
    location.replace("/"); // the access code is missing or has expired: back to the code prompt
    return;
  }
  config = await response.json();
  if (config.call_limit) {
    $("call-limit").textContent = "This demo ends each call after " + config.call_limit + ". Start another to carry on.";
    $("call-limit").hidden = false;
  }
  $("practice").textContent = config.practice;
  document.title = config.practice + " \u00B7 AI receptionist test bench";
  renderEngines();
  initTestPanel(config);
  renderSchedule(config.ehr);
  renderLatency();
  if (config.mock) banner("Mock mode: providers are simulated, so you will hear beeps instead of a voice.", "info");
  // For automated checks.
  window.bench = { latencies, get call() { return call; } };
}

init().catch((error) => banner("Could not load the page configuration: " + error.message, "error"));
