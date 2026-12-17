// The test bench page: starts calls, renders what happens, measures response time.
import { LatencyMeter, PcmPlayer, VoiceDetector, createInputContext, openMicrophone } from "/static/audio.js";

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

function renderEngines() {
  const box = $("engines");
  box.replaceChildren();
  const details = {
    live: "OpenAI's full-duplex voice model. Lookups are delegated to " + config.models.live_backend + ".",
    "live-claude": "Same voice model. Lookups are delegated to " + config.models.claude + ".",
    cascade: "Speech-to-text, then " + config.models.claude + ", then an ElevenLabs voice. Turn-taking is handled here.",
  };
  for (const item of config.engines) {
    const button = el("button", "engine");
    button.type = "button";
    button.setAttribute("role", "radio");
    button.dataset.engine = item.id;
    button.setAttribute("aria-disabled", String(!item.ready));
    const text = el("span");
    text.append(el("strong", "", item.label), el("small", "", item.ready ? details[item.id] : "Needs " + item.missing.join(" and ") + " in " + config.keys_location));
    button.append(text);
    button.addEventListener("click", () => item.ready && !call && selectEngine(item.id));
    box.append(button);
  }
  const firstReady = config.engines.find((item) => item.ready);
  selectEngine(firstReady ? firstReady.id : null);
  if (!firstReady) {
    banner("No engine is ready yet. Add your API keys to " + config.keys_location + (config.hosted ? " and redeploy." : " and restart the server."), "error");
  }
}

function selectEngine(id) {
  engine = id;
  for (const button of $("engines").children) button.setAttribute("aria-checked", String(button.dataset.engine === id));
  $("call").disabled = !id;
}

function renderCast(patients) {
  $("cast").replaceChildren(
    ...patients.map((p) => {
      const row = el("tr");
      row.append(el("td", "", p.name), el("td", "", "born " + p.date_of_birth), el("td", "", p.phone));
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
  const rows = ehr.appointments.map((a) => {
    const row = el("tr", a.status === "cancelled" ? "cancelled" : "");
    const signature = a.when + "|" + a.status + "|" + a.provider;
    if (scheduleSeen.size && scheduleSeen.get(a.appointment_id) !== signature) row.classList.add("changed");
    scheduleSeen.set(a.appointment_id, signature);
    const when = el("td", "", a.when);
    if (a.status === "cancelled") when.append(el("span", "tag", "cancelled"));
    row.append(when, el("td", "", a.patient), el("td", "", a.description), el("td", "", a.provider));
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

function caption(msg) {
  const box = $("transcript");
  const empty = box.querySelector(".empty");
  if (empty) empty.remove();
  let bubble = bubbles.get(msg.id);
  if (!bubble) {
    if (msg.dismissed && !msg.text) return;
    bubble = el("div", "bubble " + msg.role);
    bubble.append(el("span", "who", msg.role === "user" ? "Caller" : config.agent), el("span", "text"));
    bubbles.set(msg.id, bubble);
    box.append(bubble);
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
  box.scrollTop = box.scrollHeight;
}

function addTool(msg) {
  const box = $("tools");
  const empty = box.querySelector(".empty");
  if (empty) empty.remove();
  const card = el("div", "tool" + (msg.ok ? "" : " failed"));
  const head = el("div", "tool-head");
  head.append(el("span", "", msg.name), el("span", "ms", Math.round(msg.ms) + " ms"));
  const summary = msg.result.error
    ? "\u26A0 " + msg.result.error + ": " + (msg.result.message || "")
    : msg.result.status || (msg.result.slots ? msg.result.slots.length + " opening(s)" : "ok");
  card.append(head, el("code", "", JSON.stringify(msg.args)), el("div", "outcome", summary));
  card.title = JSON.stringify(msg.result, null, 1);
  box.prepend(card);
}

function addDelegation(msg) {
  if (msg.phase === "start") {
    setFloor("working");
    log("Voice model handed the request to the " + (msg.target === "client" ? "Claude" : "GPT") + " backend.");
    return;
  }
  const box = $("tools");
  const empty = box.querySelector(".empty");
  if (empty) empty.remove();
  const card = el("div", "tool delegation");
  const head = el("div", "tool-head");
  head.append(el("span", "", "Backend answer"), el("span", "ms", (msg.ms == null ? "?" : msg.ms) + " ms"));
  card.append(head, el("div", "outcome", msg.result || "(no text)"));
  box.prepend(card);
}

function renderLatency() {
  const values = latencies.map((entry) => entry.ms);
  const sorted = [...values].sort((a, b) => a - b);
  $("latency-last").textContent = values.length ? Math.round(values[values.length - 1]).toLocaleString() : "\u2013";
  $("latency-median").textContent = values.length ? Math.round(sorted[Math.floor(sorted.length / 2)]).toLocaleString() : "\u2013";
  $("latency-max").textContent = values.length ? Math.round(sorted[sorted.length - 1]).toLocaleString() : "\u2013";
  $("latency-count").textContent = String(values.length);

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
    this.ws.addEventListener("message", (event) => this.onMessage(event));
    this.ws.addEventListener("close", () => this.stop("Disconnected"));

    const start = { type: "start", engine: this.engine, caller_phone: this.callerPhone || null };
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
        { sendAudio: false, adaptive: false, minDb: -50, onsetFrames: 2, hangMs: 450 },
      );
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
        onEnd: (_t, lastLoud) => {
          this.meter.callerStopped(lastLoud);
          this.send({ type: "activity", who: "user", event: "speech_end" });
        },
      },
      { sendAudio: !this.live, chunkMs: 40 },
    );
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
    }
    this.startMicrophone();
    setStatus("live", "On a call");
    setFloor("listening");
    $("models").textContent = Object.entries(msg.models || {})
      .map(([role, name]) => role + ": " + name)
      .join("  \u00B7  ");
    $("say-form").hidden = !(config.mock && !this.live);
    log("Call " + msg.call_id + " started on " + this.engine + ".");
  }

  hangUp() {
    this.send({ type: "hangup" });
    setTimeout(() => this.stop("Call ended"), 3000); // in case the server never confirms
  }

  stop(reason) {
    if (this.stopped) return;
    this.stopped = true;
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
  renderSchedule(config.ehr);
  renderLatency();
  if (config.mock) banner("Mock mode: providers are simulated, so you will hear beeps instead of a voice.", "info");
  // For automated checks.
  window.bench = { latencies, get call() { return call; } };
}

init().catch((error) => banner("Could not load the page configuration: " + error.message, "error"));
