// Microphone, playback and activity detection. No UI in here.

const WORKLETS = "/static/worklets/";

/** Convert a time on an AudioContext's clock to the page's performance.now() clock. */
export function toPageTime(ctx, contextTime) {
  return performance.now() - (ctx.currentTime - contextTime) * 1000;
}

/**
 * How the receptionist's audio is judged to be sounding, whichever engine produced it:
 * two 10 ms frames in a row above -50 dBFS start it, 450 ms without one ends it.
 */
export const AGENT_SOUND = { sendAudio: false, adaptive: false, minDb: -50, onsetFrames: 2, hangMs: 450 };

export async function openMicrophone() {
  // The browser's echo canceller is what lets this work on open speakers: it
  // removes the receptionist's own voice from the microphone signal.
  return navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    video: false,
  });
}

export async function createInputContext() {
  const ctx = new AudioContext({ latencyHint: "interactive" });
  await ctx.audioWorklet.addModule(WORKLETS + "voice-capture.js");
  if (ctx.state === "suspended") await ctx.resume();
  return ctx;
}

/**
 * Watches audio for sound starting and stopping: a MediaStream (the microphone, the far
 * end of a WebRTC call) or a node already in `ctx` (this page's own player).
 * For the microphone it can also deliver 16 kHz PCM16 frames.
 *
 * handlers: onAudio(ArrayBuffer), onStart(t), onEnd(t, lastLoudT), onVoice(lastLoudT), onLevel(db)
 * All times are on the performance.now() clock.
 */
export class VoiceDetector {
  constructor(ctx, stream, handlers, options) {
    this.ctx = ctx;
    this.borrowed = stream instanceof AudioNode; // someone else's node: only ever undo our own connection to it
    this.source = this.borrowed ? stream : ctx.createMediaStreamSource(stream);
    this.node = new AudioWorkletNode(ctx, "voice-capture", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: options || {},
    });
    // A worklet only runs while it leads to the output, so route it there silently.
    this.sink = ctx.createGain();
    this.sink.gain.value = 0;
    this.source.connect(this.node).connect(this.sink).connect(ctx.destination);
    this.node.port.onmessage = ({ data }) => {
      if (data.type === "audio") handlers.onAudio && handlers.onAudio(data.buffer);
      else if (data.type === "level") handlers.onLevel && handlers.onLevel(data.db);
      else if (data.type === "vad") {
        if (data.event === "start") handlers.onStart && handlers.onStart(toPageTime(ctx, data.time));
        else if (data.event === "end")
          handlers.onEnd && handlers.onEnd(toPageTime(ctx, data.time), toPageTime(ctx, data.lastLoud));
        else if (data.event === "voice") handlers.onVoice && handlers.onVoice(toPageTime(ctx, data.lastLoud));
      }
    };
  }

  /** Raise the bar for "that was speech" while the receptionist is audible. */
  setBoost(db) {
    this.node.port.postMessage({ boostDb: db });
  }

  close() {
    this.node.port.onmessage = null;
    try {
      if (this.borrowed) this.source.disconnect(this.node);
      else this.source.disconnect();
      this.node.disconnect();
      this.sink.disconnect();
    } catch (_) {
      /* already torn down */
    }
  }
}

/**
 * Plays PCM16 that arrives in pieces, tagged with the response it belongs to.
 * handlers: onStarted(id, t), onPosition(id, playedMs), onDrained(id, playedMs), onFlushed(id, playedMs)
 */
export class PcmPlayer {
  static async create(sourceRate, handlers) {
    let ctx;
    try {
      ctx = new AudioContext({ sampleRate: sourceRate, latencyHint: "interactive" });
    } catch (_) {
      ctx = new AudioContext({ latencyHint: "interactive" }); // the worklet resamples
    }
    await ctx.audioWorklet.addModule(WORKLETS + "pcm-player.js");
    if (ctx.state === "suspended") await ctx.resume();
    return new PcmPlayer(ctx, sourceRate, handlers);
  }

  constructor(ctx, sourceRate, handlers) {
    this.ctx = ctx;
    this.node = new AudioWorkletNode(ctx, "pcm-player", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: { sourceRate },
    });
    this.node.connect(ctx.destination);
    this.node.port.onmessage = ({ data }) => {
      if (data.type === "started") handlers.onStarted && handlers.onStarted(data.id, toPageTime(ctx, data.time));
      else if (data.type === "position") handlers.onPosition && handlers.onPosition(data.id, data.playedMs);
      else if (data.type === "drained") handlers.onDrained && handlers.onDrained(data.id, data.playedMs);
      else if (data.type === "flushed") handlers.onFlushed && handlers.onFlushed(data.id, data.playedMs);
    };
  }

  push(id, buffer) {
    this.node.port.postMessage({ type: "audio", id, buffer }, [buffer]);
  }
  end(id) {
    this.node.port.postMessage({ type: "end", id });
  }
  flush(id) {
    this.node.port.postMessage({ type: "flush", id });
  }
  pause() {
    this.node.port.postMessage({ type: "pause" });
  }
  resume() {
    this.node.port.postMessage({ type: "resume" });
  }
  close() {
    this.node.port.onmessage = null;
    this.ctx.close().catch(() => {});
  }
}

/**
 * Voice-to-voice response time, measured at the edges of the audio:
 * from the caller's last voiced moment to the first sound from the receptionist.
 * The same code times every engine, so the numbers are comparable.
 */
export class LatencyMeter {
  constructor() {
    this.lastVoiceAt = 0;
    this.voicedNow = false;
    this.callerSpokeSinceAgent = false;
    this.bargeStartedAt = 0;
  }
  callerStarted(t, agentAudible) {
    this.voicedNow = true;
    this.lastVoiceAt = Math.max(this.lastVoiceAt, t);
    this.callerSpokeSinceAgent = true;
    this.bargeStartedAt = agentAudible ? t : 0;
  }
  callerVoice(lastLoudT) {
    this.lastVoiceAt = Math.max(this.lastVoiceAt, lastLoudT);
    this.callerSpokeSinceAgent = true;
  }
  callerStopped(lastLoudT) {
    this.voicedNow = false;
    this.lastVoiceAt = Math.max(this.lastVoiceAt, lastLoudT);
  }
  /** Returns the response time in ms, or null when nobody was waiting (greeting, nudge, overlap). */
  agentStarted(t) {
    if (!this.callerSpokeSinceAgent) return null;
    const gap = t - this.lastVoiceAt;
    if (this.voicedNow && gap < 150) return null; // the receptionist spoke over the caller: a backchannel, not a reply
    this.callerSpokeSinceAgent = false;
    return gap > 0 ? gap : null;
  }
  /** How long the receptionist kept talking after the caller cut in, in ms. */
  agentStopped(t) {
    if (!this.bargeStartedAt) return null;
    const ms = t - this.bargeStartedAt;
    this.bargeStartedAt = 0;
    return ms > 0 && ms < 5000 ? ms : null;
  }
}
