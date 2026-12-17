// Runs on the audio thread: plays PCM that arrives in pieces, and knows exactly
// how much of each response has been heard. That second part is what makes
// interruptions honest: when the caller cuts in, the server asks "how far did you
// get?" and trims the conversation history to match.

class PcmPlayer extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = (options && options.processorOptions) || {};
    this.step = (o.sourceRate || 24000) / sampleRate; // 1 when the context runs at the source rate
    this.queue = []; // { id, data: Float32Array, pos }
    this.ended = new Set();
    this.played = new Map(); // id -> output samples played
    this.started = new Set();
    this.drained = new Set();
    this.paused = false;
    this.current = 0;
    this.lastReport = 0;
    this.port.onmessage = (event) => this.onMessage(event.data || {});
  }

  onMessage(m) {
    if (m.type === "audio") {
      const pcm = new Int16Array(m.buffer);
      this.queue.push({ id: m.id, data: this.resample(pcm), pos: 0 });
    } else if (m.type === "end") {
      this.ended.add(m.id);
      this.maybeDrained(m.id);
    } else if (m.type === "flush") {
      const id = m.id;
      this.queue = this.queue.filter((chunk) => chunk.id !== id);
      this.ended.delete(id);
      this.drained.add(id);
      this.paused = false;
      this.port.postMessage({ type: "flushed", id, playedMs: this.playedMs(id) });
    } else if (m.type === "pause") {
      this.paused = true;
      this.port.postMessage({ type: "position", id: this.current, playedMs: this.playedMs(this.current) });
    } else if (m.type === "resume") {
      this.paused = false;
    }
  }

  resample(pcm) {
    const n = this.step === 1 ? pcm.length : Math.max(1, Math.round(pcm.length / this.step));
    const out = new Float32Array(n);
    if (this.step === 1) {
      for (let i = 0; i < n; i++) out[i] = pcm[i] / 0x8000;
      return out;
    }
    for (let i = 0; i < n; i++) {
      const x = i * this.step;
      const a = Math.floor(x);
      const b = Math.min(pcm.length - 1, a + 1);
      out[i] = ((pcm[a] || 0) * (1 - (x - a)) + (pcm[b] || 0) * (x - a)) / 0x8000;
    }
    return out;
  }

  playedMs(id) {
    return ((this.played.get(id) || 0) / sampleRate) * 1000;
  }

  maybeDrained(id) {
    if (this.drained.has(id) || !this.ended.has(id)) return;
    if (this.queue.some((chunk) => chunk.id === id)) return;
    this.drained.add(id);
    this.port.postMessage({ type: "drained", id, playedMs: this.playedMs(id) });
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (!out) return true;
    let written = 0;
    if (!this.paused) {
      while (written < out.length && this.queue.length) {
        const chunk = this.queue[0];
        if (!this.started.has(chunk.id)) {
          this.started.add(chunk.id);
          this.current = chunk.id;
          this.port.postMessage({ type: "started", id: chunk.id, time: currentTime + written / sampleRate });
        }
        const n = Math.min(out.length - written, chunk.data.length - chunk.pos);
        out.set(chunk.data.subarray(chunk.pos, chunk.pos + n), written);
        chunk.pos += n;
        written += n;
        this.played.set(chunk.id, (this.played.get(chunk.id) || 0) + n);
        if (chunk.pos >= chunk.data.length) {
          this.queue.shift();
          this.maybeDrained(chunk.id);
        }
      }
    }
    for (let i = written; i < out.length; i++) out[i] = 0;
    if (written && currentTime - this.lastReport >= 0.1) {
      this.lastReport = currentTime;
      this.port.postMessage({ type: "position", id: this.current, playedMs: this.playedMs(this.current) });
    }
    return true;
  }
}

registerProcessor("pcm-player", PcmPlayer);
