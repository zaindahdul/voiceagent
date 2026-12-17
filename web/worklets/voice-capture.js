// Runs on the audio thread. Two jobs:
//   1. (microphone only) resample to 16 kHz PCM16 and hand frames to the page;
//   2. detect when someone starts and stops making sound, with timestamps.
//
// The detector is deliberately simple (energy over an adaptive noise floor). It
// only has to be fast: it pauses playback the instant the caller speaks and
// timestamps the edges used for latency. Whether the sound was real speech is
// decided afterwards by the transcript, so a false trigger costs a brief pause.

const TARGET_RATE = 16000;
const FRAME_SAMPLES = 160; // 10 ms at 16 kHz

class VoiceCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = (options && options.processorOptions) || {};
    this.sendAudio = o.sendAudio !== false;
    this.chunkSamples = Math.round((TARGET_RATE * (o.chunkMs || 40)) / 1000);
    this.onsetFrames = o.onsetFrames || 4; // consecutive loud 10 ms frames to call it speech
    this.hangMs = o.hangMs || 250; // quiet time before calling it over
    this.marginDb = o.marginDb || 12; // how far above the noise floor counts as loud
    this.minDb = o.minDb || -52;
    this.adaptive = o.adaptive !== false;
    this.boostDb = 0;

    this.ratio = sampleRate / TARGET_RATE;
    this.acc = 0;
    this.accCount = 0;
    this.phase = 0;
    this.out = new Int16Array(this.chunkSamples);
    this.outPos = 0;

    this.frameSum = 0;
    this.frameCount = 0;
    this.floorDb = -70;
    this.loudRun = 0;
    this.speaking = false;
    this.firstLoudAt = 0;
    this.lastLoudAt = 0;
    this.lastBeat = 0;
    this.lastLevel = 0;
    this.samplesSeen = 0;

    this.port.onmessage = (event) => {
      const m = event.data || {};
      if (typeof m.boostDb === "number") this.boostDb = m.boostDb;
    };
  }

  now() {
    return currentTime + this.samplesSeen / sampleRate;
  }

  frame(rms) {
    const t = this.now();
    const db = 20 * Math.log10(rms + 1e-9);
    if (!this.speaking && this.adaptive) {
      // Follow the room's noise floor: quickly down, slowly up.
      this.floorDb += (db < this.floorDb ? 0.2 : 0.02) * (db - this.floorDb);
      this.floorDb = Math.max(-80, Math.min(-38, this.floorDb));
    }
    const base = this.adaptive ? Math.max(this.floorDb + this.marginDb, this.minDb) : this.minDb;
    const loud = db > base + this.boostDb;
    if (loud) {
      if (this.loudRun === 0) this.firstLoudAt = t;
      this.loudRun += 1;
      this.lastLoudAt = t;
      if (!this.speaking && this.loudRun >= this.onsetFrames) {
        this.speaking = true;
        this.lastBeat = t;
        this.port.postMessage({ type: "vad", event: "start", time: this.firstLoudAt });
      }
    } else {
      this.loudRun = 0;
      if (this.speaking && (t - this.lastLoudAt) * 1000 >= this.hangMs) {
        this.speaking = false;
        this.port.postMessage({ type: "vad", event: "end", time: t, lastLoud: this.lastLoudAt });
      }
    }
    if (this.speaking && t - this.lastBeat >= 0.08) {
      this.lastBeat = t;
      this.port.postMessage({ type: "vad", event: "voice", lastLoud: this.lastLoudAt });
    }
    if (t - this.lastLevel >= 0.06) {
      this.lastLevel = t;
      this.port.postMessage({ type: "level", db });
    }
  }

  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (!input) return true;
    this.samplesSeen = 0;
    for (let i = 0; i < input.length; i++) {
      // Average-and-decimate to 16 kHz (the average is the anti-alias filter).
      this.acc += input[i];
      this.accCount += 1;
      this.phase += 1;
      this.samplesSeen = i;
      if (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        const s = this.acc / this.accCount;
        this.acc = 0;
        this.accCount = 0;
        this.frameSum += s * s;
        this.frameCount += 1;
        if (this.frameCount >= FRAME_SAMPLES) {
          this.frame(Math.sqrt(this.frameSum / this.frameCount));
          this.frameSum = 0;
          this.frameCount = 0;
        }
        if (this.sendAudio) {
          const clipped = Math.max(-1, Math.min(1, s));
          this.out[this.outPos++] = clipped < 0 ? clipped * 0x8000 : clipped * 0x7fff;
          if (this.outPos >= this.chunkSamples) {
            const chunk = this.out.slice(0);
            this.port.postMessage({ type: "audio", buffer: chunk.buffer }, [chunk.buffer]);
            this.outPos = 0;
          }
        }
      }
    }
    return true;
  }
}

registerProcessor("voice-capture", VoiceCapture);
