// Runs on the audio thread: hands the page everything it is given, as 16-bit stereo PCM,
// in pieces of about a tenth of a second. Used to record test calls (bench.js): the
// caller's microphone arrives on the left channel and the receptionist on the right.
// Every piece carries the time on the wall clock, because a browser can stop feeding
// a recorder for a while when nothing is sounding; the page fills what went missing.

class Recorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Int16Array(2 * Math.round(sampleRate / 10));
    this.filled = 0;
    this.started = false;
  }

  process(inputs) {
    if (!this.started) {
      this.started = true;
      this.port.postMessage({ start: currentTime, wall: Date.now() }); // when the recording's first sample was heard
    }
    const left = inputs[0][0];
    const right = inputs[0][1];
    const frames = left ? left.length : 128; // nothing connected yet is silence, not a gap in time
    for (let i = 0; i < frames; i++) {
      this.buffer[this.filled++] = pcm(left ? left[i] : 0);
      this.buffer[this.filled++] = pcm(right ? right[i] : 0);
      if (this.filled >= this.buffer.length) {
        const piece = this.buffer.slice(0);
        this.port.postMessage({ pcm: piece.buffer, wall: Date.now() }, [piece.buffer]);
        this.filled = 0;
      }
    }
    return true;
  }
}

function pcm(sample) {
  const clipped = Math.max(-1, Math.min(1, sample));
  return clipped < 0 ? clipped * 0x8000 : clipped * 0x7fff;
}

registerProcessor("recorder", Recorder);
