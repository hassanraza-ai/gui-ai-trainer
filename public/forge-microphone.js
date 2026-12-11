class ForgeMicrophone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(sampleRate);
    this.count = 0;
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels?.length) return true;
    for (let frame = 0; frame < channels[0].length; frame++) {
      let value = 0;
      for (const channel of channels) value += channel[frame] / channels.length;
      this.buffer[this.count++] = value;
      if (this.count === this.buffer.length) {
        this.port.postMessage(this.buffer, [this.buffer.buffer]);
        this.buffer = new Float32Array(sampleRate);
        this.count = 0;
      }
    }
    return true;
  }
}
registerProcessor('forge-microphone', ForgeMicrophone);
