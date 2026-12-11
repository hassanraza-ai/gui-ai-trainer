// Version 1 preprocessing shared by Forge and exported browser demos.
export const sampleRate = 16000;
export const frames = 64;
export const bands = 32;
const fftSize = 512;
const mel = frequency => 2595 * Math.log10(1 + frequency / 700);
const hz = value => 700 * (10 ** (value / 2595) - 1);
const window = Float64Array.from({ length: fftSize }, (_, index) => 0.5 - 0.5 * Math.cos(2 * Math.PI * index / (fftSize - 1)));
const roots = Array.from({ length: fftSize / 2 }, (_, index) => {
  const angle = -2 * Math.PI * index / fftSize;
  return [Math.cos(angle), Math.sin(angle)];
});

const boundaries = Array.from({ length: bands + 2 }, (_, index) =>
  hz(mel(40) + index * (mel(7600) - mel(40)) / (bands + 1)));
const filters = Array.from({ length: bands }, (_, band) => {
  const [left, center, right] = boundaries.slice(band, band + 3);
  const bins = [];
  for (let bin = 0; bin <= fftSize / 2; bin++) {
    const value = bin * sampleRate / fftSize;
    const weight = Math.max(0, Math.min((value - left) / (center - left), (right - value) / (right - center)));
    if (weight > 0) bins.push([bin, weight]);
  }
  return bins;
});

export function logMel(pcm) {
  const result = new Float32Array(bands * frames);
  const real = new Float64Array(fftSize);
  const imaginary = new Float64Array(fftSize);
  for (let frame = 0; frame < frames; frame++) {
    const start = Math.round(frame * (sampleRate - fftSize) / (frames - 1));
    for (let index = 0, reverse = 0; index < fftSize; index++) {
      real[reverse] = (pcm[start + index] ?? 0) * window[index];
      let bit = fftSize >> 1;
      while (reverse & bit) { reverse ^= bit; bit >>= 1; }
      reverse ^= bit;
    }
    imaginary.fill(0);
    for (let span = 2; span <= fftSize; span *= 2) {
      const half = span / 2;
      for (let segment = 0; segment < fftSize; segment += span) {
        for (let offset = 0; offset < half; offset++) {
          const [cosine, sine] = roots[offset * fftSize / span];
          const left = segment + offset, right = left + half;
          const xr = real[right] * cosine - imaginary[right] * sine;
          const xi = real[right] * sine + imaginary[right] * cosine;
          real[right] = real[left] - xr;
          imaginary[right] = imaginary[left] - xi;
          real[left] += xr;
          imaginary[left] += xi;
        }
      }
    }
    filters.forEach((bins, band) => {
      const power = bins.reduce((sum, [bin, weight]) => sum + weight * (real[bin] ** 2 + imaginary[bin] ** 2), 0);
      result[band * frames + frame] = Math.min(1, Math.log1p(100 * power / fftSize ** 2) / 5);
    });
  }
  return result;
}

export async function decodeMono(blob) {
  if (!blob.size || blob.size > 18 * 1024 ** 2) throw new Error('Choose an audio file under 18 MB.');
  const context = new OfflineAudioContext(1, sampleRate, sampleRate);
  let decoded;
  try { decoded = await context.decodeAudioData(await blob.arrayBuffer()); }
  catch { throw new Error('This browser could not decode the audio. Try a WAV or MP3 file.'); }
  const pcm = new Float32Array(sampleRate);
  const length = Math.min(pcm.length, decoded.length);
  for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
    const samples = decoded.getChannelData(channel);
    for (let index = 0; index < length; index++) pcm[index] += samples[index] / decoded.numberOfChannels;
  }
  return pcm;
}
