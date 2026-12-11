import { useEffect, useRef, useState } from 'react';
import { Mic, Square } from 'lucide-react';
import { wavClip, readClip } from '../audio/clips';
import { bands, frames, logMel, sampleRate } from '../audio/spectrum.mjs';
import { getAsset } from '../data/db';
import { errorMessage } from '../domain';
import { useObjectUrl } from './media';

export function AudioClip({ blob, hash, visuals = false }: { blob?: Blob; hash?: string; visuals?: boolean }) {
  const [stored, setStored] = useState<{ hash: string; blob: Blob }>();
  const [problem, setProblem] = useState('');
  const source = blob ?? (stored?.hash === hash ? stored?.blob : undefined);
  const url = useObjectUrl(source);
  const spectrum = useRef<HTMLCanvasElement>(null);
  const waveform = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!hash) return;
    let current = true;
    setProblem('');
    void getAsset(hash).then(file => { if (current) setStored({ hash, blob: file }); })
      .catch(error => { if (current) setProblem(errorMessage(error)); });
    return () => { current = false; };
  }, [hash]);

  useEffect(() => {
    if (!visuals || !source) return;
    let current = true;
    void readClip(source).then(pcm => {
      if (!current) return;
      const waves = waveform.current?.getContext('2d');
      if (waves) {
        const { width, height } = waves.canvas;
        waves.clearRect(0, 0, width, height);
        waves.strokeStyle = '#ffb66d';
        waves.beginPath();
        for (let col = 0; col < width; col++) {
          const range = pcm.subarray(Math.floor(col * pcm.length / width), Math.floor((col + 1) * pcm.length / width));
          waves.moveTo(col, height * (1 - Math.max(...range)) / 2);
          waves.lineTo(col, height * (1 - Math.min(...range)) / 2 + 1);
        }
        waves.stroke();
      }
      const ctx = spectrum.current?.getContext('2d');
      if (!ctx) return;
      const power = logMel(pcm);
      const image = ctx.createImageData(frames, bands);
      for (let band = 0; band < bands; band++) {
        for (let frame = 0; frame < frames; frame++) {
          const value = power[band * frames + frame] ** 0.55;
          image.data.set([20 + value * 235, 16 + value * 154, 20 + value * 68, 255], ((bands - 1 - band) * frames + frame) * 4);
        }
      }
      ctx.putImageData(image, 0, 0);
    }).catch(error => { if (current) setProblem(errorMessage(error)); });
    return () => { current = false; };
  }, [source, visuals]);

  if (problem) return <p role="alert">{problem}</p>;
  if (!url) return <p className="muted">Loading audio…</p>;
  return <div className="audio-clip">
    <audio controls src={url} preload="none" aria-label="Play audio clip" />
    {visuals && <>
      <figure><canvas ref={waveform} width={360} height={75} role="img" aria-label="Amplitude waveform" /><figcaption>Waveform · 1 second</figcaption></figure>
      <figure><canvas ref={spectrum} width={frames} height={bands} role="img" aria-label="Log-mel spectrogram with time along the horizontal axis" /><figcaption>Log-mel spectrogram · 40–7,600 Hz</figcaption></figure>
    </>}
  </div>;
}

export function Microphone({ capture, live = false }: { capture: (blob: Blob, level: number) => void; live?: boolean }) {
  const [status, setStatus] = useState<'ready' | 'starting' | 'recording'>('ready');
  const [problem, setProblem] = useState('');
  const active = useRef<{ context: AudioContext; stream: MediaStream } | undefined>(undefined);
  const generation = useRef(0);
  const callback = useRef(capture);
  callback.current = capture;

  function stop() {
    generation.current++;
    const recording = active.current;
    active.current = undefined;
    recording?.stream.getTracks().forEach(track => track.stop());
    void recording?.context.close().catch(() => undefined);
  }
  useEffect(() => stop, []);

  async function start() {
    setStatus('starting');
    setProblem('');
    const attempt = ++generation.current;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
      if (attempt !== generation.current) { stream.getTracks().forEach(track => track.stop()); return; }
      let context: AudioContext;
      try { context = new AudioContext(); }
      catch (error) { stream.getTracks().forEach(track => track.stop()); throw error; }
      active.current = { context, stream };
      await context.audioWorklet.addModule(new URL('forge-microphone.js', document.baseURI));
      const microphone = context.createMediaStreamSource(stream);
      const collector = new AudioWorkletNode(context, 'forge-microphone');
      collector.connect(context.destination);
      collector.port.onmessage = (event: MessageEvent<Float32Array>) => {
        if (attempt !== generation.current) return;
        const recorded = event.data;
        const ratio = recorded.length / sampleRate;
        const pcm = Float32Array.from({ length: sampleRate }, (_, index) => {
          const from = Math.floor(index * ratio), to = Math.max(from + 1, Math.floor((index + 1) * ratio));
          let sum = 0;
          for (let at = from; at < to; at++) sum += recorded[at];
          return sum / (to - from);
        });
        const level = Math.sqrt(pcm.reduce((total, value) => total + value * value, 0) / pcm.length);
        if (!live) { stop(); setStatus('ready'); }
        callback.current(wavClip(pcm), level);
      };
      microphone.connect(collector);
      await context.resume();
      if (attempt === generation.current) setStatus('recording');
    } catch {
      if (attempt !== generation.current) return;
      stop();
      setStatus('ready');
      setProblem('Microphone access is unavailable. Check your browser permissions or upload an audio file.');
    }
  }

  return <div className="flow-stack">
    <div className="row-actions">
      {status === 'ready'
        ? <button className="button" type="button" onClick={() => { void start(); }}><Mic size={16} /> {live ? 'Start listening' : 'Record one second'}</button>
        : <button className="button" type="button" onClick={() => { stop(); setStatus('ready'); }}><Square size={14} /> Stop microphone</button>}
      {status !== 'ready' && <span className="muted" role="status">{status === 'starting' ? 'Opening microphone…' : live ? 'Listening in one-second intervals' : 'Recording…'}</span>}
    </div>
    {problem && <p className="negative" role="alert">{problem}</p>}
  </div>;
}
