import { useEffect, useRef, useState } from 'react';
import { Download, Square, Video } from 'lucide-react';
import { download, safeFilename } from '../data/download';

const durationSeconds = 30;
type Recording = { stop?: () => void };

export function DemoRecording({ name }: { name: string }) {
  const active = useRef<Recording | null>(null);
  const [status, setStatus] = useState<'idle' | 'choosing' | 'recording' | 'finishing'>('idle');
  const [video, setVideo] = useState<Blob>();
  const [error, setError] = useState('');

  useEffect(() => () => {
    const session = active.current;
    active.current = null;
    session?.stop?.();
  }, []);

  if (!navigator.mediaDevices?.getDisplayMedia || typeof MediaRecorder === 'undefined') return null;

  async function start() {
    if (active.current) return;
    const session: Recording = {};
    active.current = session;
    setError('');
    setStatus('choosing');
    let stream: MediaStream | undefined;
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({
        audio: false,
        video: { width: { max: 1280 }, height: { max: 720 }, frameRate: { max: 24 } },
      });
      const tracks = stream.getTracks();
      if (active.current !== session) { tracks.forEach(track => track.stop()); return; }

      const mimeType = ['video/webm', 'video/mp4'].find(type => MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 2_000_000 });
      const chunks: Blob[] = [];
      const timeout = window.setTimeout(stop, durationSeconds * 1000);
      function stop() {
        if (active.current === session) setStatus('finishing');
        clearTimeout(timeout);
        if (recorder.state !== 'inactive') recorder.stop();
        tracks.forEach(track => track.stop());
      }
      session.stop = stop;
      tracks.forEach(track => track.addEventListener('ended', stop, { once: true }));
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      recorder.onstop = () => {
        if (active.current !== session) return;
        stop();
        active.current = null;
        setStatus('idle');
        if (chunks.length) setVideo(new Blob(chunks, { type: chunks[0].type || recorder.mimeType }));
        else setError('The recording contained no video. Try recording again.');
      };
      recorder.onerror = () => {
        if (active.current !== session) return;
        active.current = null;
        stop();
        setStatus('idle');
        setError('The screen recording stopped because of a browser error.');
      };
      recorder.start();
      setStatus('recording');
    } catch (cause) {
      session.stop?.();
      stream?.getTracks().forEach(track => track.stop());
      if (active.current !== session) return;
      active.current = null;
      setStatus('idle');
      const denied = cause instanceof DOMException && cause.name === 'NotAllowedError';
      setError(denied ? 'Screen sharing was canceled or denied.' : 'Screen capture is unavailable. Check your browser and operating system permissions.');
    }
  }

  return <div className="form-stack top-gap">
    <div className="row-actions">
      {status === 'recording' ?
        <button className="button danger" onClick={() => active.current?.stop?.()}><Square size={16} /> Stop recording</button> :
        <button className="button" disabled={status !== 'idle'} onClick={() => { void start(); }}><Video size={16} /> Record demo</button>}
      {status === 'idle' && video && <button className="button" onClick={() => download(video,
        `${safeFilename(name)}-demo.${video.type.startsWith('video/mp4') ? 'mp4' : 'webm'}`)}><Download size={16} /> Download recording</button>}
    </div>
    {status === 'choosing' && <small role="status">Choose the Forge tab in the browser’s screen-sharing picker.</small>}
    {status === 'recording' && <small role="status">Recording video for up to {durationSeconds} seconds. Audio is off.</small>}
    {status === 'finishing' && <small role="status">Preparing the recording…</small>}
    {error && <small role="alert" className="negative">{error}</small>}
  </div>;
}
