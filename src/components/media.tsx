import { useEffect, useRef, useState } from 'react';
import { Camera, FileImage, VideoOff } from 'lucide-react';
import { getAsset } from '../data/db';
import { canvasBlob } from '../data/dataset';
import { errorMessage } from '../domain';

export function useObjectUrl(blob?: Blob) {
  const [value, setValue] = useState<{ blob: Blob; url: string }>();
  useEffect(() => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    setValue({ blob, url });
    return () => URL.revokeObjectURL(url);
  }, [blob]);
  return value?.blob === blob ? value?.url : undefined;
}

export function AssetImage({ hash, alt, className }: { hash: string; alt: string; className?: string }) {
  const [blob, setBlob] = useState<Blob>();
  useEffect(() => {
    let alive = true;
    void getAsset(hash).then(value => { if (alive) setBlob(value); }).catch(() => undefined);
    return () => { alive = false; };
  }, [hash]);
  const url = useObjectUrl(blob);
  return url ? <img className={className} loading="lazy" src={url} alt={alt} /> : <span className={className} aria-label={alt}><FileImage size={22} /></span>;
}

export function CameraCapture({ capture, captureBurst, continuous = false }: {
  capture: (blob: Blob) => void;
  captureBurst?: (blobs: Blob[]) => void;
  continuous?: boolean;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const latestCapture = useRef(capture);
  const acquiredStream = useRef<MediaStream | undefined>(undefined);
  const burst = useRef<AbortController | null>(null);
  const [error, setError] = useState('');
  const [isReady, setReady] = useState(false);
  const [isLive, setLive] = useState(false);
  const [frames, setFrames] = useState<number | null>(null);
  useEffect(() => { latestCapture.current = capture; }, [capture]);
  useEffect(() => {
    let alive = true;
    const element = video.current;
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera access is unavailable. You can upload an image instead.');
      return;
    }
    void navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'environment' }, audio: false }).then(stream => {
      if (!alive || !element) { stream.getTracks().forEach(track => track.stop()); return; }
      acquiredStream.current = stream;
      element.srcObject = stream;
    }).catch(() => { if (alive) setError('Camera access failed. Check browser permissions or upload an image.'); });
    return () => {
      alive = false;
      burst.current?.abort();
      acquiredStream.current?.getTracks().forEach(track => track.stop());
      acquiredStream.current = undefined;
      if (element) element.srcObject = null;
    };
  }, []);

  function readFrame() {
    const element = video.current;
    if (!element?.videoWidth) throw new Error('The camera image is unavailable.');
    const canvas = document.createElement('canvas');
    canvas.width = element.videoWidth;
    canvas.height = element.videoHeight;
    canvas.getContext('2d')?.drawImage(element, 0, 0);
    return canvasBlob(canvas);
  }

  async function frame() {
    if (!video.current?.videoWidth) return;
    try { latestCapture.current(await readFrame()); }
    catch (cause) { setError(errorMessage(cause)); }
  }

  async function takeBurst() {
    if (!captureBurst || burst.current) return;
    const controller = new AbortController();
    burst.current = controller;
    setFrames(0);
    try {
      const blobs: Blob[] = [];
      for (let index = 0; index < 5; index++) {
        if (index) await new Promise(resolve => setTimeout(resolve, 400));
        if (controller.signal.aborted) return;
        blobs.push(await readFrame());
        if (controller.signal.aborted) return;
        setFrames(blobs.length);
      }
      captureBurst(blobs);
    } catch (cause) {
      if (!controller.signal.aborted) setError(errorMessage(cause));
    } finally {
      burst.current = null;
      if (!controller.signal.aborted) setFrames(null);
    }
  }

  useEffect(() => {
    if (!isReady || !isLive) return;
    const timer = window.setInterval(() => { void frame(); }, 500);
    return () => clearInterval(timer);
  }, [isLive, isReady]);

  return <div className="camera">
    {error ? <div className="camera-error" role="alert"><VideoOff size={21} /> {error}</div> : <>
      <video ref={video} autoPlay muted playsInline aria-label="Camera preview" onLoadedData={() => setReady(true)} />
      <div className="row-actions"><button type="button" className="button" disabled={!isReady || frames !== null} onClick={() => { void frame(); }}><Camera size={16} /> Capture frame</button>
        {captureBurst && <button type="button" className="button" disabled={!isReady || frames !== null} onClick={() => { void takeBurst(); }}>Capture 5 frames</button>}
        {continuous && <button type="button" className="button" disabled={!isReady} aria-pressed={isLive} onClick={() => setLive(value => !value)}>{isLive ? 'Pause live predictions' : 'Start live predictions'}</button>}
      </div>
      {frames !== null && <small role="status">Captured {frames} of 5 frames</small>}
    </>}
  </div>;
}
