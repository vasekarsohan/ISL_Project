import { useEffect, useRef, useState } from 'react';

export function useCapture(kind) {
  const activeStream = useRef(null);
  const activeRecording = useRef(null);
  const generation = useRef(0);
  const [stream, setStream] = useState(null);
  const [opening, setOpening] = useState(false);
  const [recording, setRecording] = useState(false);

  function release() {
    generation.current += 1;
    activeStream.current?.getTracks().forEach(track => track.stop());
    activeStream.current = null;
  }

  useEffect(() => release, []);

  async function open() {
    if (activeStream.current) return activeStream.current;
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      throw new Error('Media capture requires a supported browser on HTTPS or localhost.');
    }
    const id = ++generation.current;
    setOpening(true);
    try {
      const constraints = kind === 'audio'
        ? { audio: true }
        : { video: {
          width: { ideal: 960 }, height: { ideal: 540 }, aspectRatio: { ideal: 16 / 9 },
          frameRate: { ideal: 24 }, facingMode: { ideal: 'user' },
        } };
      const input = await navigator.mediaDevices.getUserMedia(constraints);
      if (id !== generation.current) {
        input.getTracks().forEach(track => track.stop());
        throw new DOMException('Capture canceled', 'AbortError');
      }
      activeStream.current = input;
      setStream(input);
      return input;
    } catch (error) {
      if (error.name === 'NotAllowedError') throw new Error('Allow browser access to your camera or microphone and try again.');
      if (error.name === 'NotFoundError') throw new Error('The browser could not find a camera or microphone.');
      throw error;
    } finally {
      if (id === generation.current) setOpening(false);
    }
  }

  function close() {
    release();
    setStream(null);
    setOpening(false);
  }

  function stop() {
    if (activeRecording.current?.state === 'recording') activeRecording.current.stop();
  }

  async function record(milliseconds) {
    const input = await open();
    const id = generation.current;
    const recorder = new MediaRecorder(input);
    activeRecording.current = recorder;
    const chunks = [];
    let timeout;
    setRecording(true);
    try {
      return await new Promise((resolve, reject) => {
        recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
        recorder.onerror = event => reject(event.error || new Error('Recording failed.'));
        recorder.onstop = () => {
          if (id !== generation.current) reject(new DOMException('Capture canceled', 'AbortError'));
          else if (!chunks.length) reject(new Error('The recording was empty. Try again.'));
          else resolve(new Blob(chunks, { type: recorder.mimeType || chunks[0].type }));
        };
        recorder.start();
        timeout = setTimeout(stop, milliseconds);
      });
    } finally {
      clearTimeout(timeout);
      activeRecording.current = null;
      if (id === generation.current) setRecording(false);
    }
  }

  return { stream, opening, recording, open, close, record, stop };
}
