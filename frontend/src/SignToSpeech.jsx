import { useEffect, useRef, useState } from 'react';
import { Camera, Eye, EyeOff, FlipHorizontal2, Upload, Video, Volume2 } from 'lucide-react';
import { sendMedia } from './api';
import { WireframeBadge } from './shell';
import { RECOGNITION_CLASSES } from './studio-data';
import { useCapture } from './useCapture';

const control = 'inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[#E5E7EB] bg-white hover:bg-[#FAFAFA]';

function FramingGuide({ outline }) {
  return (
    <svg viewBox="0 0 450 260" className="w-full h-full absolute inset-0 pointer-events-none" aria-hidden="true">
      {!outline && <defs><pattern id="camera-grid" width="25" height="25" patternUnits="userSpaceOnUse"><path d="M25 0H0V25" stroke="#E5E7EB" fill="none" /></pattern></defs>}
      {!outline && <rect width="450" height="260" fill="url(#camera-grid)" />}
      <path d="M124 74V48h27m148 0h27v26m0 113v26h-27m-148 0h-27v-26" fill="none" stroke="#8176eb" strokeWidth="2" />
      {!outline && <g stroke="#9ba8bb" fill="#f1f5f9" strokeWidth="2">
        <ellipse cx="225" cy="87" rx="24" ry="31" />
        <path d="M166 191v-48q56-30 118 0v48Z" />
        <path d="m171 143-32 44-10-24m150-20 32 44 10-24" fill="none" stroke="#6366f1" />
        <circle cx="129" cy="163" r="5" /><circle cx="321" cy="163" r="5" />
      </g>}
    </svg>
  );
}

export function SignToSpeechCard({ mode, onAddTurn }) {
  const [guide, setGuide] = useState(true);
  const [sentenceScope, setSentenceScope] = useState('phrase');
  const [mirrorPreview, setMirrorPreview] = useState(true);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [error, setError] = useState('');
  const [clipUrl, setClipUrl] = useState('');
  const camera = useCapture('video');
  const preview = useRef(null);
  const pending = useRef(null);
  const word = mode === 'word';
  const recognitionMode = word ? 'word' : sentenceScope;

  useEffect(() => {
    if (preview.current) preview.current.srcObject = camera.stream;
  }, [camera.stream]);
  useEffect(() => () => { if (clipUrl) URL.revokeObjectURL(clipUrl); }, [clipUrl]);
  useEffect(() => () => { pending.current?.abort(); window.speechSynthesis?.cancel(); }, []);

  async function recognize(media) {
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setError('');
    setResult(null);
    try {
      const response = await sendMedia(`/api/recognize/${recognitionMode}`, media, controller.signal);
      setResult(response);
      onAddTurn({ role: 'signer', text: response.text, gloss: `[${response.text.toUpperCase()}]` });
    } catch (failure) {
      if (failure.name !== 'AbortError') setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  async function toggleCamera() {
    setError('');
    if (camera.stream) camera.close();
    else {
      try { await camera.open(); } catch (failure) {
        if (failure.name !== 'AbortError') setError(failure.message);
      }
    }
  }

  async function captureSign() {
    setError('');
      try { await recognize(await camera.record(word ? 5000 : 8000)); } catch (failure) {
      if (failure.name !== 'AbortError') setError(failure.message);
    }
  }

  function upload(event) {
    const file = event.target.files[0];
    event.target.value = '';
    if (!file) return;
    if (file.size > 25 * 1024 * 1024) { setError('Choose a clip smaller than 25 MB.'); return; }
    const format = { mp4: 'video/mp4', webm: 'video/webm', mov: 'video/quicktime' }[file.name.split('.').at(-1).toLowerCase()];
    if (!format) { setError('Choose an MP4, WebM, or MOV clip.'); return; }
    camera.close();
    setClipUrl(URL.createObjectURL(file));
    recognize(file.slice(0, file.size, format));
  }

  function speak() {
    if (!result || !window.speechSynthesis) return;
    if (speaking) { window.speechSynthesis.cancel(); setSpeaking(false); return; }
    const speech = new SpeechSynthesisUtterance(result.text);
    speech.lang = 'en-IN';
    speech.onend = () => setSpeaking(false);
    speech.onerror = () => setSpeaking(false);
    setSpeaking(true);
    window.speechSynthesis.speak(speech);
  }

  const status = busy ? 'Recognizing…' : camera.recording ? 'Recording sign…' : camera.stream ? 'Camera ready' : 'Camera off';
  return (
    <section className="bg-white rounded-2xl border border-[#E5E7EB] shadow-2xs flex flex-col overflow-hidden relative">
      <WireframeBadge id="WF-01" label="ISL Signer Pane" spec="MediaPipe landmarks + recognition model" />
      <div className="px-5 py-3.5 border-b border-[#E5E7EB] flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold flex items-center gap-2.5"><span className="w-2.5 h-2.5 rounded-full bg-emerald-600" />{word ? 'ISL Word → Text & Speech' : sentenceScope === 'sentence' ? 'ISL Sentence → Gloss & Speech' : 'ISL Phrase → Gloss & Speech'}</h2>
        <div className="flex flex-wrap items-center gap-2">
          {!word && <select aria-label="Sentence recognition vocabulary" value={sentenceScope} disabled={busy || camera.recording}
            onChange={event => setSentenceScope(event.target.value)} className={control}>
            <option value="phrase">8 phrase labels</option>
            <option value="sentence">97 sentence labels</option>
          </select>}
          <button onClick={() => setGuide(!guide)} aria-pressed={guide} className={control + (guide ? ' text-indigo-700' : '')}>
            {guide ? <Eye size={14} /> : <EyeOff size={14} />} Framing guide
          </button>
          <button onClick={toggleCamera} disabled={busy || camera.opening || camera.recording} className={control}>
            <Camera size={14} /> {camera.stream ? 'Camera On' : 'Start Camera'}
          </button>
        </div>
      </div>
      <div className="relative isolate aspect-video min-h-[280px] sm:min-h-[330px] max-h-[440px] bg-[#FAFAFA] border-b border-[#E5E7EB] overflow-hidden">
        {camera.stream ? <video ref={preview} autoPlay muted playsInline aria-label="Live camera preview"
          className={'absolute inset-0 h-full w-full object-cover ' + (mirrorPreview ? '-scale-x-100' : '')} />
          : clipUrl && <video src={clipUrl} controls playsInline aria-label="Uploaded sign video" className="absolute inset-0 h-full w-full object-contain" />}
        {guide && (!clipUrl || camera.stream) && <FramingGuide outline={Boolean(camera.stream)} />}
        <div className="absolute top-3 left-3 bg-white/95 border border-[#E5E7EB] rounded-lg px-2.5 py-1.5 flex items-center gap-2 text-[11px]" role="status">
          <span className={'w-2 h-2 rounded-full ' + (busy || camera.recording ? 'bg-amber-500' : camera.stream ? 'bg-emerald-600' : 'bg-slate-400')} />
          {status}{result && <span className="font-mono text-slate-500">| {result.processingMs} ms</span>}
        </div>
        {camera.stream && <button type="button" onClick={() => setMirrorPreview(value => !value)} aria-pressed={mirrorPreview}
          className={`${control} absolute bottom-3 left-3${mirrorPreview ? ' text-indigo-700' : ''}`}>
          <FlipHorizontal2 size={14} /> Mirror preview
        </button>}
        {result && !clipUrl && <div className="absolute bottom-3 right-3 bg-white/95 border border-[#E5E7EB] rounded-lg px-2.5 py-1.5 text-xs font-mono text-indigo-700">[{result.text.toUpperCase()}]</div>}
      </div>
      <div className="px-5 py-3 border-b border-[#E5E7EB] bg-[#FAFAFA] space-y-2.5">
        <div className="flex flex-wrap gap-2">
          <button className={control} onClick={camera.recording ? camera.stop : captureSign} disabled={busy || camera.opening}>
            <Video size={15} /> {camera.recording ? 'Finish recording' : 'Record sign'}
          </button>
          <label className={control + (busy || camera.recording ? ' opacity-50' : ' cursor-pointer focus-within:ring-2 focus-within:ring-indigo-500')}>
            <Upload size={14} /> Upload video
            <input aria-label="Upload video" className="sr-only" type="file" accept=".mp4,.webm,.mov" onChange={upload} disabled={busy || camera.recording || camera.opening} />
          </label>
        </div>
        <details className="text-xs text-slate-600"><summary className="cursor-pointer">{word ? 'All 49 Amrita word labels' : sentenceScope === 'sentence' ? '97 sentence gloss labels' : 'Supported phrases'}</summary>
          <p className="mt-2">{word ? RECOGNITION_CLASSES.word.join(' · ') : sentenceScope === 'sentence' ? 'ISL-CSLTR sentence-level corpus. The model predicts one of 97 gloss sequences.' : RECOGNITION_CLASSES.phrase.join(' · ')}</p>
        </details>
      </div>
      <div className="p-5 flex-1 flex flex-col justify-between bg-white">
        <div className="flex items-center justify-between gap-2 mb-2.5 text-xs font-semibold text-slate-500">
          <span>{word ? 'Predicted Word' : sentenceScope === 'sentence' ? 'Predicted Gloss Sequence' : 'Predicted Phrase'}</span><span className="px-2 py-1 rounded-md border border-[#E5E7EB] bg-[#FAFAFA]">{sentenceScope === 'sentence' && !word ? 'ISL gloss' : 'English'}</span>
        </div>
        <p role="status" className="text-base font-medium bg-[#FAFAFA] border border-[#E5E7EB] rounded-xl p-3.5 break-words">
          {result ? result.text : `Record or upload ${word ? 'one sign' : sentenceScope === 'sentence' ? 'one sentence-level sign clip' : 'a supported phrase'} to see the prediction.`}
        </p>
        {error && <p role="alert" className="mt-2 text-sm text-rose-700">{error}</p>}
        {result?.confidence != null && <p className="mt-2 text-xs text-slate-600">Model score {(result.confidence * 100).toFixed(1)}%{result.confidence < .5 && ' · Low confidence. Try a steady, well-lit 4–5 second clip with your upper body and both hands in frame.'}</p>}
        {result?.candidates?.length > 1 && <details className="mt-2 text-xs text-slate-600"><summary className="cursor-pointer">Alternative predictions</summary>
          <ul className="mt-2 space-y-1">{result.candidates.map(([name, score]) => <li key={name}>{name} · {(score * 100).toFixed(1)}%</li>)}</ul>
        </details>}
        <div className="mt-3.5 pt-3 border-t border-[#E5E7EB] flex items-center gap-3">
          <button onClick={speak} disabled={!result || !window.speechSynthesis} className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-[#111827] hover:bg-slate-800 text-white text-xs font-medium shrink-0">
            <Volume2 size={14} className="text-emerald-400" /> {speaking ? 'Stop Audio' : 'Speak Audio'}
          </button>
          <div aria-hidden="true" className="flex-1 flex items-center gap-1 h-7 px-3 rounded-lg bg-[#FAFAFA] border border-[#E5E7EB] overflow-hidden">
            {Array.from({ length: 24 }, (_, index) => <span key={index} style={{ height: `${18 + (index % 4) * 10}%` }} className={'flex-1 rounded-full ' + (speaking ? 'bg-indigo-500' : 'bg-slate-300')} />)}
          </div>
        </div>
      </div>
    </section>
  );
}
