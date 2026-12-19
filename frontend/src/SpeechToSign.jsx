import { useEffect, useRef, useState } from 'react';
import { Mic, Square, Pause, Play, RotateCcw, Send } from 'lucide-react';
import { getJson, sendMedia } from './api';
import { WireframeBadge } from './shell';
import { SigningAvatar } from './SigningAvatar';
import { useCapture } from './useCapture';

export function SpeechToSignCard({ mode, onAddTurn, vocabulary }) {
  const word = mode === 'word';
  const [input, setInput] = useState('');
  const [suggestion, setSuggestion] = useState('');
  const [animation, setAnimation] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [speed, setSpeed] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const frameRef = useRef(0);
  const pending = useRef(null);
  const [devices, setDevices] = useState([]);
  const [deviceId, setDeviceId] = useState('');
  const [wordFilter, setWordFilter] = useState('');
  const mic = useCapture('audio');
  const inputId = `speaker-input-${mode}`;

  useEffect(() => () => pending.current?.abort(), []);

  useEffect(() => {
    if (!playing || !animation) return;
    const last = animation.frames.length - 1;
    const startFrame = frameRef.current;
    let startedAt;
    let next;
    function tick(now) {
      startedAt ??= now;
      const index = Math.min(last, startFrame + Math.floor((now - startedAt) * animation.fps * speed / 1000));
      frameRef.current = index;
      setFrame(index);
      if (index === last) setPlaying(false);
      else next = requestAnimationFrame(tick);
    }
    next = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(next);
  }, [animation, playing, speed]);


  function seek(index) {
    setPlaying(false);
    frameRef.current = index;
    setFrame(index);
  }

  function togglePlayback() {
    if (playing) setPlaying(false);
    else {
      if (frame === animation.frames.length - 1) seek(0);
      setPlaying(true);
    }
  }

  async function translate(text, signal) {
    setSuggestion('');
    setInput(text);
    setAnimation(null);
    seek(0);
    const data = await getJson('/api/animate', {
      method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: text.trim(), mode, allow_mapping: !word }),
    });
    if (data.suggestedPhrase) { setSuggestion(data.suggestedPhrase); return; }
    setAnimation(data);
    setPlaying(!window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    onAddTurn({ role: 'speaker', gloss: data.glosses.flat().map(gloss => `[${gloss}]`).join(' '), text });
  }

  async function submit(getText) {
    const controller = new AbortController();
    pending.current = controller;
    setError('');
    setBusy(true);
    try {
      const text = await getText(controller.signal);
      if (!controller.signal.aborted) await translate(text, controller.signal);
    } catch (failure) {
      if (failure.name !== 'AbortError') setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    const media = navigator.mediaDevices;
    let active = true;
    async function refresh() {
      try {
        const inputs = (await media.enumerateDevices()).filter(d => d.kind === 'audioinput' && d.deviceId);
        if (active) setDevices(inputs);
      } catch { /* Recording reports permission and device errors on demand. */ }
    }
    if (media) {
      refresh();
      media.addEventListener('devicechange', refresh);
    }
    return () => { active = false; media?.removeEventListener('devicechange', refresh); };
  }, [mic.stream]);


  function recordSpeech() {
    if (mic.recording) { mic.stop(); return; }
    submit(async signal => {
      let audio;
      try { audio = await mic.record(15000, deviceId); } finally { mic.close(); }
      if (signal.aborted) throw new DOMException('Capture canceled', 'AbortError');
      return (await sendMedia('/api/transcribe', audio, signal)).text;
    });
  }

  const glosses = animation?.glosses.flat() || [];
  const activeIndex = animation?.starts.findLastIndex(start => start <= frame);
  const examples = word ? vocabulary?.wordExamples || ['water', 'hello', 'food'] : vocabulary?.phraseExamples || ['Bring me food.', 'I am hungry.', 'Hello!'];
  return (
    <section className="bg-white rounded-2xl border border-[#E5E7EB] shadow-2xs flex flex-col overflow-hidden relative">
      <WireframeBadge id="WF-02" label="Speaker Response → ISL Avatar" spec="ISL gloss + landmark animation" />
      <div className="px-5 py-3.5 border-b border-[#E5E7EB] flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold flex items-center gap-2.5"><span className="w-2.5 h-2.5 rounded-full bg-[#4F46E5]" />{word ? 'English Word → ISL Avatar' : 'Speaker Response → ISL Avatar'}</h2>
        <div className="flex items-center gap-1 bg-[#FAFAFA] p-0.5 rounded-lg border border-[#E5E7EB]" aria-label="Playback speed" role="group">
          {[0.5, 0.75, 1, 1.25].map(rate => <button key={rate} onClick={() => setSpeed(rate)} aria-pressed={speed === rate}
            className={'px-2 py-1 rounded text-[11px] font-mono ' + (speed === rate ? 'bg-white text-indigo-700 shadow-2xs' : 'text-slate-600')}>{rate}x</button>)}
        </div>
      </div>
      <div className="relative h-[390px] pb-10 bg-[#FAFAFA] border-b border-[#E5E7EB] flex flex-col items-center justify-center overflow-hidden">
        <SigningAvatar animation={animation} frame={frame} />
        <div className="absolute top-3 right-3 flex items-center gap-1.5">
          <button disabled={!animation} onClick={togglePlayback} aria-label={playing ? 'Pause animation' : 'Play animation'} className="p-2 bg-white rounded-md border border-[#E5E7EB]">{playing ? <Pause size={14} /> : <Play size={14} />}</button>
          <button disabled={!animation} onClick={() => { seek(0); setPlaying(true); }} aria-label="Restart animation" className="p-2 bg-white rounded-md border border-[#E5E7EB]"><RotateCcw size={14} /></button>
        </div>
        <div className="absolute bottom-2.5 inset-x-3 flex flex-wrap items-center justify-between gap-2 bg-white/95 border border-[#E5E7EB] px-3 py-1.5 rounded-lg text-[11px] text-slate-600">
          <div>Signing Gloss <strong className="ml-1 font-mono text-indigo-700" data-playing-gloss>{animation ? `[${animation.labels[frame]}]` : 'Ready'}</strong></div>
          {animation && <input type="range" min="0" max={animation.frames.length - 1} value={frame} aria-label="Animation position" className="accent-indigo-600" onChange={event => seek(Number(event.target.value))} />}
        </div>
      </div>
      <div className="px-5 py-3 bg-[#FAFAFA] border-b border-[#E5E7EB]">
        <div className="flex items-center justify-between mb-1.5 text-[11px] text-slate-600"><span className="font-semibold uppercase tracking-wider">ISL Gloss Sequence</span><span className="font-mono">{glosses.length} {glosses.length === 1 ? 'sign' : 'signs'}</span></div>
        <div className="flex flex-wrap gap-1.5" data-gloss-sequence>
          {glosses.map((gloss, index) => <button key={index} onClick={() => seek(animation.starts[index])} className={'px-2.5 py-1 rounded-lg font-mono text-xs font-semibold border ' + (activeIndex === index ? 'bg-indigo-600 text-white border-indigo-600' : 'bg-white border-[#E5E7EB]')}>[{gloss}]</button>)}
          {!glosses.length && <p className="text-xs text-slate-600">{word ? 'Enter a supported word or dataset entry.' : 'Enter a short statement, greeting, or request.'}</p>}
        </div>
      </div>
      <div className="p-5 flex-1 flex flex-col justify-between bg-white">
        <form onSubmit={event => { event.preventDefault(); if (input.trim()) submit(() => input); }}>
          <label htmlFor={inputId} className="block text-xs font-semibold text-slate-600 mb-2">{word ? 'English word' : 'Hearing Speaker Input'}</label>
          <div className="flex items-center gap-2">
            <button type="button" onClick={recordSpeech} aria-label={mic.recording ? 'Finish dictation' : 'Record English speech'} disabled={mic.opening || busy && !mic.recording}
              className={'p-3 rounded-xl border shrink-0 ' + (mic.recording ? 'bg-rose-600 text-white border-rose-600' : 'bg-[#FAFAFA] border-[#E5E7EB]')}>
              {mic.recording ? <Square size={16} /> : <Mic size={16} />}<span className="text-xs">{mic.recording ? 'Stop' : 'Record'}</span>
            </button>
            <input id={inputId} type="text" maxLength={400} value={input} onChange={event => { setSuggestion(''); setInput(event.target.value); }} placeholder={word ? 'Try water' : 'Type or speak a response…'}
              className="min-w-0 flex-1 bg-white border border-[#E5E7EB] focus:border-[#4F46E5] focus:ring-2 focus:ring-indigo-500/15 rounded-xl px-3.5 py-2.5 text-sm placeholder:text-slate-500 focus:outline-none" />
            <button type="submit" disabled={busy || !input.trim()} className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-xl bg-[#4F46E5] hover:bg-indigo-700 text-white text-xs font-semibold shrink-0">Sign <Send size={14} /></button>
          </div>
          {devices.length > 0 && <label className="mt-2 block text-xs">Microphone
            <select className="ml-2 max-w-full" value={deviceId} disabled={busy} onChange={event => setDeviceId(event.target.value)}>
              <option value="">System default</option>
              {devices.filter(d => d.deviceId !== 'default').map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || 'Microphone ' + (i + 1)}</option>)}
            </select>
          </label>}
          {busy && <p className="mt-2 text-xs text-slate-600" role="status">{mic.recording ? 'Listening…' : 'Processing your input…'}</p>}
          {suggestion && <div className="mt-3 flex items-center gap-2 text-sm" role="status">
            <span>Suggested meaning: <strong>{suggestion}</strong></span>
            <button type="button" className="rounded border px-2 py-1" disabled={busy}
              onClick={() => submit(() => suggestion)}>Sign this</button>
          </div>}
          {error && <p className="mt-2 text-sm text-rose-700" role="alert">{error}</p>}
        </form>
        <div className="mt-3 pt-3 border-t border-[#E5E7EB]">
          <span className="block text-[10px] font-mono uppercase tracking-wider text-slate-600 mb-1.5">{word ? 'Try a word' : 'Quick Operator Replies'}</span>
          <div className="flex flex-wrap gap-1.5">{examples.map(example => <button key={example} disabled={busy} onClick={() => submit(() => example)} className="text-left text-[11px] px-2.5 py-1 rounded-lg bg-[#FAFAFA] hover:bg-indigo-50 border border-[#E5E7EB]">{example}</button>)}</div>
          {!word && vocabulary?.sentences && <details className="mt-3 text-xs text-slate-600">
            <summary className="cursor-pointer">Browse {vocabulary.sentences.length} dataset sentences</summary>
            <div className="mt-2 max-h-48 overflow-y-auto flex flex-wrap gap-2">
              {vocabulary.sentences.map(sentence => <button key={sentence} disabled={busy} onClick={() => submit(() => sentence)}
                className="rounded border px-2 py-1 text-left">{sentence}</button>)}
            </div>
          </details>}
          {word && vocabulary && <details className="text-xs text-slate-600 mt-3">
            <summary className="cursor-pointer">Browse {vocabulary.amritaWords?.length || vocabulary.words.length} Amrita vocabulary words</summary>
            <input type="search" aria-label="Search supported words" placeholder="Find a word…" value={wordFilter}
              onChange={event => setWordFilter(event.target.value)} className="mt-2 w-full rounded border px-2 py-2" />
            <div className="mt-2 max-h-48 overflow-y-auto flex flex-wrap gap-2">
              {(vocabulary.amritaWords?.length ? vocabulary.amritaWords : vocabulary.words).filter(entry => entry.includes(wordFilter.trim().toLowerCase())).map(entry =>
                <button key={entry} disabled={busy} onClick={() => submit(() => entry)} className="rounded border px-2 py-1 text-left">{entry}</button>)}
            </div>
          </details>}
        </div>
      </div>
    </section>
  );
}
