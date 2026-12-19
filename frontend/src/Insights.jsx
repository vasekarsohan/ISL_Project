import { useEffect, useState } from 'react';
import { ArrowRight, CheckCircle2, Database } from 'lucide-react';
import { getJson } from './api';

const stages = [
  { title: 'Multi-Modal Capture', subtitle: 'Camera, video upload & microphone', description: 'Capture a short sign from the browser or upload a clip. The operator can type English or record a response.', details: ['Browser media capture', 'Clip upload', 'English speech transcription'] },
  { title: 'Landmark Extraction', subtitle: 'MediaPipe hands & pose', description: 'Extract hand and body landmarks from 16 sampled video frames to create the recognition input.', details: ['16 sampled frames', '21 landmarks per hand', 'Body-relative motion features'] },
  { title: 'ISL Recognition', subtitle: 'Word, phrase, and full sentence classifiers', description: 'Choose a 49-class word model, an 8-class phrase model, or a 97-label sentence model. The VaniSetu vision-language decoder is a blueprint stage.', details: ['49 word classes', '8 phrase labels', '97 sentence gloss labels'] },
  { title: 'Bi-Directional Output', subtitle: 'Speech & signing avatar', description: 'Read or speak recognized labels. Translate supported English into glosses and render the corresponding hand, face, and body motion.', details: ['Browser text-to-speech', 'ISL gloss sequence', 'Landmark-driven SVG avatar'] },
];

export function PipelineModule() {
  const [stage, setStage] = useState(2);
  const active = stages[stage];
  return (
    <div className="space-y-6">
      <div className="bg-white rounded-2xl border border-[#E5E7EB] p-6 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold">Multi-Modal HCI & Vision-Language Pipeline</h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">Explore the four stages of the VaniSetu architecture.</p>
        </div>
        <div className="min-w-52 rounded-xl border border-[#E5E7EB] bg-[#FAFAFA] p-3.5 text-xs">
          <p className="font-medium text-slate-600 mb-2">Active stage</p>
          <div className="h-2.5 rounded-full bg-slate-200 overflow-hidden flex gap-0.5">{stages.map((item, index) => <span key={item.title} className={'flex-1 ' + (index === stage ? 'bg-indigo-600' : 'bg-indigo-300')} />)}</div>
          <p className="mt-2 font-mono text-indigo-700">{active.title}</p>
        </div>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {stages.map((item, index) => (
          <button key={item.title} onClick={() => setStage(index)} aria-pressed={stage === index}
            className={'text-left p-5 rounded-2xl border bg-white transition-all ' + (stage === index ? 'border-indigo-600 ring-2 ring-indigo-500/15' : 'border-[#E5E7EB] hover:border-slate-300')}>
            <div className="flex items-center justify-between mb-3 text-xs"><span className="font-mono font-bold text-indigo-700">STAGE 0{index + 1}</span><ArrowRight size={15} className="text-indigo-600" /></div>
            <h2 className="text-sm font-semibold">{item.title}</h2><p className="text-xs font-medium text-indigo-700 mt-0.5">{item.subtitle}</p>
            <p className="text-xs text-slate-600 mt-2.5 leading-relaxed">{item.description}</p>
          </button>
        ))}
      </div>
      <section className="bg-white rounded-2xl border border-[#E5E7EB] p-6">
        <h2 className="text-lg font-semibold">{active.title}</h2>
        <div className="mt-4 grid grid-cols-1 sm:grid-cols-3 gap-3">{active.details.map(detail => <div key={detail} className="p-3 rounded-xl bg-[#FAFAFA] border border-[#E5E7EB] text-xs font-mono flex items-start gap-2"><CheckCircle2 size={15} className="text-emerald-700 shrink-0" />{detail}</div>)}</div>
      </section>
    </div>
  );
}

export function DatasetBenchmarkModule() {
  const [models, setModels] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    getJson('/api/benchmarks', { signal: controller.signal }).then(setModels).catch(failure => {
      if (failure.name !== 'AbortError') setError(failure.message);
    });
    return () => controller.abort();
  }, []);

  if (!models?.length) return <p className="p-5 text-sm text-slate-600" role="status">{error || (models ? 'Benchmark reports are unavailable.' : 'Loading benchmark reports…')}</p>;
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {models.flatMap(model => [[`${model.name} classes`, model.classes, model.dataset], [`${model.name} test clips`, model.clips, 'Held-out split']]).map(([label, value, note]) => (
          <div key={label} className="bg-white rounded-2xl border border-[#E5E7EB] p-5"><div className="text-xs font-medium text-slate-600">{label}</div><div className="text-2xl font-bold font-mono mt-1.5">{value}</div><div className="text-xs text-slate-600 mt-1">{note}</div></div>
        ))}
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <section className="lg:col-span-7 bg-white rounded-2xl border border-[#E5E7EB] p-6">
          <div className="flex items-center justify-between mb-4"><h1 className="text-base font-semibold">Quantitative Evaluation</h1><Database size={18} className="text-slate-600" /></div>
          <div className="overflow-x-auto"><table className="w-full text-left border-collapse text-xs">
            <thead className="text-slate-600 border-b border-[#E5E7EB]"><tr><th className="py-2">Model</th><th>Top-1 accuracy</th><th>Macro F1</th><th>Correct clips</th></tr></thead>
            <tbody className="divide-y divide-[#E5E7EB]">{models.map(model => <tr key={model.name} className="bg-indigo-50/50"><th className="py-3 pr-2 font-medium">{model.name}</th><td>{(model.accuracy * 100).toFixed(2)}%</td><td>{model.macro_f1.toFixed(3)}</td><td>{model.correct}/{model.clips}</td></tr>)}</tbody>
          </table></div>
        </section>
        <section className="lg:col-span-5 bg-white rounded-2xl border border-[#E5E7EB] p-6 space-y-4">
          <h2 className="text-base font-semibold">Held-out Clip Accuracy</h2>
          {models.map(model => <div key={model.name}><div className="flex justify-between text-xs mb-1"><span>{model.name}</span><span className="font-mono text-indigo-700">{(model.accuracy * 100).toFixed(2)}%</span></div><progress aria-label={model.name} value={model.accuracy} max="1" className="h-2 w-full accent-indigo-600" /></div>)}
          <p className="text-xs text-slate-600">Exact duplicates were grouped before splitting. Signer IDs were unavailable, so these scores measure generalization across clips.</p>
        </section>
      </div>
    </div>
  );
}
