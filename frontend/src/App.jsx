import { useEffect, useState } from 'react';
import { getJson } from './api';
import { DatasetBenchmarkModule, PipelineModule } from './Insights';
import { SessionTranscript, SidebarNav, TopHeader } from './shell';
import { SignToSpeechCard } from './SignToSpeech';
import { SpeechToSignCard } from './SpeechToSign';
import { AppStateContext, NAV_MODULES } from './studio-data';

export default function App() {
  const [activeModule, setActiveModule] = useState('translator');
  const [translatorMode, setTranslatorMode] = useState('split');
  const [showBlueprint, setShowBlueprint] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [transcript, setTranscript] = useState([]);
  const [vocabulary, setVocabulary] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    getJson('/api/vocabulary', { signal: controller.signal }).then(setVocabulary).catch(() => {});
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const handleKeyDown = event => {
      if (event.key === 'Escape') setMobileDrawerOpen(false);
      if (event.ctrlKey || event.altKey || event.metaKey || event.target.closest?.('input, textarea, select, [contenteditable]')) return;
      const target = NAV_MODULES[Number(event.key) - 1];
      if (target) setActiveModule(target.id);
      else if (event.key.toLowerCase() === 'b') setShowBlueprint(previous => !previous);
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  function addTurn(turn) {
    const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    setTranscript(previous => [...previous, { ...turn, id: crypto.randomUUID(), time }]);
  }

  function exportTranscript() {
    const lines = transcript.map(({ time, role, gloss, text }) =>
      `[${time}] (${role === 'signer' ? 'ISL Signer' : 'Operator'})\nGloss: ${gloss}\nText: ${text}`);
    const file = new Blob(['VaniSetu ISL — Session Transcript\n\n', lines.join('\n\n')], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(file);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'vanisetu-isl-transcript.txt';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const inTranslator = activeModule === 'translator' || activeModule === 'words';
  const mode = activeModule === 'words' ? 'word' : 'phrase';
  return (
    <AppStateContext.Provider value={{ showBlueprint, setShowBlueprint }}>
      <div className="min-h-screen bg-white text-[#111827] font-sans antialiased flex selection:bg-indigo-100 selection:text-indigo-900">
        <SidebarNav activeModule={activeModule} setActiveModule={setActiveModule} collapsed={sidebarCollapsed}
          setCollapsed={setSidebarCollapsed} mobileOpen={mobileDrawerOpen} setMobileOpen={setMobileDrawerOpen} />
        <div className="flex-1 flex flex-col min-w-0 bg-[#FAFAFA]/50">
          <TopHeader activeModule={activeModule} translatorMode={translatorMode} setTranslatorMode={setTranslatorMode}
            onOpenMobileNav={() => setMobileDrawerOpen(true)} />
          <main className="flex-1 max-w-[1360px] w-full mx-auto px-4 sm:px-6 py-6">
            {inTranslator && (
              <div className="space-y-5" key={mode}>
                <div className={translatorMode === 'split' ? 'grid grid-cols-1 xl:grid-cols-12 gap-5' : 'max-w-4xl mx-auto'}>
                  {translatorMode !== 'operator' && (
                    <div className="min-w-0 xl:col-span-7"><SignToSpeechCard mode={mode} onAddTurn={addTurn} /></div>
                  )}
                  {translatorMode !== 'signer' && (
                    <div className="min-w-0 xl:col-span-5"><SpeechToSignCard mode={mode} onAddTurn={addTurn} vocabulary={vocabulary} /></div>
                  )}
                </div>
                <SessionTranscript transcript={transcript} onClear={() => setTranscript([])} onExport={exportTranscript} />
              </div>
            )}
            {activeModule === 'pipeline' && <PipelineModule />}
            {activeModule === 'benchmarks' && <DatasetBenchmarkModule />}
          </main>
        </div>
      </div>
    </AppStateContext.Provider>
  );
}
