import { useContext, useState } from 'react';
import { ChevronDown, ChevronRight, ChevronUp, Columns2, Download, Headphones, Keyboard, Layers, Menu, MessageSquare, PanelLeftClose, PanelLeftOpen, Trash2, UserCheck, X } from 'lucide-react';
import { AppStateContext, NAV_MODULES } from './studio-data';

export function WireframeBadge({ id, label, spec, position = 'top-right' }) {
  const { showBlueprint } = useContext(AppStateContext);
  if (!showBlueprint) return null;

  const posMap = {
    'top-left': 'top-2.5 left-2.5',
    'top-right': 'top-2.5 right-2.5',
    'bottom-left': 'bottom-2.5 left-2.5',
    'bottom-right': 'bottom-2.5 right-2.5'
  };

  return (
    <div
      className={`absolute ${posMap[position]} z-30 pointer-events-none select-none inline-flex items-center gap-1.5 bg-[#111827]/95 text-white border border-indigo-400/60 px-2 py-1 rounded-md text-[10px] font-mono shadow-sm`}
    >
      <span className="px-1 py-0.2 bg-[#4F46E5] text-white font-bold rounded-xs">{id}</span>
      <span className="font-semibold text-slate-100">{label}</span>
      {spec && <span className="text-indigo-200 hidden sm:inline">· {spec}</span>}
    </div>
  );
}

export function SidebarNav({
  activeModule,
  setActiveModule,
  collapsed,
  setCollapsed,
  mobileOpen,
  setMobileOpen
}) {
  const { showBlueprint, setShowBlueprint } = useContext(AppStateContext);

  const renderNavContent = (isDrawer = false) => {
    const isCompact = !isDrawer && collapsed;

    return (
      <div className="flex flex-col h-full bg-[#FFFFFF] border-r border-[#E5E7EB] select-none">
        {/* Brand Header */}
        <div className={`h-16 border-b border-[#E5E7EB] flex items-center ${isCompact ? 'justify-center px-2' : 'justify-between px-4'}`}>
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-[#111827] text-white flex items-center justify-center shrink-0">
              <svg viewBox="0 0 24 24" className="w-4 h-4" fill="none" stroke="currentColor" strokeWidth="2.2">
                <path d="M7 11V6a2 2 0 0 1 4 0v5" strokeLinecap="round" />
                <path d="M11 10V4a2 2 0 0 1 4 0v7" strokeLinecap="round" />
                <path
                  d="M15 11V6a2 2 0 0 1 4 0v8a6 6 0 0 1-6 6h-2a6 6 0 0 1-5.2-3L4 14a2 2 0 0 1 3-2.5L9 13"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            {!isCompact && (
              <div className="min-w-0">
                <div className="text-sm font-semibold tracking-tight text-[#111827] truncate">
                  VaniSetu ISL
                </div>
                <div className="text-[10px] font-mono text-slate-500 truncate">
                  PS-7 • VLM + HCI Studio
                </div>
              </div>
            )}
          </div>

          {isDrawer ? (
            <button
              onClick={() => setMobileOpen(false)}
              className="p-1.5 rounded-lg text-slate-500 hover:bg-slate-100"
              aria-label="Close navigation drawer"
            >
              <X className="w-4 h-4" />
            </button>
          ) : (
            !isCompact && (
              <button
                onClick={() => setCollapsed(true)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-[#111827] hover:bg-slate-100 transition-colors"
                title="Collapse sidebar"
              >
                <PanelLeftClose className="w-4 h-4" />
              </button>
            )
          )}
        </div>

        {/* Expand button when collapsed */}
        {isCompact && (
          <div className="pt-3 flex justify-center">
            <button
              onClick={() => setCollapsed(false)}
              className="p-2 rounded-lg text-slate-400 hover:text-[#111827] hover:bg-slate-100 transition-colors"
              title="Expand sidebar"
            >
              <PanelLeftOpen className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* Numbered Module Links */}
        <div className="flex-1 py-4 px-2.5 space-y-1.5 overflow-y-auto">
          {!isCompact && (
            <div className="px-2 pb-1 text-[10px] font-mono uppercase tracking-wider text-slate-400">
              Research Modules
            </div>
          )}

          {NAV_MODULES.map(mod => {
            const Icon = mod.icon;
            const isActive = activeModule === mod.id;

            return (
              <button
                key={mod.id}
                onClick={() => {
                  setActiveModule(mod.id);
                  if (isDrawer) setMobileOpen(false);
                }}
                title={isCompact ? `${mod.num} ${mod.title}` : undefined}
                className={`w-full group flex items-center ${
                  isCompact ? 'justify-center p-2.5' : 'gap-3 px-3 py-2.5'
                } rounded-xl text-left transition-all border ${
                  isActive
                    ? 'bg-[#FAFAFA] border-[#E5E7EB] shadow-2xs text-[#111827]'
                    : 'border-transparent text-slate-600 hover:bg-[#FAFAFA] hover:text-[#111827]'
                }`}
              >
                <div
                  className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 transition-colors ${
                    isActive
                      ? 'bg-[#4F46E5] text-white'
                      : 'bg-slate-100 text-slate-500 group-hover:text-[#111827]'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                </div>

                {!isCompact && (
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-xs font-semibold truncate">{mod.title}</span>
                      <span
                        className={`text-[10px] font-mono px-1.5 py-0.2 rounded ${
                          isActive ? 'bg-indigo-50 text-[#4F46E5] font-semibold' : 'text-slate-400'
                        }`}
                      >
                        {mod.num}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-500 truncate mt-0.5">{mod.subtitle}</div>
                  </div>
                )}
              </button>
            );
          })}
        </div>

        {/* Blueprint toggle and shortcuts */}
        <div className="p-3 border-t border-[#E5E7EB] space-y-2.5 bg-[#FAFAFA]/60">
          {!isCompact ? (
            <>
              <button
                onClick={() => setShowBlueprint(b => !b)}
                className={`w-full flex items-center justify-between px-2.5 py-2 rounded-lg text-xs font-medium border transition-all ${
                  showBlueprint
                    ? 'bg-[#4F46E5] text-white border-[#4F46E5]'
                    : 'bg-white text-slate-700 border-[#E5E7EB] hover:bg-slate-50'
                }`}
              >
                <span className="flex items-center gap-2">
                  <Layers className="w-3.5 h-3.5" />
                  Blueprint Specs
                </span>
                <span
                  className={`text-[10px] font-mono px-1.5 py-0.2 rounded ${
                    showBlueprint ? 'bg-indigo-500 text-white' : 'bg-slate-100 text-slate-500'
                  }`}
                >
                  B
                </span>
              </button>

              <div className="flex items-center justify-between px-1 pt-0.5 text-[10px] font-mono text-slate-400">
                <span className="flex items-center gap-1">
                  <Keyboard className="w-3 h-3" /> Keys 1–{NAV_MODULES.length}
                </span>
                <span>B: Wireframe</span>
              </div>
            </>
          ) : (
            <div className="flex flex-col items-center gap-2">
              <button
                onClick={() => setShowBlueprint(b => !b)}
                title="Toggle Blueprint Specs (Shortcut: B)"
                className={`p-2 rounded-lg border transition-colors ${
                  showBlueprint
                    ? 'bg-[#4F46E5] text-white border-[#4F46E5]'
                    : 'bg-white text-slate-600 border-[#E5E7EB] hover:bg-slate-50'
                }`}
              >
                <Layers className="w-4 h-4" />
              </button>
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <>
      {/* Desktop Fixed Sidebar Rail */}
      <aside
        className={`hidden lg:block shrink-0 transition-all duration-200 ${
          collapsed ? 'w-[68px]' : 'w-[236px]'
        }`}
      >
        <div className={`fixed top-0 bottom-0 left-0 z-30 transition-all duration-200 ${collapsed ? 'w-[68px]' : 'w-[236px]'}`}>
          {renderNavContent(false)}
        </div>
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/30 backdrop-blur-2xs"
            onClick={() => setMobileOpen(false)}
          />
          <div className="relative w-[256px] max-w-[82vw] h-full z-10">
            {renderNavContent(true)}
          </div>
        </div>
      )}
    </>
  );
}

export function TopHeader({ activeModule, translatorMode, setTranslatorMode, onOpenMobileNav }) {
  const { showBlueprint, setShowBlueprint } = useContext(AppStateContext);
  const currentMod = NAV_MODULES.find(m => m.id === activeModule) || NAV_MODULES[0];

  return (
    <header className="sticky top-0 z-20 bg-[#FFFFFF]/95 backdrop-blur-md border-b border-[#E5E7EB]">
      <div className="px-4 sm:px-6 min-h-16 py-2.5 flex flex-wrap items-center justify-between gap-3">
        {/* Left: Mobile Menu Button + Breadcrumb Title */}
        <div className="flex items-center gap-3 min-w-0">
          <button
            onClick={onOpenMobileNav}
            className="lg:hidden p-2 rounded-lg border border-[#E5E7EB] text-slate-700 hover:bg-[#FAFAFA]"
            aria-label="Open navigation"
          >
            <Menu className="w-4 h-4" />
          </button>

          <div className="min-w-0">
            <div className="flex items-center gap-1.5 text-xs text-slate-500">
              <span className="font-mono text-slate-400">VaniSetu</span>
              <ChevronRight className="w-3.5 h-3.5 text-slate-300" />
              <span className="font-mono text-[#4F46E5] font-semibold">{currentMod.num}</span>
              <ChevronRight className="w-3.5 h-3.5 text-slate-300" />
              <span className="font-semibold text-[#111827] truncate">{currentMod.title}</span>
            </div>
            <p className="text-xs text-slate-500 truncate mt-0.5 hidden sm:block">
              {currentMod.description}
            </p>
          </div>
        </div>

        {/* Translator modes and mobile blueprint toggle */}
        <div className="flex items-center gap-2.5 flex-wrap">
          {(activeModule === 'translator' || activeModule === 'words') && (
            <div
              role="group"
              aria-label="Translator View Mode"
              className="inline-flex items-center bg-[#FAFAFA] p-1 rounded-xl border border-[#E5E7EB]"
            >
              {[
                { id: 'split', label: 'Split Bi-Directional', short: 'Split', icon: Columns2 },
                { id: 'signer', label: 'Signer Mode (ISL → Voice)', short: 'Signer', icon: UserCheck },
                { id: 'operator', label: 'Operator Mode (Voice → ISL)', short: 'Operator', icon: Headphones }
              ].map(mode => {
                const Icon = mode.icon;
                const active = translatorMode === mode.id;
                return (
                  <button
                    key={mode.id}
                    onClick={() => setTranslatorMode(mode.id)}
                    className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
                      active
                        ? 'bg-white text-[#111827] shadow-2xs border border-[#E5E7EB]'
                        : 'text-slate-600 hover:text-[#111827]'
                    }`}
                  >
                    <Icon className={`w-3.5 h-3.5 ${active ? 'text-[#4F46E5]' : 'text-slate-400'}`} />
                    <span className="hidden xl:inline">{mode.label}</span>
                    <span className="xl:hidden">{mode.short}</span>
                  </button>
                );
              })}
            </div>
          )}

          {/* Mobile Blueprint Toggle */}
          <button
            onClick={() => setShowBlueprint(b => !b)}
            className={`lg:hidden p-2 rounded-lg border text-xs font-medium ${
              showBlueprint
                ? 'bg-[#4F46E5] text-white border-[#4F46E5]'
                : 'bg-white text-slate-700 border-[#E5E7EB]'
            }`}
            title="Toggle Blueprint Specs"
          >
            <Layers className="w-4 h-4" />
          </button>
        </div>
      </div>
    </header>
  );
}

export function SessionTranscript({ transcript, onClear, onExport }) {
  const [expanded, setExpanded] = useState(true);

  return (
    <section className="bg-[#FFFFFF] rounded-2xl border border-[#E5E7EB] shadow-2xs overflow-hidden relative">
      <WireframeBadge
        id="WF-03"
        label="Session Transcript Log"
        spec="Bi-Directional Exportable Record"
        position="top-right"
      />

      <div className="px-5 py-3 border-b border-[#E5E7EB] flex flex-wrap items-center justify-between gap-2 bg-[#FAFAFA]">
        <button
          onClick={() => setExpanded(e => !e)}
          aria-expanded={expanded}
          className="flex items-center gap-2 text-left"
        >
          <MessageSquare className="w-4 h-4 text-slate-500" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[#111827]">
            Bi-Directional Session Log
          </span>
          <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-white border border-[#E5E7EB] text-slate-600">
            {transcript.length} turns
          </span>
          {expanded ? (
            <ChevronUp className="w-4 h-4 text-slate-400" />
          ) : (
            <ChevronDown className="w-4 h-4 text-slate-400" />
          )}
        </button>

        <div className="flex items-center gap-2">
          <button
            onClick={onExport}
            disabled={transcript.length === 0}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white hover:bg-slate-50 text-[#111827] border border-[#E5E7EB] text-xs font-medium transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            Export .txt
          </button>
          <button
            onClick={onClear}
            disabled={transcript.length === 0}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white hover:bg-rose-50 text-slate-600 hover:text-rose-700 border border-[#E5E7EB] text-xs font-medium transition-colors"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear
          </button>
        </div>
      </div>

      {expanded && (
        <div className="p-4 max-h-52 overflow-y-auto space-y-2.5">
          {transcript.length === 0 ? (
            <div className="text-center py-6 text-xs text-slate-400">
              No turns recorded yet. Recognize a clip or sign an English response.
            </div>
          ) : (
            transcript.map(turn => {
              const isSigner = turn.role === 'signer';
              return (
                <div
                  key={turn.id}
                  className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 p-3 rounded-xl bg-[#FAFAFA] border border-[#E5E7EB]"
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <span
                        className={`text-[10px] font-mono font-bold uppercase px-2 py-0.5 rounded ${
                          isSigner
                            ? 'bg-emerald-50 text-[#059669] border border-emerald-200'
                            : 'bg-indigo-50 text-[#4F46E5] border border-indigo-200'
                        }`}
                      >
                        {isSigner ? 'ISL Signer → Voice' : 'Operator → ISL Avatar'}
                      </span>
                      <span className="text-[11px] font-mono text-slate-400">{turn.time}</span>
                    </div>
                    <p className="text-sm font-medium text-[#111827]">{turn.text}</p>
                  </div>

                  <div className="font-mono text-[11px] text-slate-600 bg-white px-2.5 py-1 rounded-lg border border-[#E5E7EB] shrink-0">
                    {turn.gloss}
                  </div>
                </div>
              );
            })
          )}
        </div>
      )}
    </section>
  );
}
