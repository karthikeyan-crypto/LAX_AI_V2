/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useState } from 'react';
import {
  Copy,
  Check,
  FileCode,
  Folder,
  Download,
  ExternalLink,
  Cpu,
  HardDrive,
  Terminal,
  Cloud,
  Mic,
  ShieldCheck,
} from 'lucide-react';

interface PhaseGroup {
  phase: string;
  title: string;
  files: string[];
}

interface ManifestModel {
  id: string;
  name: string;
  subsystem: string;
  role: string;
  enabled_by_default: boolean;
  quantization: string;
  version: string;
  license: string;
  source_url: string;
  target_folder: string;
  required_files: string[];
  expected_size_mb: number;
  est_rss_mb: number;
  notes: string;
  disk_status?: 'cloud_instabox' | 'downloaded' | 'missing_on_disk';
  runtime_status?: 'active_by_default' | 'optional_idle';
}

const PHASE_GROUPS: PhaseGroup[] = [
  {
    phase: 'Repository & CI',
    title: 'README, Pinned Dependencies, Ruff Linter & GitHub Actions CI',
    files: [
      'README.md',
      'requirements.txt',
      'requirements-dev.txt',
      'requirements-train.txt',
      'pyproject.toml',
      '.github/workflows/ci.yml',
      'lax/model_manifest.json',
      'lax/evaluation/benchmark_dataset.json',
    ],
  },
  {
    phase: 'Core & IPC',
    title: 'Master Config, Personalization Overrides, Self-Describing Audio IPC & State Machine',
    files: [
      'lax/config.toml',
      'lax/config.example.toml',
      'lax/core/config.py',
      'lax/core/logging.py',
      'lax/core/state_machine.py',
      'lax/core/ipc.py',
    ],
  },
  {
    phase: 'Cloud LLM & Persona',
    title: 'Cloud-Only LLM Client, Configurable Persona Profiles & 5-Step Agent Planner',
    files: [
      'lax/brain/llm_client.py',
      'lax/brain/persona.py',
      'lax/brain/agent.py',
      'lax/brain/emotion.py',
      'lax/brain/context.py',
      'lax/brain/prompts/system_base.txt',
      'lax/brain/prompts/few_shot_examples.txt',
      'lax/brain/prompts/templates.txt',
    ],
  },
  {
    phase: 'Local Speech Pipeline',
    title: 'Continuous VAD Listening, Incremental Streaming ASR, Multi-Sample-Rate TTS & Echo Guard',
    files: [
      'lax/audio/capture.py',
      'lax/audio/playback.py',
      'lax/audio/vad.py',
      'lax/audio/continuous.py',
      'lax/audio/speaker.py',
      'lax/audio/asr.py',
      'lax/audio/tts.py',
      'lax/audio/barge_in.py',
      'lax/scripts/enroll_speaker.py',
    ],
  },
  {
    phase: 'Memory & Automation',
    title: 'SQLite3 + FTS5 Hybrid Memory & Fail-Closed Desktop Automation',
    files: [
      'lax/memory/schema.sql',
      'lax/memory/db.py',
      'lax/memory/retrieval.py',
      'lax/memory/consolidation.py',
      'lax/automation/allowlist.json',
      'lax/automation/audit.py',
      'lax/automation/tools/__init__.py',
      'lax/automation/registry.py',
    ],
  },
  {
    phase: 'GUI, Cloud Gateway & Tests',
    title: 'Tkinter Desktop GUI, InstaBox Cloud Setup, Benchmark Suite & Unit Tests',
    files: [
      'lax/main.py',
      'lax/gui/app.py',
      'lax/gui/avatar.py',
      'lax/scripts/setup_models.py',
      'lax/scripts/cloud_server_setup.py',
      'lax/scripts/benchmark.py',
      'lax/tests/test_hybrid_agent.py',
      'lax/tests/test_continuous_voice.py',
    ],
  },
];

export default function App() {
  const [files, setFiles] = useState<Record<string, string>>({});
  const [models, setModels] = useState<ManifestModel[]>([]);
  const [selectedFile, setSelectedFile] = useState<string>('lax/main.py');
  const [copied, setCopied] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<'code' | 'manifest' | 'cli'>('code');

  useEffect(() => {
    fetch('/api/lax/files')
      .then((r) => r.json())
      .then((data) => {
        if (data && data.files) {
          setFiles(data.files);
        }
      })
      .catch(() => {});

    fetch('/api/lax/manifest')
      .then((r) => r.json())
      .then((data) => {
        if (data && Array.isArray(data.models)) {
          setModels(data.models);
        }
      })
      .catch(() => {});
  }, []);

  const currentContent = files[selectedFile] || 'Loading file from workspace...';

  const handleCopyCurrent = () => {
    navigator.clipboard.writeText(currentContent);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadFile = (filename: string, content: string) => {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename.replace(/\//g, '_');
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <header className="flex items-center justify-between gap-6 px-6 py-4 border-b border-slate-800 bg-slate-900">
        <div className="flex items-center gap-3">
          <span className="text-lg font-bold tracking-tight text-slate-100 whitespace-nowrap">
            LAX — Local AI eXperience
          </span>
          <span className="hidden lg:inline-block text-xs font-medium text-slate-300 bg-slate-800/80 border border-slate-700 px-2.5 py-0.5 rounded">
            Personal AI Companion | Hybrid Voice AI Desktop Agent
          </span>
          <span className="hidden md:inline-block text-xs font-mono text-sky-400 bg-sky-950/60 border border-sky-800/60 px-2.5 py-0.5 rounded">
            Local Voice. Cloud Intelligence.
          </span>
        </div>
        <nav className="flex items-center gap-6 text-sm font-medium text-slate-400">
          <button
            onClick={() => setActiveTab('code')}
            className={`hover:text-slate-100 transition-colors whitespace-nowrap cursor-pointer ${
              activeTab === 'code' ? 'text-slate-100 underline underline-offset-4' : ''
            }`}
          >
            Source Inspector ({Object.keys(files).length || 43} Files)
          </button>
          <button
            onClick={() => setActiveTab('manifest')}
            className={`hover:text-slate-100 transition-colors whitespace-nowrap cursor-pointer ${
              activeTab === 'manifest' ? 'text-slate-100 underline underline-offset-4' : ''
            }`}
          >
            Model Manifest &amp; Status
          </button>
          <button
            onClick={() => setActiveTab('cli')}
            className={`hover:text-slate-100 transition-colors whitespace-nowrap cursor-pointer ${
              activeTab === 'cli' ? 'text-slate-100 underline underline-offset-4' : ''
            }`}
          >
            Architecture &amp; Reproduction
          </button>
        </nav>
        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={handleCopyCurrent}
            className="flex items-center gap-2 px-4 py-2 text-xs font-medium text-slate-950 bg-slate-100 rounded-lg hover:bg-white transition-colors whitespace-nowrap cursor-pointer"
          >
            {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? 'Copied File' : 'Copy Current File'}
          </button>
        </div>
      </header>

      {activeTab === 'code' && (
        <div className="flex-1 flex overflow-hidden">
          <aside className="w-84 border-r border-slate-800 bg-slate-900/60 overflow-y-auto p-4 space-y-5 shrink-0">
            {PHASE_GROUPS.map((group) => (
              <div key={group.phase} className="space-y-1.5">
                <div className="text-xs font-semibold text-slate-400 flex items-center gap-1.5">
                  <Folder className="w-3.5 h-3.5 text-slate-500" />
                  <span>
                    {group.phase}: {group.title}
                  </span>
                </div>
                <div className="space-y-0.5 pl-2">
                  {group.files.map((file) => {
                    const isSelected = file === selectedFile;
                    return (
                      <button
                        key={file}
                        onClick={() => setSelectedFile(file)}
                        className={`w-full text-left px-2.5 py-1.5 rounded-md text-xs font-mono transition-colors flex items-center gap-2 cursor-pointer ${
                          isSelected
                            ? 'bg-slate-800 text-slate-100 font-medium'
                            : 'text-slate-400 hover:text-slate-200 hover:bg-slate-900'
                        }`}
                      >
                        <FileCode className="w-3.5 h-3.5 shrink-0 text-slate-500" />
                        <span className="truncate">{file}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </aside>

          <main className="flex-1 flex flex-col overflow-hidden bg-slate-950">
            <div className="flex items-center justify-between px-6 py-3 border-b border-slate-800 bg-slate-900/40">
              <div className="flex items-center gap-3">
                <span className="font-mono text-sm font-semibold text-slate-100">{selectedFile}</span>
                <span className="text-xs text-slate-500">·</span>
                <span className="text-xs text-slate-400 font-mono tabular-nums">
                  {currentContent.split('\n').length} lines
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => handleDownloadFile(selectedFile, currentContent)}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 rounded-md hover:bg-slate-700 transition-colors cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download File
                </button>
                <button
                  onClick={handleCopyCurrent}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-200 bg-slate-800 rounded-md hover:bg-slate-700 transition-colors cursor-pointer"
                >
                  {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Copied' : 'Copy'}
                </button>
              </div>
            </div>
            <pre className="flex-1 p-6 text-xs font-mono text-slate-200 overflow-auto leading-relaxed">
              <code>{currentContent}</code>
            </pre>
          </main>
        </div>
      )}

      {activeTab === 'manifest' && (
        <main className="max-w-6xl mx-auto px-6 py-8 space-y-6">
          <div className="space-y-1">
            <h1 className="text-xl font-bold text-slate-100">
              Verified Model Manifest (<code className="text-sky-400">lax/model_manifest.json</code>)
            </h1>
            <p className="text-xs text-slate-400">
              Default mode is <code className="text-slate-200">provider_mode = &quot;cloud&quot;</code> with{' '}
              <code className="text-slate-200">enable_local_fallback = false</code>: the 4 GB RAM non-AVX2 Intel Core i3
              laptop runs the local speech pipeline only, while Qwen2.5-3B-Instruct runs on the 4-vCPU / 8 GB RAM
              InstaBox cloud server.
            </p>
          </div>

          <div className="overflow-x-auto border border-slate-800 rounded-lg">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-800 bg-slate-900 text-xs text-slate-400">
                  <th className="py-3 px-4 font-medium">Model &amp; Subsystem</th>
                  <th className="py-3 px-4 font-medium">Target Path</th>
                  <th className="py-3 px-4 font-medium">Role &amp; Default State</th>
                  <th className="py-3 px-4 font-medium">Disk Status</th>
                  <th className="py-3 px-4 font-medium text-right">Size / RSS</th>
                  <th className="py-3 px-4 font-medium">Verified Source URL</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 text-xs">
                {models.map((m) => (
                  <tr key={m.id} className="hover:bg-slate-900/40">
                    <td className="py-3 px-4">
                      <div className="font-semibold text-slate-200">{m.name}</div>
                      <div className="text-slate-400 mt-0.5">{m.subsystem}</div>
                      <div className="text-slate-500 mt-0.5">{m.notes}</div>
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-300">{m.target_folder}</td>
                    <td className="py-3 px-4">
                      <span
                        className={`inline-block font-mono px-2 py-0.5 rounded text-[11px] ${
                          m.enabled_by_default
                            ? 'bg-emerald-950/70 text-emerald-300 border border-emerald-800/60'
                            : 'bg-slate-800 text-slate-400'
                        }`}
                      >
                        {m.enabled_by_default ? 'ACTIVE DEFAULT' : 'OPTIONAL IDLE'}
                      </span>
                    </td>
                    <td className="py-3 px-4 font-mono">
                      {m.disk_status === 'cloud_instabox' ? (
                        <span className="text-sky-400">InstaBox Cloud</span>
                      ) : m.disk_status === 'downloaded' ? (
                        <span className="text-emerald-400">Downloaded</span>
                      ) : (
                        <span className="text-amber-400">Not Downloaded</span>
                      )}
                    </td>
                    <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-200 whitespace-nowrap">
                      <div>{m.expected_size_mb} MB</div>
                      <div className="text-slate-500">~{m.est_rss_mb} MB RSS</div>
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-400 break-all">
                      <a
                        href={m.source_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-slate-300 hover:text-white underline underline-offset-2"
                      >
                        {m.source_url}
                        <ExternalLink className="w-3 h-3 shrink-0" />
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </main>
      )}

      {activeTab === 'cli' && (
        <main className="max-w-5xl mx-auto px-6 py-8 space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="p-4 border border-slate-800 rounded-lg bg-slate-900/60">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>Cloud LLM Primary</span>
                <Cloud className="w-4 h-4 text-sky-400" />
              </div>
              <div className="text-base font-bold font-mono text-slate-100">Qwen2.5-3B Q4_K_M</div>
              <p className="text-xs text-slate-400 mt-1">
                InstaBox (4 vCPUs / 8 GB RAM) via Bearer-authenticated gateway. 0 MB LLM RAM on laptop.
              </p>
            </div>
            <div className="p-4 border border-slate-800 rounded-lg bg-slate-900/60">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>Local Speech Pipeline</span>
                <Mic className="w-4 h-4 text-emerald-400" />
              </div>
              <div className="text-base font-bold font-mono text-slate-100">Incremental ONNX</div>
              <p className="text-xs text-slate-400 mt-1">
                Continuous Silero VAD + Streaming Zipformer ASR + Piper TTS + optional WeSpeaker (no wake word).
              </p>
            </div>
            <div className="p-4 border border-slate-800 rounded-lg bg-slate-900/60">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>Agent Orchestrator</span>
                <ShieldCheck className="w-4 h-4 text-amber-400" />
              </div>
              <div className="text-base font-bold font-mono text-slate-100">max_steps = 5</div>
              <p className="text-xs text-slate-400 mt-1">
                Rule-first + grammar-constrained JSON planning with biometric confirmation and JSONL audit log.
              </p>
            </div>
            <div className="p-4 border border-slate-800 rounded-lg bg-slate-900/60">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-1">
                <span>4-Process Isolation</span>
                <Cpu className="w-4 h-4 text-purple-400" />
              </div>
              <div className="text-base font-bold font-mono text-slate-100">HP 15s (No AVX2)</div>
              <p className="text-xs text-slate-400 mt-1">
                LAX-Audio, LAX-Speech, LAX-Brain &amp; Tkinter GUI with self-describing audio IPC.
              </p>
            </div>
          </div>

          <div className="p-5 border border-slate-800 rounded-lg bg-slate-900 font-mono text-xs text-slate-200 space-y-3 overflow-x-auto">
            <div className="text-slate-400">
              # 1. Deploy Authenticated Cloud LLM Gateway on InstaBox (4 vCPU / 8 GB RAM):
            </div>
            <div>export LAX_CLOUD_API_KEY=&quot;your-strong-random-bearer-token&quot;</div>
            <div>
              python3 -m lax.scripts.cloud_server_setup --model qwen2.5-3b --auto-download --public-port 8443 --threads
              4
            </div>

            <div className="text-slate-400 pt-2">
              # 2. Configure Windows Laptop (HP 15s-du5023TU, Core i3, 4 GB RAM, Python 3.11.9):
            </div>
            <div>python -m venv .venv &amp;&amp; .venv\Scripts\activate</div>
            <div>pip install -r requirements.txt</div>
            <div>set LAX_CLOUD_ENDPOINT=https://your-instabox-host:8443</div>
            <div>set LAX_CLOUD_API_KEY=your-strong-random-bearer-token</div>

            <div className="text-slate-400 pt-2">
              # 3. Run Automated Verification &amp; Reproducible Benchmark Suite:
            </div>
            <div>python -m unittest discover -s lax/tests -p &quot;test_*.py&quot; -v</div>
            <div>
              python -m lax.scripts.benchmark --profile-comparison --output-json data/logs/benchmark_report.json
            </div>

            <div className="text-slate-400 pt-2"># 4. Download Local Speech Models &amp; Launch LAX (voice enrollment optional):</div>
            <div>python -m lax.scripts.setup_models</div>
            <div>python -m lax.main</div>
          </div>
        </main>
      )}
    </div>
  );
}
