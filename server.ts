import crypto from 'crypto';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';

const LAX_FILES = [
  'README.md',
  'requirements.txt',
  'requirements-train.txt',
  'LICENSE',
  '.gitignore',
  '.gitattributes',
  'lax/__init__.py',
  'lax/main.py',
  'lax/config.toml',
  'lax/config.example.toml',
  'lax/core/__init__.py',
  'lax/core/config.py',
  'lax/core/logging.py',
  'lax/core/state_machine.py',
  'lax/core/ipc.py',
  'lax/audio/__init__.py',
  'lax/audio/capture.py',
  'lax/audio/playback.py',
  'lax/audio/vad.py',
  'lax/audio/continuous.py',
  'lax/audio/speaker.py',
  'lax/audio/asr.py',
  'lax/audio/tts.py',
  'lax/audio/barge_in.py',
  'lax/brain/__init__.py',
  'lax/brain/llm_client.py',
  'lax/brain/persona.py',
  'lax/brain/emotion.py',
  'lax/brain/context.py',
  'lax/brain/agent.py',
  'lax/brain/prompts/system_base.txt',
  'lax/brain/prompts/few_shot_examples.txt',
  'lax/brain/prompts/templates.txt',
  'lax/memory/__init__.py',
  'lax/memory/schema.sql',
  'lax/memory/db.py',
  'lax/memory/retrieval.py',
  'lax/memory/consolidation.py',
  'lax/automation/__init__.py',
  'lax/automation/allowlist.json',
  'lax/automation/audit.py',
  'lax/automation/browser_policy.py',
  'lax/automation/browser_manager.py',
  'lax/automation/whatsapp_state.py',
  'lax/automation/whatsapp.py',
  'lax/automation/registry.py',
  'lax/automation/tools/__init__.py',
  'lax/automation/tools/whatsapp_tools.py',
  'lax/gui/__init__.py',
  'lax/gui/avatar.py',
  'lax/gui/app.py',
  'lax/scripts/benchmark.py',
  'lax/scripts/setup_models.py',
  'lax/scripts/cloud_server_setup.py',
  'lax/scripts/enroll_speaker.py',
  'lax/scripts/train_emotion.py',
  'lax/scripts/persona_finetune.py',
  'lax/tests/__init__.py',
  'lax/tests/test_hybrid_agent.py',
  'lax/tests/test_whatsapp_automation.py',
  'lax/tests/test_security_regression.py',
  'lax/tests/test_continuous_voice.py',
  'lax/model_manifest.json',
  'lax/evaluation/benchmark_dataset.json',
  'pyproject.toml',
  'requirements-dev.txt',
  '.github/workflows/ci.yml',
];

const BLOCKED_PATH_PATTERNS = [
  /\.env/i,
  /config\.local\.toml$/i,
  /secret/i,
  /private/i,
  /credential/i,
  /\.pem$/i,
  /\.key$/i,
  /owner_embedding\.npy$/i,
  /whatsapp_send_journal\.json$/i,
  /browser_profile/i,
];

function isBlockedRelativePath(relPath: string): boolean {
  return BLOCKED_PATH_PATTERNS.some((pat) => pat.test(relPath));
}

function isConfinedWorkspaceFile(rootDir: string, relPath: string): string | null {
  if (!relPath || relPath.includes('\0') || relPath.includes('..') || path.isAbsolute(relPath)) {
    return null;
  }
  if (isBlockedRelativePath(relPath)) {
    return null;
  }
  const resolvedRoot = path.resolve(rootDir);
  const resolvedTarget = path.resolve(resolvedRoot, relPath);
  if (!resolvedTarget.startsWith(resolvedRoot + path.sep)) {
    return null;
  }
  try {
    const realRoot = fs.realpathSync(resolvedRoot);
    const realTarget = fs.realpathSync(resolvedTarget);
    if (!realTarget.startsWith(realRoot + path.sep)) {
      return null;
    }
    const realRel = path.relative(realRoot, realTarget);
    if (isBlockedRelativePath(realRel)) {
      return null;
    }
    return realTarget;
  } catch {
    return null;
  }
}

function safeTokenEquals(provided: string, expected: string): boolean {
  const hashA = crypto.createHash('sha256').update(provided, 'utf8').digest();
  const hashB = crypto.createHash('sha256').update(expected, 'utf8').digest();
  return crypto.timingSafeEqual(hashA, hashB);
}

function enforceInspectorAccess(req: express.Request, res: express.Response, next: express.NextFunction): void {
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('X-Content-Type-Options', 'nosniff');

  const secFetchSite = String(req.headers['sec-fetch-site'] || '').toLowerCase();
  if (secFetchSite === 'cross-site') {
    res.status(403).json({ error: 'Cross-site access to source inspector is forbidden.' });
    return;
  }

  const originHeader = String(req.headers.origin || '').trim();
  if (originHeader) {
    try {
      const originHost = new URL(originHeader).host.toLowerCase();
      const rawHost = String(req.headers['x-forwarded-host'] || req.headers.host || '')
        .split(',')[0]
        .trim()
        .toLowerCase();
      const isLoopbackOrigin = /^((127\.0\.0\.1|localhost|\[::1\])(:\d+)?)$/.test(originHost);
      const isLoopbackHost = /^((127\.0\.0\.1|localhost|\[::1\])(:\d+)?)$/.test(rawHost);
      if (!rawHost || (originHost !== rawHost && !(isLoopbackOrigin && isLoopbackHost))) {
        res.status(403).json({ error: 'Origin mismatch for source inspector.' });
        return;
      }
    } catch {
      res.status(403).json({ error: 'Invalid Origin header.' });
      return;
    }
  }

  const configuredToken = (process.env.LAX_INSPECTOR_TOKEN || '').trim();
  if (configuredToken) {
    const authHeader = String(req.headers.authorization || '').trim();
    const match = authHeader.match(/^Bearer\s+(.+)$/i);
    if (!match || !safeTokenEquals(match[1].trim(), configuredToken)) {
      res.status(401).json({ error: 'Missing or invalid inspector bearer token.' });
      return;
    }
  }

  next();
}

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT || 3000);
  const BIND_HOST = (process.env.BIND_HOST || '127.0.0.1').trim();
  const WORKSPACE_ROOT = process.cwd();

  app.get('/api/lax/files', enforceInspectorAccess, (_req, res) => {
    const result: Record<string, string> = {};
    for (const relPath of LAX_FILES) {
      const safePath = isConfinedWorkspaceFile(WORKSPACE_ROOT, relPath);
      if (safePath && fs.existsSync(safePath) && fs.statSync(safePath).isFile()) {
        result[relPath] = fs.readFileSync(safePath, 'utf-8');
      }
    }
    res.json({ files: result });
  });

  app.get('/api/lax/manifest', enforceInspectorAccess, (_req, res) => {
    const manifestPath = isConfinedWorkspaceFile(WORKSPACE_ROOT, 'lax/model_manifest.json');
    if (!manifestPath || !fs.existsSync(manifestPath)) {
      res.status(404).json({ error: 'Model manifest not found' });
      return;
    }
    try {
      const raw = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
      const enrichedModels = (raw.models || []).map((m: Record<string, unknown>) => {
        const reqFiles = Array.isArray(m.required_files) ? (m.required_files as string[]) : [];
        const presentCount = reqFiles.filter((rf) => {
          const safeRf = isConfinedWorkspaceFile(WORKSPACE_ROOT, rf);
          return Boolean(safeRf && fs.existsSync(safeRf));
        }).length;
        const diskStatus =
          m.role === 'required_cloud'
            ? 'cloud_instabox'
            : presentCount === reqFiles.length && reqFiles.length > 0
              ? 'downloaded'
              : 'missing_on_disk';
        const runtimeStatus = m.enabled_by_default ? 'active_by_default' : 'optional_idle';
        return {
          ...m,
          disk_status: diskStatus,
          runtime_status: runtimeStatus,
        };
      });
      res.json({ ...raw, models: enrichedModels });
    } catch {
      res.status(500).json({ error: 'Failed to parse model manifest' });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(WORKSPACE_ROOT, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, BIND_HOST, () => {
    console.log(`Server running on http://${BIND_HOST}:${PORT}`);
  });
}

startServer();
