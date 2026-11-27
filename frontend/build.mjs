// Builds the static upload site for Netlify/Vercel: copies webapp/static and points it at the backend.
// Usage: EHAR_API_URL=https://your-gpu-backend.example.com node frontend/build.mjs
import { cpSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const api = (process.env.EHAR_API_URL || '').trim().replace(/\/+$/, '');
if (!/^https?:\/\/[^\s"'<>]+$/.test(api)) {
  console.error('Set EHAR_API_URL to the backend URL, e.g. https://ehar.example.com (see README, "Netlify / Vercel").');
  process.exit(1);
}
if (api.startsWith('http://')) console.warn('Warning: an https front end cannot call an http backend (mixed content).');

const out = join(here, 'dist');
rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, 'static'), { recursive: true });
cpSync(join(here, '..', 'webapp', 'static', 'index.html'), join(out, 'index.html'));
writeFileSync(join(out, 'static', 'config.js'), `window.EHAR_API = ${JSON.stringify(api)};\n`);
console.log(`Built ${out} -> backend ${api}`);
