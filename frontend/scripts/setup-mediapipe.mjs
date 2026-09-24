// Self-host MediaPipe's face landmarker so the customer's browser only talks
// to our own server. Runs on `npm install` (postinstall); safe to re-run.
import { copyFile, mkdir, readdir, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const out = join(root, 'public', 'mediapipe');
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const exists = (p) => stat(p).then(() => true, () => false);

await mkdir(join(out, 'wasm'), { recursive: true });
const wasmSrc = join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
for (const f of await readdir(wasmSrc)) await copyFile(join(wasmSrc, f), join(out, 'wasm', f));

const model = join(out, 'face_landmarker.task');
if (!(await exists(model))) {
  console.log('Downloading MediaPipe face landmarker model…');
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`Model download failed: ${res.status}`);
  await writeFile(model, Buffer.from(await res.arrayBuffer()));
}
console.log('MediaPipe assets ready in public/mediapipe');
