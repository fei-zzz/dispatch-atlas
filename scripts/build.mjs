import { cp, mkdir, readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
const publicDir = new URL('../public/', import.meta.url);
const dist = new URL('../dist/', import.meta.url);
const { metadata } = JSON.parse(await readFile(new URL('data/index.json', publicDir), 'utf8'));
if (metadata.target_version !== '2.13.0') throw new Error('Expected a PyTorch 2.13.0 snapshot');
await mkdir(dist, { recursive: true });
await cp(publicDir, dist, { recursive: true });
console.log(`Built ${metadata.operator_count} operators into ${fileURLToPath(dist)}`);
