import { cp, mkdir, readFile, rm, realpath } from 'node:fs/promises';
import {resolve,dirname} from 'node:path';
import { fileURLToPath } from 'node:url';
const publicDir = new URL('../public/', import.meta.url);
const dist = new URL('../dist/', import.meta.url);
const { metadata } = JSON.parse(await readFile(new URL('data/index.json', publicDir), 'utf8'));
if (metadata.target_version !== '2.13.0') throw new Error('Expected a PyTorch 2.13.0 snapshot');
// Clean only this checkout's verified build directory, including renamed assets.
const root=await realpath(new URL('../',import.meta.url));
const target=resolve(fileURLToPath(dist));
if(dirname(target)!==root || target!==resolve(root,'dist'))throw Error('Unsafe build directory');
try {if(await realpath(dist)!==target)throw Error('Build directory must not be a symlink');}
catch(error){if(error.code!=='ENOENT')throw error;}
await rm(dist,{recursive:true,force:true});
await mkdir(dist, { recursive: true });
await cp(publicDir, dist, { recursive: true });
for (const name of ['LICENSE', 'COPYRIGHT', 'THIRD_PARTY_NOTICES.md']) {
  await cp(new URL('../' + name, import.meta.url), new URL(name, dist));
}
console.log(`Built ${metadata.operator_count} operators into ${fileURLToPath(dist)}`);
