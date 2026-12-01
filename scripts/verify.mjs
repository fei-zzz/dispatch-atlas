import { readFile, readdir } from 'node:fs/promises';
import { gunzipSync } from 'node:zlib';
import assert from 'node:assert/strict';
import { kindOf } from '../public/model.mjs';
import { validatePackage, demands } from '../public/trace-model.mjs';
import { createHash } from 'node:crypto';
import {coverageMarkdown} from './coverage.mjs';

const data = new URL('../public/data/', import.meta.url);
const index = JSON.parse(await readFile(new URL('index.json', data), 'utf8'));
assert.equal(index.metadata.target_version, '2.13.0');
assert.equal(index.metadata.torch_version.split('+')[0], '2.13.0');
assert.equal(index.metadata.shard_encoding, 'gzip');
assert.equal(index.metadata.operator_count, index.operators.length);
assert.equal(new Set(index.operators.map(op => op.name)).size, index.operators.length);
const all = {};
for (const file of await readdir(new URL('ops/', data))) {
  assert.match(file, /^[0-9a-f]{2}\.json\.gz$/);
  const records = JSON.parse(gunzipSync(await readFile(new URL('ops/' + file, data))).toString('utf8'));
  for (const [name, record] of Object.entries(records)) {
    assert.equal(all[name], undefined, `Duplicate ${name}`);
    all[name] = record;
    const summary = index.operators.find(op => op.name === name);
    assert(summary, `Not indexed: ${name}`);
    assert.equal(file, summary.shard + '.json.gz');
  }
}
let declaredDelegates = 0;
for (const summary of index.operators) {
  const op = all[summary.name];
  assert(op, `Missing ${summary.name}`);
  assert.equal(op.schema, summary.schema);
  assert.equal(op.execution_verified, false);
  assert.equal(kindOf(op.computed.find(row => row.key === 'PrivateUse1')), summary.status);
  assert.equal(kindOf(op.computed.find(row => row.key === 'CPU')), summary.cpu_status);
  assert.equal(new Set(op.computed.map(row => row.key)).size, op.computed.length);
  assert.equal(op.computed.map(row => `${row.key}: ${row.description}\n`).join(''), op.raw_table, `Lossy table ${op.name}`);
  for (const reg of op.registrations) {
    assert(op.raw_dump.includes(`${reg.key}${reg.alias ? '[alias]' : ''}${reg.inactive ? ' (inactive)' : ''}: ${reg.description}`));
  }
  if (summary.delegate) {
    assert(all['aten::' + summary.delegate], `Unresolved delegate ${summary.delegate}`);
    declaredDelegates++;
  }
}
const scenarios = JSON.parse(await readFile(new URL('scenarios.json', data), 'utf8'));
assert.equal(scenarios.length, index.metadata.scenario_count);
for (const scenario of scenarios) {
  assert(all[scenario.operator], `Unknown scenario root ${scenario.operator}`);
  assert(scenario.events.length > 0);
  for (const event of scenario.events) {
    assert(event.name.startsWith('aten::'));
    assert(event.parent === null || scenario.events.some(parent => parent.id === event.parent));
    assert(event.parent === null || event.parent < event.id, 'Event parent must precede child');
  }
}
console.log(`Verified ${index.operators.length} operators, ${declaredDelegates} structured delegates, ${scenarios.length} real CPU scenarios. Raw computed tables round-trip exactly.`);

const traces = validatePackage(JSON.parse(await readFile(new URL('traces.json', data), 'utf8')));
const profiles=JSON.parse(await readFile(new URL('../trace/profiles.json',import.meta.url)));
const readme=await readFile(new URL('../README.md',import.meta.url),'utf8');
assert.equal(readme.match(/<!-- coverage:start -->\s*([\s\S]*?)\s*<!-- coverage:end -->/)?.[1],coverageMarkdown(traces,index),'README data coverage is stale; run node scripts/coverage.mjs');
const gapNames = new Set(['stack','add','sin','linear','cat','add-scalar','add-broadcast','mul','div','exp','pow','sum','mean','amax','softmax','log-softmax','relu','gelu','layer-norm','linear-bias','matmul-vector','matmul-matrix','matmul-batched','view-add-reshape','linear-relu']);
const backendHash = createHash('sha256').update(await readFile(new URL('../trace/reference_backend.cpp', import.meta.url))).digest('hex');
for (const c of traces.cases) {
  assert.equal(c.torch_version, '2.13.0');
  assert.equal(c.torch_git, traces.metadata.build.upstream_commit);
  if (c.backend === 'atlas-reference') assert.equal(c.backend_source_sha256, backendHash);
  assert.deepEqual(c.implementation,profiles[c.profile],c.id);
  assert(c.events.length > 0);
  for (const e of c.events) {
    assert(['ok', 'error'].includes(e.status), 'Bundled traces must be complete');
    assert.equal(c.registry, undefined, 'Public captures must not contain raw registries');
    assert.equal(e.pid, undefined);
    assert.equal(e.gap, e.status === 'error' && !e.selected);
    assert.equal(e.evidence, 'dispatcher-runtime');
  }
  const expectedGap = c.backend === 'atlas-reference' && c.profile === 'foundation' && c.policy === 'strict' && gapNames.has(c.name);
  if(expectedGap) assert.equal(c.outcome,'error',c.id);
  if(c.backend==='cpu' || c.profile==='add-out' || c.policy==='explore') assert.equal(c.outcome,'ok',c.id);
  if(c.backend==='atlas-reference' && c.profile!=='foundation') {
    const partial=(c.profile==='mm-out'&&c.name==='linear-relu') || (c.profile==='mul-out'&&c.name==='attention');
    assert.equal(c.outcome,partial?'error':'ok',c.id);
  }
  if(c.outcome==='ok') assert.equal(c.validation,'cpu-reference-passed',c.id);
  else if(['conv1d','conv2d'].includes(c.name)) {
    assert(c.error.message.includes('convolution_overrideable not implemented'));
    assert(c.events.some(e=>e.op==='aten::convolution_overrideable' && e.selected && e.status==='error'));
  } else assert(c.events.some(e => e.key === 'PrivateUse1' && e.gap), c.id);
  if (c.policy === 'explore') assert(c.events.some(e => e.key === 'CPU' && e.inside_cpu_fallback));
}
const strictAdd = traces.cases.find(c => c.id === 'atlas-reference-foundation-strict-add');
assert(strictAdd.events.some(e => e.op === 'aten::add.Tensor' && e.boundary === 'composite'));
assert(strictAdd.events.some(e => e.op === 'aten::add.out' && e.gap));
for (const op of ['aten::add.out','aten::cat.out','aten::mm.out','aten::sin.out','aten::native_batch_norm','aten::bmm.out']) assert(demands(traces.cases).some(d=>d.op===op));
for(const name of new Set(traces.cases.map(c=>c.name))) {
  assert(traces.cases.some(c=>c.name===name && c.backend==='cpu'));
  assert(traces.cases.some(c=>c.name===name && c.backend==='atlas-reference' && c.profile==='foundation' && c.policy==='strict'));
}
for(const [profile,config] of Object.entries(profiles))for(const op of config.ops)
  assert(traces.cases.some(c=>c.profile===profile && c.backend==='atlas-reference' && c.events.some(e=>e.op===op && e.key==='PrivateUse1' && e.boundary==='direct' && e.selected)),`Unobserved implementation: ${profile} ${op}`);
console.log(`Verified ${traces.cases.length} complete captures across ${new Set(traces.cases.map(c=>c.name)).size} scenarios; README coverage and implementation profiles match.`);
