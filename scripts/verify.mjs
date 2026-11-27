import { readFile, readdir } from 'node:fs/promises';
import { gunzipSync } from 'node:zlib';
import assert from 'node:assert/strict';
import { kindOf } from '../public/model.mjs';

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
