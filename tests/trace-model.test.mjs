import {test} from 'node:test';
import assert from 'node:assert/strict';
import {validatePackage, demands, compare} from '../public/trace-model.mjs';
const event = (id, parent = null, extra = {}) => ({id,parent,op:'aten::sin',key:'PrivateUse1',kind:'call',boundary:'missing',status:'error',gap:true,...extra});
const example = events => ({format:'dispatch-atlas-trace',version:2,metadata:{torch_version:'2.13.0'},cases:[{id:'one',name:'sin',backend:'atlas-reference',profile:'foundation',policy:'strict',outcome:'error',events}]});
test('import rejects cycles, duplicates and incompatible versions', () => {
  assert.equal(validatePackage(example([event(1),event(2,1)])).cases.length,1);
  assert.throws(() => validatePackage(example([event(1,1)])));
  assert.throws(() => validatePackage(example([event(1),event(1)])));
  const wrong = example([]); wrong.metadata.torch_version = '2.12.0'; assert.throws(() => validatePackage(wrong));
});
test('requirements exclude CPU and events behind CPU fallback, deduplicate cases', () => {
  const c = example([event(1),event(2),event(3,null,{key:'CPU'}),event(4,null,{op:'aten::mm',inside_cpu_fallback:true})]).cases;
  const rows = demands(c); assert.equal(rows.length,1); assert.equal(rows[0].blocked.size,1);
});
test('comparison exposes changes in dispatch count and registration boundary', () => {
  const a = {events:[event(1),event(2)]}, b = {events:[event(1,null,{boundary:'direct'})]};
  assert.deepEqual(compare(a,b).map(r=>[r.a,r.b]),[[2,0],[0,1]]);
});
