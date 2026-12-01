import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {validatePackage, demands, relatedCases, matchingCases, ancestorClosure, normalizeSearch} from '../public/trace-model.mjs';
const event = (id, parent = null, extra = {}) => ({id,parent,op:'aten::sin',key:'PrivateUse1',kind:'call',boundary:'missing',status:'error',gap:true,...extra});
const example = events => ({format:'dispatch-atlas-trace',version:2,metadata:{torch_version:'2.13.0'},cases:[{id:'one',name:'sin',backend:'atlas-reference',profile:'foundation',policy:'strict',outcome:'error',events}]});
const captures=JSON.parse(readFileSync(new URL('../public/data/traces.json',import.meta.url))).cases;
test('implementation stages expose the next gap then complete linear-relu',()=>{
  const find=profile=>captures.find(c=>c.name==='linear-relu'&&c.backend==='atlas-reference'&&c.profile===profile&&c.policy==='strict');
  assert(find('foundation').events.some(e=>e.op==='aten::mm.out'&&e.gap));
  assert(find('mm-out').events.some(e=>e.op==='aten::relu'&&e.gap));
  assert.equal(find('mm-relu').validation,'cpu-reference-passed');
  assert(relatedCases(captures,find('mm-out')).some(l=>l.case.id===find('mm-relu').id));
});
test('input variants pair the same layout and dtype across CPU and reference backend',()=>{
  const variants=captures.filter(c=>c.context.variant_of && c.backend==='cpu');
  assert(variants.length>=20);
  assert(new Set(variants.flatMap(c=>c.context.inputs.map(t=>t.dtype))).size>=6);
  for(const cpu of variants) {
    assert.equal(cpu.validation,'cpu-reference-passed');
    const ref=captures.find(c=>c.name===cpu.name&&c.backend==='atlas-reference'&&c.profile==='foundation'&&c.policy==='strict');
    const inputs=c=>c.context.inputs.map(({device,...input})=>input);
    assert.deepEqual(inputs(cpu),inputs(ref),cpu.name);
    assert(relatedCases(captures,cpu).some(l=>l.case.id===ref.id));
    assert(relatedCases(captures,cpu).some(l=>l.case.name===cpu.context.variant_of));
  }
});
test('related navigation uses recorded counterparts and explicit input variants',()=>{
  const current=captures.find(c=>c.id==='atlas-reference-foundation-strict-add');
  const links=relatedCases(captures,current);
  assert.deepEqual(links.filter(l=>!l.case.context?.variant_of).map(l=>l.case.id).sort(),[
    'cpu-foundation-strict-add','atlas-reference-add-out-strict-add',
    'atlas-reference-foundation-strict-add-broadcast','atlas-reference-foundation-strict-add-scalar'
  ].sort());
  const incompatible=structuredClone(captures.find(c=>c.id==='cpu-foundation-strict-add'));
  incompatible.context.inputs[0].dtype='torch.float64';
  assert.equal(relatedCases([incompatible],current).length,0);
  for(const c of captures) for(const link of relatedCases(captures,c)) {
    assert.notEqual(link.case.id,c.id);
    assert.ok(relatedCases(captures,link.case).some(back=>back.case.id===c.id) || c.profile!=='foundation' || c.policy==='explore');
  }
});
test('fallback and noncontiguous variants retain their configuration context',()=>{
  const sin=captures.find(c=>c.id==='atlas-reference-foundation-strict-sin');
  assert.ok(relatedCases(captures,sin).some(l=>l.case.policy==='explore' && l.title.includes('CPU 回退')));
  const reshape=captures.find(c=>c.id==='atlas-reference-foundation-strict-reshape-contiguous');
  const variant=relatedCases(captures,reshape).find(l=>l.case.name==='reshape-transposed');
  assert.equal(variant.case.backend,reshape.backend);
  assert.equal(variant.case.profile,reshape.profile);
  assert.equal(variant.case.policy,reshape.policy);
});
test('bundled data validation rejects cycles, duplicates and incompatible versions', () => {
  assert.equal(validatePackage(example([event(1),event(2,1)])).cases.length,1);
  assert.throws(() => validatePackage(example([event(1,1)])));
  assert.throws(() => validatePackage(example([event(1),event(1)])));
  const wrong = example([]); wrong.metadata.torch_version = '2.12.0'; assert.throws(() => validatePackage(wrong));
});
test('requirements exclude CPU and events behind CPU fallback, deduplicate cases', () => {
  const c = example([event(1),event(2),event(3,null,{key:'CPU'}),event(4,null,{op:'aten::mm',inside_cpu_fallback:true})]).cases;
  const rows = demands(c); assert.equal(rows.length,1); assert.equal(rows[0].blocked.size,1);
});
test('node search retains ancestors without unrelated siblings',()=>{
  const events=[event(1),event(2,1),event(3,1),event(4,2)];
  assert.deepEqual([...ancestorClosure(events,e=>e.id===4)],[4,2,1]);
  assert.equal(ancestorClosure(events,e=>false).size,0);
});
test('catalog filters by scenario text, observed operators and backend together',()=>{
  const c={...example([event(1)]).cases[0],context:{group:'逐元素',title:'正弦',expression:'x.sin()'}};
  assert.equal(matchingCases([c],'aten::sin','逐元素','atlas-reference','chain').length,1);
  assert.equal(matchingCases([c],'正弦','','cpu').length,0);
  assert.equal(matchingCases([c],'missing').length,0);
});
test('entry search excludes incidental dependencies and prioritizes exact scenario names',()=>{
  const make=(name,expression,ops)=>({name,backend:'cpu',context:{expression},events:ops.map(op=>({op}))});
  const list=[make('linear','F.linear(x,y)',['aten::add.Tensor']),make('add-broadcast','x + y[0]',['aten::add.Tensor']),make('add','torch.add(x,y)',['aten::add.Tensor']),make('addmm','torch.addmm(x,y,z)',['aten::addmm'])];
  assert.deepEqual(matchingCases(list,'add').map(c=>c.name),['add','add-broadcast']);
  assert.deepEqual(matchingCases(list,'torch.add').map(c=>c.name),['add','add-broadcast']);
  assert.deepEqual(matchingCases(list,'aten::add.Tensor','','','chain').map(c=>c.name),['linear','add-broadcast','add']);
  assert.equal(normalizeSearch('F.layer_norm'),'layer norm');
  assert.equal(matchingCases([make('layer-norm','F.layer_norm(x)',[])],'LayerNorm').length,1);
  assert.equal(matchingCases([make('conv2d','F.conv2d(x,y)',[])],'conv').length,1);
  assert.equal(normalizeSearch('torch.ops.aten.add.Tensor'),'add tensor');
});
