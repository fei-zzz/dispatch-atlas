import {test} from 'node:test';
import assert from 'node:assert/strict';
import {parseSchema} from '../public/schema.mjs';
test('schema preserves aliases, defaults, keyword-only boundary and named returns',()=>{
  const s=parseSchema('aten::example(Tensor(a!) self, int[] dims=[1, 2], *, str mode="a,b", Tensor? out=None) -> (Tensor(a!) result, Tensor indices)');
  assert.deepEqual(s.parameters.map(p=>[p.name,p.type,p.default,p.keyword]),[['self','Tensor(a!)',null,false],['dims','int[]','[1, 2]',false],['mode','str','"a,b"',true],['out','Tensor?','None',true]]);
  assert.deepEqual(s.returns,['Tensor(a!) result','Tensor indices']);
  assert.deepEqual(parseSchema('aten::empty() -> ()').returns,[]);
});
