import test from 'node:test';
import assert from 'node:assert/strict';
import { kindOf, registrationOrigin, sourceURL, filterOperators, eventDepth, escapeHTML } from '../public/model.mjs';

test('missing, fallthrough and fallback are distinct from computational kernels', () => {
  assert.equal(kindOf(null), 'missing');
  assert.equal(kindOf({fallthrough: true, kind: 'backend fallback'}), 'fallthrough');
  assert.equal(kindOf({fallthrough: false, kind: 'backend fallback'}), 'fallback');
  assert.equal(kindOf({kind: 'math kernel'}), 'composite');
  assert.equal(kindOf({kind: 'autograd kernel'}), 'other');
});
test('effective entry maps to an active registration by location, not key guess', () => {
  const regs = [{key: 'Wrong', inactive: true, description: 'registered at a.cpp:4 :: sig'}, {key: 'CompositeImplicitAutograd', description: 'registered at a.cpp:4 :: sig'}];
  assert.equal(registrationOrigin({description: 'registered at a.cpp:4 [math kernel]'}, regs).key, 'CompositeImplicitAutograd');
  assert.equal(registrationOrigin({description: 'registered at b.cpp:4 [backend fallback]'}, regs), null);
});
test('generated source locations do not become broken GitHub links', () => {
  assert.equal(sourceURL('registered at /__w/pytorch/pytorch/build/aten/RegisterCPU.cpp:4 [kernel]', 'v2.13.0'), null);
  assert.equal(sourceURL('registered at /__w/pytorch/pytorch/torch/csrc/autograd/generated/Foo.cpp:4 [kernel]', 'v2.13.0'), null);
  assert.equal(sourceURL('registered at /__w/pytorch/pytorch/aten/src/ATen/native/Foo.cpp:4 [kernel]', 'v2.13.0'), 'https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/native/Foo.cpp#L4');
});
test('search respects overload, status and composite filters', () => {
  const data = [{name: 'aten::add.Tensor', schema: 'Tensor self', status: 'composite', composites: ['CompositeExplicitAutogradNonFunctional']}, {name: 'aten::add.out', schema: 'Tensor out', status: 'missing', composites: []}];
  assert.equal(filterOperators(data, 'ADD tensor', 'all', false).length, 2);
  assert.equal(filterOperators(data, 'add', 'missing', false)[0].name, 'aten::add.out');
  assert.equal(filterOperators(data, '', 'all', true).length, 1);
  assert.equal(filterOperators(data, 'no-match', 'all', false).length, 0);
});
test('event tree uses observed parent IDs, tolerates malformed cycles', () => {
  const events = [{id: 0, parent: null}, {id: 1, parent: 0}, {id: 2, parent: 1}];
  assert.equal(eventDepth(events[2], events), 2);
  assert.equal(eventDepth({id: 1, parent: 1}, [{id: 1, parent: 1}]), 0);
});
test('snapshot strings are escaped before rendering', () => {
  assert.equal(escapeHTML('<script a="x">&'), '&lt;script a=&quot;x&quot;&gt;&amp;');
});
