import gzip
import json
import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / 'scripts'))
from trace_privacy import scrub, public_package, LOCAL_PATH

class PrivacyTests(unittest.TestCase):
    def test_local_identity_removed_without_changing_operator_names(self):
        value = scrub({'source':'registered at /home/example/work/pytorch/aten/src/ATen/Test.cpp:12 [kernel]',
                       'windows':r'C:\Users\example\work\trace\reference_backend.cpp:14',
                       'path':'/tmp/private-data.json', 'op':'aten::add.Tensor', 'url':'https://pytorch.org/docs'})
        self.assertEqual(value['source'],'registered at [source]/aten/src/ATen/Test.cpp:12 [kernel]')
        self.assertNotIn('example',json.dumps(value))
        self.assertEqual(value['op'],'aten::add.Tensor')
        self.assertEqual(value['url'],'https://pytorch.org/docs')

    def test_raw_evidence_is_removed_not_just_hidden(self):
        data = public_package({'metadata':{},'cases':[{'registry':{'secret':'data'},'registry_id':'old',
            'torch_config':'private','error':{'type':'Error','message':'failed\nprivate table','python_stack':'secret'},
            'events':[{'pid':123,'thread':'456'},{'pid':123,'thread':'456'}]}]})
        c=data['cases'][0]
        self.assertNotIn('registry',c)
        self.assertNotIn('torch_config',c)
        self.assertEqual(c['error'],{'type':'Error','message':'failed'})
        self.assertEqual(c['events'],[{'thread':'thread-1'},{'thread':'thread-1'}])

    def test_all_bundled_json_including_gzip_has_no_local_paths(self):
        for path in (ROOT/'public/data').rglob('*'):
            if path.suffix == '.json': text=path.read_text(encoding='utf-8')
            elif path.name.endswith('.json.gz'): text=gzip.decompress(path.read_bytes()).decode()
            else: continue
            # Decode JSON so Windows escapes cannot conceal absolute paths.
            data=json.loads(text)
            self.assertEqual(scrub(data),data,path.name)
            if isinstance(data,dict) and data.get('format')=='dispatch-atlas-trace':
                for c in data['cases']:
                    self.assertNotIn('registry',c)
                    self.assertNotIn('torch_config',c)
                    self.assertNotIn('python_stack',c.get('error') or {})
                    for event in c['events']: self.assertNotIn('pid',event)

if __name__=='__main__': unittest.main()
