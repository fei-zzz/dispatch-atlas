import json
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from collect_traces import suite_configs, PROFILES
from trace_scenarios import CASE_NAMES
from trace_variants import VARIANTS

class CatalogTests(unittest.TestCase):
    def test_capture_plan_matches_published_cases(self):
        cases=json.loads((ROOT/'public/data/traces.json').read_text(encoding='utf-8'))['cases']
        plan=suite_configs()
        self.assertEqual(len(CASE_NAMES),len(set(CASE_NAMES)))
        self.assertEqual(len(plan),len(set(plan)))
        self.assertEqual(set('-'.join(c) for c in plan),{c['id'] for c in cases})
        for c in cases:
            self.assertEqual(c['implementation'],PROFILES[c['profile']])
            if c['name'] in VARIANTS:
                self.assertEqual(c['context']['variant_of'],VARIANTS[c['name']][0])
                for t in c['context']['inputs']:
                    self.assertIn('storage_offset',t)
                    self.assertIn('contiguous',t)

if __name__=='__main__': unittest.main()
