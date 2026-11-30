import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from trace_model import parse_events, summarize

def enter(identity, parent=-1):
    return dict(event='enter', id=identity, parent=parent, pid=1, thread='main', op='aten::sin', key='PrivateUse1')

def parse(*rows):
    return parse_events(map(json.dumps, rows))

class TraceTests(unittest.TestCase):
    def test_nested_lookup_failure(self):
        events = parse(enter(0), dict(event='selected', id=0), enter(1,0),
                       dict(event='exit', id=1,status='error'), dict(event='exit',id=0,status='error'))
        self.assertTrue(events[0]['selected'])
        self.assertFalse(events[1]['selected'])
        self.assertEqual(events[1]['parent'],0)

    def test_partial_and_invalid(self):
        self.assertEqual(parse(enter(1))[0]['status'],'incomplete')
        for rows in [(enter(1), enter(1,1)), (enter(1),enter(2)),
                     (enter(1),enter(2,1),dict(event='exit',id=1,status='ok'))]:
            with self.assertRaises(ValueError): parse(*rows)

    def test_demand_excludes_fallback_descendants(self):
        event = dict(op='aten::sin',key='PrivateUse1',inside_cpu_fallback=False,gap=True,boundary='missing')
        cases = [dict(id='a',events=[event,event,{**event,'op':'aten::mm','inside_cpu_fallback':True}])]
        self.assertEqual(summarize(cases),[dict(op='aten::sin',blocked_cases=['a'],fallback_cases=[])])

if __name__ == '__main__': unittest.main()
