import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from snapshot_model import entry_kind, parse_registrations, parse_table, read_native_metadata


class SnapshotTests(unittest.TestCase):
    def test_alias_and_inactive_are_preserved(self):
        rows = parse_registrations("name: aten::foo\ndebug: registered at a:1\n"
                                   "Meta (inactive): registered at old.cpp:1 :: () -> ()\n"
                                   "CompositeImplicitAutograd[alias]: registered at new.cpp:2 :: () -> ()")
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["inactive"])
        self.assertTrue(rows[1]["alias"])

    def test_fallthrough_not_computation(self):
        row = parse_table("CPU: fallthrough registered at file.cpp:3 [backend fallback]")[0]
        self.assertEqual(entry_kind(row), "fallthrough")
        self.assertEqual(entry_kind(None), "missing")

    def test_unknown_format_fails_loudly(self):
        with self.assertRaises(ValueError):
            parse_table("changed dump format")
        self.assertEqual(entry_kind(parse_table("CPU: something new")[0]), "other")

    def test_metadata_does_not_invent_composite_defaults(self):
        source = """- func: foo(Tensor self) -> Tensor
  structured_delegate: foo.out
  dispatch:
    CPU, CUDA: foo_impl
    CompositeExplicitAutograd: foo_composite
- func: bar(Tensor self) -> Tensor
  variants: function
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native_functions.yaml"
            path.write_text(source, encoding="utf-8")
            data = read_native_metadata(path)
        self.assertEqual(len(data["aten::foo"]["dispatch"]), 3)
        self.assertEqual(data["aten::foo"]["fields"]["structured_delegate"], "foo.out")
        self.assertEqual(data["aten::bar"]["dispatch"], [])
        self.assertEqual(data["aten::bar"]["line"], 6)


if __name__ == "__main__":
    unittest.main()
