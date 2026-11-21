from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from memory_harness import benchmark_formal_panel as panel
from memory_harness.benchmark_experiment import member_ids, work_directory
from memory_harness.benchmark_native import bind
from memory_harness.records import ref


class ProspectivePanelTests(TestCase):
    def test_strata_and_exclusions_are_deterministic(self):
        lm = {f"q{c}-{i}" + ("_abs" if i == 0 else ""): dict(split="test", category=c)
              for c in range(6) for i in range(12)}
        lm["old-dev"] = dict(split="dev", category=0)
        lo = {f"c{g}:{i}": dict(split="external", group=g, category=i % 5)
              for g in range(10) for i in range(11)}
        excluded = {"longmemeval": ["q0-0_abs"], "locomo": ["c2:5"]}
        manifest = dict(members=dict(longmemeval=lm, locomo=lo), membership_sha256="manifest")
        ids = panel.draw(manifest,excluded)
        self.assertEqual(ids, panel.draw(manifest,excluded))
        self.assertEqual(len(set(ids["longmemeval"])),40)
        self.assertEqual(len({lm[q]["category"] for q in ids["longmemeval"]}),6)
        self.assertGreaterEqual(sum("_abs" in q for q in ids["longmemeval"]),2)
        self.assertFalse({"q0-0_abs","old-dev"}.intersection(ids["longmemeval"]))
        self.assertEqual(Counter(lo[q]["group"] for q in ids["locomo"]), {g:6 for g in range(10)})
        self.assertNotIn("c2:5",ids["locomo"])
        self.assertEqual(member_ids({},manifest,"locomo","external",scope={"ids":ids}),ids["locomo"])

    def test_only_one_changed_system_and_separate_outputs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            plan = {"config":{"seeds":[42,43],"baseline":{"rank":"native"}}}
            scope = {"parent_ref":ref(plan),"seeds":[42,43]}
            def frozen(system, identity=False):
                return dict(system=system, identity_control=identity, selected="A" if identity else "B1",
                            plan_ref=ref(plan), settings={"rank":"native" if identity else "passages"})
            bind(root/"data"/panel.FILE, scope)
            self.assertFalse(panel.admit(root,plan,"m0",frozen("m0",True),scope))
            self.assertIsNone(panel.selection(root))
            self.assertTrue(panel.admit(root,plan,"m1",frozen("m1"),scope))
            self.assertTrue(panel.admit(root,plan,"m1",frozen("m1"),scope))
            self.assertFalse(panel.admit(root,plan,"m2",frozen("m2"),scope))
            fresh = work_directory(root,"test","longmemeval","m1","x",42,"B")
            self.assertTrue(fresh.is_relative_to(root/panel.DIRECTORY))
            dev = work_directory(root,"validation","longmemeval","m1","x",42,"B")
            self.assertTrue(dev.is_relative_to(root/"predictions"))
