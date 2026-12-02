"""单元测试：python3 -P -m unittest discover -s tests -v"""

import os
import shutil
import tempfile
import unittest

from mab.builder import Builder
from mab.cache import make_key
from mab.model import Plan, Step, StepKind
from mab.scheduler import Cluster, Emulator, Node, Policy
from mab.store import SHARED, ArtifactStore


def plan() -> Plan:
    return Plan(
        steps=(
            Step("src", StepKind.FILE, 1.0, payload=b"src"),
            Step("probe", StepKind.PROBE, 2.0, deps=("src",),
                 tool="gcc", payload=b"configure"),
            Step("build", StepKind.BINARY, 3.0, deps=("probe",),
                 tool="gcc", payload=b"make"),
        ),
        arches=("amd64", "arm64"),
    )


class CacheKeyTests(unittest.TestCase):
    def setUp(self):
        self.insts = {i.id: i for i in plan().instances()}
        self.tv = {"gcc": "12.1.0"}
        self.inputs = {"src": "a" * 64}

    def test_file_key_has_no_arch_or_tool(self):
        key = make_key(self.insts["src"], tool_versions={},
                       mode=None, input_addrs={})
        self.assertIsNone(key.arch)
        self.assertIsNone(key.toolver)
        self.assertNotIn("arm64", key.to_text())

    def test_arch_isolation(self):
        ka = make_key(self.insts["probe[amd64]"], tool_versions=self.tv,
                      mode="native", input_addrs=self.inputs)
        kb = make_key(self.insts["probe[arm64]"], tool_versions=self.tv,
                      mode="native", input_addrs=self.inputs)
        self.assertNotEqual(ka.to_text(), kb.to_text())

    def test_tool_version_isolation(self):
        old = make_key(self.insts["build[amd64]"], tool_versions={"gcc": "12"},
                       mode=None, input_addrs=self.inputs)
        new = make_key(self.insts["build[amd64]"], tool_versions={"gcc": "13"},
                       mode=None, input_addrs=self.inputs)
        self.assertNotEqual(old.to_text(), new.to_text())

    def test_probe_mode_isolation(self):
        n = make_key(self.insts["probe[amd64]"], tool_versions=self.tv,
                     mode="native", input_addrs=self.inputs)
        e = make_key(self.insts["probe[amd64]"], tool_versions=self.tv,
                     mode="emulated", input_addrs=self.inputs)
        self.assertNotEqual(n.to_text(), e.to_text())
        self.assertIn("mode=emulated", e.to_text())

    def test_binary_has_no_mode(self):
        key = make_key(self.insts["build[amd64]"], tool_versions=self.tv,
                       mode=None, input_addrs=self.inputs)
        self.assertIsNone(key.mode)

    def test_input_change_propagates_merkle(self):
        k1 = make_key(self.insts["build[amd64]"], tool_versions=self.tv,
                      mode=None, input_addrs={"probe": "x"})
        k2 = make_key(self.insts["build[amd64]"], tool_versions=self.tv,
                      mode=None, input_addrs={"probe": "y"})
        self.assertNotEqual(k1.to_text(), k2.to_text())

    def test_missing_tool_version_refuses_build(self):
        with self.assertRaises(KeyError):
            make_key(self.insts["build[amd64]"], tool_versions={},
                     mode=None, input_addrs=self.inputs)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="mab-test-")
        self.store = ArtifactStore(self.root)
        insts = {i.id: i for i in plan().instances()}
        self.key = make_key(insts["build[amd64]"], tool_versions={"gcc": "12"},
                            mode=None, input_addrs={"probe": "x"})

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_put_and_reload_persists_placements(self):
        self.store.put(self.key, b"data", "node-a")
        reloaded = ArtifactStore(self.root)
        hit = reloaded.lookup(self.key, {"shared", "node-a"})
        self.assertIsNotNone(hit)

    def test_unreachable_placement_misses(self):
        self.store.put(self.key, b"data", "node-a")
        self.assertIsNone(self.store.lookup(self.key, {"shared", "node-b"}))

    def test_drop_node_loses_only_local_artifacts(self):
        other_key = make_key(
            next(i for i in plan().instances() if i.id == "build[arm64]"),
            tool_versions={"gcc": "12"}, mode=None, input_addrs={"probe": "x"})
        self.store.put(self.key, b"a", "node-a")
        self.store.put(other_key, b"b", "node-b")
        lost = self.store.drop_node("node-a")
        self.assertEqual(lost, [self.store.addr_of(self.key)])
        self.assertIsNone(self.store.lookup(self.key, {"node-a", "node-b", "shared"}))
        self.assertIsNotNone(self.store.lookup(other_key, {"node-b"}))

    def test_shared_copy_survives_node_drop(self):
        self.store.put(self.key, b"a", "node-a")
        self.store.promote_to_shared(self.key)
        self.store.drop_node("node-a")
        self.assertIsNotNone(self.store.lookup(self.key, {"shared"}))

    def test_drop_shared_rejected(self):
        with self.assertRaises(ValueError):
            self.store.drop_node(SHARED)


class BuilderIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="mab-test-")
        self.tv = {"gcc": "12.1.0"}

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _builder(self, store, nodes, tv=None):
        return Builder(
            store,
            Cluster(nodes, Emulator(penalty=2.0)),
            plan(), tv or self.tv,
        )

    def test_cold_then_warm_build(self):
        store = ArtifactStore(os.path.join(self.root, "s"))
        b = self._builder(store, [Node("n-amd", "amd64"), Node("n-arm", "arm64")])
        r1 = b.build(Policy())
        self.assertEqual(len(r1.executed()), 5)  # 1 FILE + 2×(PROBE+BINARY)
        r2 = b.build(Policy())
        self.assertEqual(len(r2.hits()), 5)
        self.assertEqual(r2.makespan, 0.0)

    def test_emulated_probe_never_borrowed_by_native_policy(self):
        store = ArtifactStore(os.path.join(self.root, "s"))
        nodes = [Node("n-amd", "amd64"), Node("n-arm", "arm64")]
        # 允许模拟，强制 arm64 探测走模拟器
        r = self._builder(store, nodes).build(
            Policy(allow_emulation=True, emu_wait_threshold=0.0),
            force_emulated={"probe[arm64]"},
        )
        emu = r.records["probe[arm64]"]
        self.assertEqual(emu.mode, "emulated")

        # 原生策略重建：模拟探测不得命中，必须重做
        store2 = ArtifactStore(os.path.join(self.root, "s"))
        r2 = self._builder(store2, nodes).build(Policy(allow_emulation=False))
        self.assertFalse(r2.records["probe[arm64]"].cache_hit)
        self.assertEqual(r2.records["probe[arm64]"].mode, "native")

    def test_tool_bump_reuses_only_file_steps(self):
        store = ArtifactStore(os.path.join(self.root, "s"))
        nodes = [Node("n-amd", "amd64"), Node("n-arm", "arm64")]
        self._builder(store, nodes).build(Policy())
        r = self._builder(store, nodes, {"gcc": "13.2.0"}).build(Policy())
        self.assertEqual({r_i.step for r_i in r.hits()}, {"src"})
        self.assertEqual(len(r.executed()), 4)

    def test_recovery_reruns_only_lost_instances(self):
        store = ArtifactStore(os.path.join(self.root, "s"))
        nodes = [Node("n-arm", "arm64", slots=2)]
        b = self._builder(store, nodes)
        b.build(Policy())
        lost = set(store.drop_node("n-arm"))
        self.assertTrue(lost)

        b2 = self._builder(store, [Node("n-arm2", "arm64", slots=2)])
        r = b2.build(Policy())
        self.assertEqual({x.addr for x in r.executed()}, lost)
        # FILE 产物在 shared 上幸存
        self.assertTrue(all(x.kind is StepKind.FILE for x in r.hits()))


if __name__ == "__main__":
    unittest.main()
