"""构建器：编排计划展开、缓存命中、调度与产物落盘。

一次 :meth:`Builder.build` 的流程（惰性解析，而不是先全量预解析）：

1. 实例在依赖全部完成、进入派发队列时才计算缓存键——此刻上游产物
   地址已知，Merkle 输入折叠才成立；
2. planner 先查仓库：命中则实例零耗时完成、不占执行器；未命中才
   交给执行器选择（原生优先，排队过长时与模拟器比预计完成时刻）；
3. PROBE 的键含执行形态，而形态由调度器决定，因此 PROBE 的键在
   真正派发的那一刻才定稿，保证「模拟探测结论」永远写到 emulated
   键下，与原生结论物理隔离；
4. 掉线恢复就是对同一个仓库再调一次 :meth:`Builder.build`：
   仍可达的产物在 planner 里全部命中，只有失去放置的实例被重跑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .cache import CacheKey, address_of, make_key
from .model import Plan, StepKind
from .scheduler import (
    Cluster,
    HitVerdict,
    Policy,
    ScheduleResult,
    WorkItem,
    default_choose,
    simulate,
)
from .store import SHARED, ArtifactStore


@dataclass
class BuildRecord:
    inst_id: str
    step: str
    arch: Optional[str]
    kind: StepKind
    mode: str                       # file / native / emulated
    cache_hit: bool
    executor: Optional[str]
    start: Optional[float]
    finish: Optional[float]
    addr: str
    key_text: str


@dataclass
class BuildResult:
    records: dict[str, BuildRecord] = field(default_factory=dict)
    schedule: Optional[ScheduleResult] = None
    makespan: float = 0.0
    aborted: bool = False
    trace: list[dict] = field(default_factory=list)

    def executed(self) -> list[BuildRecord]:
        return [r for r in self.records.values() if not r.cache_hit]

    def hits(self) -> list[BuildRecord]:
        return [r for r in self.records.values() if r.cache_hit]

    def by_mode(self, mode: str) -> list[BuildRecord]:
        return [r for r in self.records.values() if r.mode == mode]


class BuildError(RuntimeError):
    pass


class Builder:
    def __init__(self, store: ArtifactStore, cluster: Cluster, plan: Plan,
                 tool_versions: dict[str, str]):
        self.store = store
        self.cluster = cluster
        self.plan = plan
        # 工具版本快照：构建期间固定，模拟「构建前在节点上采集编译器版本」
        self.tool_versions = dict(tool_versions)
        self._instances = {i.id: i for i in plan.instances()}
        self._deps = self._instance_deps()

    # ------------------------------------------------------------ 拓扑工具
    def _instance_deps(self) -> dict[str, tuple[str, ...]]:
        out: dict[str, tuple[str, ...]] = {}
        for inst in self.plan.instances():
            ds = []
            for d in inst.step.deps:
                dep_step = self.plan.by_name(d)
                ds.append(d if dep_step.kind is StepKind.FILE else f"{d}[{inst.arch}]")
            out[inst.id] = tuple(ds)
        return out

    def _assert_acyclic(self) -> None:
        indeg = {k: len(v) for k, v in self._deps.items()}
        ready = sorted(k for k, n in indeg.items() if n == 0)
        seen = 0
        while ready:
            cur = ready.pop(0)
            seen += 1
            for k, ds in self._deps.items():
                if cur in ds:
                    indeg[k] -= 1
                    if indeg[k] == 0:
                        ready.append(k)
            ready.sort()
        if seen != len(self._instances):
            raise BuildError("计划中存在依赖环")

    # ------------------------------------------------------------ 主入口
    def build(
        self,
        policy: Optional[Policy] = None,
        *,
        force_emulated: Optional[set[str]] = None,
        fault_at: Optional[float] = None,
        fault_node: Optional[str] = None,
    ) -> BuildResult:
        policy = policy or Policy()
        force_emulated = set(force_emulated or ())
        self._assert_acyclic()
        result = BuildResult()
        addrs: dict[str, str] = {}
        # 非 PROBE 实例的键不依赖调度形态，首次解析即定稿
        fixed_keys: dict[str, CacheKey] = {}

        def input_addrs_of(iid: str) -> dict[str, str]:
            # _deps 里是依赖实例 id；折叠输入时用其步骤名作字段名
            return {
                self._instances[dep_iid].step.name: addrs[dep_iid]
                for dep_iid in self._deps[iid]
            }

        def fixed_key(iid: str) -> CacheKey:
            if iid not in fixed_keys:
                inst = self._instances[iid]
                if inst.step.kind is StepKind.PROBE:
                    raise AssertionError("PROBE 键随执行形态延迟定稿，不存在固定键")
                fixed_keys[iid] = make_key(
                    inst, tool_versions=self.tool_versions, mode=None,
                    input_addrs=input_addrs_of(iid),
                )
            return fixed_keys[iid]

        def probe_key(iid: str, mode: str) -> CacheKey:
            return make_key(
                self._instances[iid], tool_versions=self.tool_versions,
                mode=mode, input_addrs=input_addrs_of(iid),
            )

        def planner(item: WorkItem, t: float):
            """派发裁决：先查缓存（零耗时命中），未命中再选执行器。

            PROBE 的形态优先级在这一层强制：
            原生策略只查 native 键；允许模拟时先查 native 再查 emulated，
            模拟产物永远不会在原生构建里被借用。
            """
            iid = item.id
            inst = item.inst

            if inst.step.kind is StepKind.PROBE:
                art = self.store.lookup(probe_key(iid, "native"),
                                        self.cluster.reachable())
                if art is not None:
                    return HitVerdict("native")
                if policy.allow_emulation:
                    art = self.store.lookup(probe_key(iid, "emulated"),
                                            self.cluster.reachable())
                    if art is not None:
                        return HitVerdict("emulated")
            else:
                art = self.store.lookup(fixed_key(iid), self.cluster.reachable())
                if art is not None:
                    return HitVerdict("file" if inst.is_shared else "native")

            # 未命中：走执行器选择（含原生/模拟的排队比较）
            return default_choose(self.cluster, policy, item, t, result.trace)

        def on_cache_hit(item: WorkItem, mode: str, t: float) -> None:
            iid = item.id
            inst = item.inst
            key = probe_key(iid, mode) if inst.step.kind is StepKind.PROBE \
                else fixed_key(iid)
            addrs[iid] = address_of(key)
            result.records[iid] = BuildRecord(
                inst_id=iid, step=inst.step.name, arch=inst.arch,
                kind=inst.step.kind, mode=mode, cache_hit=True,
                executor="cache", start=t, finish=t,
                addr=addrs[iid], key_text=key.to_text(),
            )

        def on_complete(item: WorkItem, mode: str, executor: str, t: float) -> None:
            iid = item.id
            inst = item.inst
            if inst.step.kind is StepKind.PROBE:
                # 形态此刻才定稿——模拟探测结论只可能落到 emulated 键
                key = probe_key(iid, mode if mode != "file" else "native")
            else:
                key = fixed_key(iid)
            placement = SHARED if mode == "file" else executor
            payload = key.to_text().encode() + b"\n" + inst.step.payload
            art = self.store.put(key, payload, placement)
            addrs[iid] = art.addr
            assignment = next(
                a for a in result.schedule.assignments  # type: ignore[union-attr]
                if a.item_id == iid
            )
            result.records[iid] = BuildRecord(
                inst_id=iid, step=inst.step.name, arch=inst.arch,
                kind=inst.step.kind, mode=mode, cache_hit=False,
                executor=executor, start=assignment.start,
                finish=assignment.finish, addr=art.addr,
                key_text=key.to_text(),
            )

        items = [
            WorkItem(
                inst=inst, base_duration=inst.step.duration,
                forced_emu=iid in force_emulated,
            )
            for iid, inst in sorted(self._instances.items())
        ]
        schedule = ScheduleResult()

        def on_complete(item: WorkItem, mode: str, executor: str, t: float) -> None:
            iid = item.id
            inst = item.inst
            if inst.step.kind is StepKind.PROBE:
                # 形态此刻才定稿——模拟探测结论只可能落到 emulated 键
                key = probe_key(iid, mode if mode != "file" else "native")
            else:
                key = fixed_key(iid)
            placement = SHARED if mode == "file" else executor
            payload = key.to_text().encode() + b"\n" + inst.step.payload
            art = self.store.put(key, payload, placement)
            addrs[iid] = art.addr
            # 同一实例在多次构建里可能被重复调度（如换节点恢复），取最后一条
            assignment = [a for a in schedule.assignments if a.item_id == iid][-1]
            result.records[iid] = BuildRecord(
                inst_id=iid, step=inst.step.name, arch=inst.arch,
                kind=inst.step.kind, mode=mode, cache_hit=False,
                executor=executor, start=assignment.start,
                finish=assignment.finish, addr=art.addr,
                key_text=key.to_text(),
            )

        simulate(
            self.cluster, items, self._deps, policy,
            planner=planner, on_complete=on_complete,
            on_cache_hit=on_cache_hit,
            fault_at=fault_at, fault_node=fault_node, trace=result.trace,
            result=schedule,
        )
        result.schedule = schedule
        result.makespan = schedule.makespan
        result.aborted = schedule.aborted
        return result
