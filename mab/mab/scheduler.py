"""虚拟时钟调度器（离散事件模拟）。

真实环境里这一层对应：K8s/构建队列 + binfmt_misc/QEMU 模拟后端。
演示环境没有这些设施，因此用虚拟时钟精确复现同样的调度决策，
并把「等待原生节点」与「使用模拟器」的时间差量化到秒。

关键策略：

* 原生优先；只有当某架构原生节点的最早空闲时刻距现在超过
  ``emu_wait_threshold`` 时，才比较模拟器的**预计完成时刻**，
  谁先完成用谁（不是盲目转模拟）；
* FILE 实例永远由宿主执行，不占目标架构节点；
* 模拟器的耗时 = 原生耗时 × ``penalty``（QEMU 用户态模拟的典型量级，
  真实值由执行后端实测校准）；
* 支持在虚拟时刻 ``fault_at`` 让节点掉线：其上未完成的预约全部撤销，
  实例重新回到就绪队列。
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

from .model import Instance

ExecutorCb = Callable[["WorkItem", str, str, float], None]
HitCb = Callable[["WorkItem", str, float], None]


@dataclass
class _Executor:
    name: str          # 节点名（同节点的多个槽位共用）
    slot: int
    kind: str          # file / native / emu
    arch: Optional[str]
    penalty: float = 1.0
    free_at: float = 0.0

    @property
    def id(self) -> str:
        return f"{self.name}#slot{self.slot}"


class Node:
    """一个原生构建节点（某架构，可多个并行槽位）。"""

    def __init__(self, name: str, arch: str, slots: int = 1):
        self.name = name
        self.arch = arch
        self.slots = slots
        self.online = True


class Emulator:
    """模拟执行后端（如注册了 binfmt_misc 的 qemu-user）。"""

    def __init__(self, name: str = "qemu-emulator", penalty: float = 2.5, slots: int = 2):
        self.name = name
        self.penalty = penalty
        self.slots = slots
        self.online = True


@dataclass
class WorkItem:
    inst: Instance
    base_duration: float
    forced_emu: bool = False

    @property
    def id(self) -> str:
        return self.inst.id


@dataclass(frozen=True)
class HitVerdict:
    """缓存命中：实例在当前时刻立即完成，不占用任何执行器。"""
    mode: str          # file / native / emulated


@dataclass(frozen=True)
class RunVerdict:
    """需要实际执行：执行器、形态与耗时已定稿。"""
    executor: "_Executor"
    mode: str          # file / native / emulated
    duration: float


Verdict = Union[HitVerdict, RunVerdict]
# planner(item, now) -> 裁决；None 表示当前无可用执行器，稍后重试
Planner = Callable[["WorkItem", float], Optional[Verdict]]


@dataclass
class Assignment:
    item_id: str
    mode: str                 # native / emulated / file
    executor: str
    start: float
    finish: float


@dataclass
class ScheduleResult:
    assignments: list[Assignment] = field(default_factory=list)
    completed: set[str] = field(default_factory=set)
    makespan: float = 0.0
    fault_at: Optional[float] = None
    fault_node: Optional[str] = None
    aborted: bool = False


class Cluster:
    def __init__(self, nodes: list[Node], emulator: Emulator, file_host_slots: int = 4):
        self.nodes = nodes
        self.emulator = emulator
        self._executors: list[_Executor] = []
        for n in nodes:
            for i in range(n.slots):
                self._executors.append(_Executor(n.name, i, "native", n.arch))
        for i in range(emulator.slots):
            self._executors.append(
                _Executor(emulator.name, i, "emu", None, penalty=emulator.penalty)
            )
        for i in range(file_host_slots):
            self._executors.append(_Executor("host", i, "file", None))

    def online_native_executors(self, arch: str) -> list[_Executor]:
        return [
            e for e in self._executors
            if e.kind == "native" and e.arch == arch
            and self._node(e.name).online
        ]

    def emu_executors(self) -> list[_Executor]:
        if not self.emulator.online:
            return []
        return [e for e in self._executors if e.kind == "emu"]

    def file_executors(self) -> list[_Executor]:
        return [e for e in self._executors if e.kind == "file"]

    def _node(self, name: str) -> Node:
        return next(n for n in self.nodes if n.name == name)

    def reachable(self) -> set[str]:
        """当前可达的放置位置：在线节点 + 模拟器 + 宿主 + 共享存储。"""
        places = {"shared", "host", self.emulator.name}
        places.update(n.name for n in self.nodes if n.online)
        return places

    def drop_node(self, name: str) -> None:
        node = self._node(name)
        node.online = False

    def executors_of_node(self, name: str) -> list[_Executor]:
        return [e for e in self._executors if e.name == name]


@dataclass
class Policy:
    allow_emulation: bool = False
    emu_wait_threshold: float = 3.0
    """原生队列预计等待超过该秒数时，允许与模拟器比预计完成时刻。"""


def default_choose(
    cluster: "Cluster",
    policy: Policy,
    item: WorkItem,
    t: float,
    trace: Optional[list[dict]] = None,
) -> Optional[RunVerdict]:
    """原生优先、按预计完成时刻决定是否转模拟的默认执行器选择。"""
    inst = item.inst
    if inst.is_shared:
        pool = cluster.file_executors()
        if not pool:
            return None
        ex = min(pool, key=lambda e: e.free_at)
        return RunVerdict(ex, "file", item.base_duration)

    native = cluster.online_native_executors(inst.arch)  # type: ignore[arg-type]
    emu = cluster.emu_executors()

    if item.forced_emu:
        if not emu:
            return None
        ex = min(emu, key=lambda e: e.free_at)
        start = max(t, ex.free_at)
        if trace is not None:
            trace.append({
                "item": item.id, "at": t, "decision": "forced-emulated",
                "native_wait": None, "native_finish": None,
                "emu_finish": start + item.base_duration * ex.penalty,
            })
        return RunVerdict(ex, "emulated", item.base_duration * ex.penalty)

    if native:
        nx = min(native, key=lambda e: e.free_at)
        native_start = max(t, nx.free_at)
        native_finish = native_start + item.base_duration
        wait = native_start - t

        if not policy.allow_emulation or not emu or wait <= policy.emu_wait_threshold:
            if trace is not None:
                trace.append({
                    "item": item.id, "at": t,
                    "decision": "native(queue-short)" if wait <= policy.emu_wait_threshold
                    else "native(emu-disabled)",
                    "native_wait": wait, "native_finish": native_finish,
                    "emu_finish": None,
                })
            return RunVerdict(nx, "native", item.base_duration)

        ex = min(emu, key=lambda e: e.free_at)
        emu_start = max(t, ex.free_at)
        emu_finish = emu_start + item.base_duration * ex.penalty
        decision = "emulated(faster-finish)" if emu_finish < native_finish \
            else "native(faster-finish)"
        if trace is not None:
            trace.append({
                "item": item.id, "at": t, "decision": decision,
                "native_wait": wait, "native_finish": native_finish,
                "emu_finish": emu_finish,
            })
        if emu_finish < native_finish:
            return RunVerdict(ex, "emulated", item.base_duration * ex.penalty)
        return RunVerdict(nx, "native", item.base_duration)

    # 没有任何在线原生节点
    if policy.allow_emulation and emu:
        ex = min(emu, key=lambda e: e.free_at)
        start = max(t, ex.free_at)
        if trace is not None:
            trace.append({
                "item": item.id, "at": t, "decision": "emulated(no-native-node)",
                "native_wait": None, "native_finish": None,
                "emu_finish": start + item.base_duration * ex.penalty,
            })
        return RunVerdict(ex, "emulated", item.base_duration * ex.penalty)
    return None


def simulate(
    cluster: Cluster,
    items: list[WorkItem],
    deps: dict[str, tuple[str, ...]],
    policy: Policy,
    *,
    planner: Optional[Planner] = None,
    on_complete: Optional[ExecutorCb] = None,
    on_cache_hit: Optional[HitCb] = None,
    fault_at: Optional[float] = None,
    fault_node: Optional[str] = None,
    trace: Optional[list[dict]] = None,
    result: Optional[ScheduleResult] = None,
) -> ScheduleResult:
    """跑一次虚拟时钟调度。

    :param deps: 实例 id -> 依赖实例 id 元组
    :param planner: 派发裁决钩子（先问缓存，再选执行器）；缺省只做执行器选择
    :param on_complete: 实际执行实例在完成时刻的回调（虚拟时间序），用于落产物
    :param on_cache_hit: 命中实例在零耗时完成时刻的回调
    :param fault_at/fault_node: 在该虚拟时刻让节点掉线
    :param result: 可选的外部结果对象（供回调在返回前读取 assignments）
    """
    if planner is None:
        planner = lambda item, t: default_choose(cluster, policy, item, t, trace)

    result = result if result is not None else ScheduleResult()
    by_id = {it.id: it for it in items}
    remain: dict[str, set[str]] = {k: set(v) for k, v in deps.items()}
    ready: set[str] = {k for k, v in remain.items() if not v}
    done: set[str] = set()
    assigned: set[str] = set()

    # (finish_time, seq, kind, executor_id, item_id)
    events: list[tuple[float, int, str, str, str]] = []
    seq = 0
    now = 0.0

    def finish_item(item_id: str, t: float) -> None:
        """统一的完成收尾：登记、回调、释放下游。"""
        done.add(item_id)
        result.completed.add(item_id)
        assigned.discard(item_id)
        ready.discard(item_id)
        for other, deps_set in remain.items():
            if item_id in deps_set:
                deps_set.discard(item_id)
                if not deps_set and other not in done:
                    ready.add(other)

    while True:
        # 1) 尽量派发当前就绪实例（按 id 稳定排序，保证可复现）
        progressed = True
        while progressed:
            progressed = False
            for item_id in sorted(ready):
                if item_id in assigned:
                    continue
                verdict = planner(by_id[item_id], now)
                if verdict is None:
                    continue  # 无可用执行器，留在就绪队列
                if isinstance(verdict, HitVerdict):
                    result.assignments.append(
                        Assignment(item_id, verdict.mode, "cache", now, now))
                    if on_cache_hit is not None:
                        on_cache_hit(by_id[item_id], verdict.mode, now)
                    finish_item(item_id, now)
                    progressed = True  # 同刻释放的下游可继续派发
                else:
                    ex = verdict.executor
                    start = max(now, ex.free_at)
                    finish = start + verdict.duration
                    ex.free_at = finish
                    heapq.heappush(events, (finish, seq, "done", ex.id, item_id))
                    seq += 1
                    assigned.add(item_id)
                    result.assignments.append(
                        Assignment(item_id, verdict.mode, ex.name, start, finish))

        # 2) 终止条件
        if not events:
            if ready - assigned or any(remain.values()):
                # 有活但没有任何执行器能接：故障导致的中止
                result.aborted = True
            result.makespan = now
            return result

        # 3) 推进虚拟时钟，处理同一时刻的全部完成事件
        t = events[0][0]
        now = t
        same_time: list[tuple[float, int, str, str, str]] = []
        while events and events[0][0] == t:
            same_time.append(heapq.heappop(events))

        # 故障注入：先处理 t 时刻完成，再让节点掉线
        fault_here = (
            fault_at is not None and fault_node is not None
            and t >= fault_at and cluster._node(fault_node).online
        )

        for ev in same_time:
            _, _, _, ex_id, item_id = ev
            if fault_here and ex_id.startswith(fault_node + "#"):
                continue  # 掉线节点上该时刻的完成作废
            ex = next(e for e in cluster._executors if e.id == ex_id)
            assignment = next(a for a in result.assignments if a.item_id == item_id)
            if on_complete is not None:
                on_complete(by_id[item_id], assignment.mode, ex.name, t)
            finish_item(item_id, t)

        if fault_here:
            cluster.drop_node(fault_node)  # type: ignore[arg-type]
            # 撤销该节点上所有未来预约，实例重回就绪队列
            kept: list[tuple[float, int, str, str, str]] = []
            requeued: set[str] = set()
            for ev in events:
                if ev[3].startswith(fault_node + "#"):  # type: ignore[str-bytes-safe]
                    requeued.add(ev[4])
                    result.assignments = [a for a in result.assignments if a.item_id != ev[4]]
                else:
                    kept.append(ev)
            events = kept
            heapq.heapify(events)
            for item_id in requeued:
                assigned.discard(item_id)
                ready.add(item_id)
            result.fault_at = t
            result.fault_node = fault_node
            result.makespan = t
            # 没有任何执行器能继续（演示中的单节点场景）→ 返回部分结果交恢复流程
            if not any(
                planner(by_id[i], now) is not None
                for i in ready
            ) and not events:
                result.aborted = True
                return result
