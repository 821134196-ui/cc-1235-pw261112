#!/usr/bin/env python3
"""本地构建演示（无 docker/qemu 依赖，全部使用真实文件 I/O + 虚拟时钟）。

五个场景，每个场景都带断言，任何一条不满足即以非零码退出：

A. 完整多架构构建 + 二次构建全量命中
B. 错误架构不得借用；原生/模拟探测结果分库
C. 构建工具版本变化不得借用旧产物
D. 节点掉线：只补做失去产物的步骤（含构建中止后的恢复）
E. 等待原生节点 vs 使用模拟器的时间差

运行：python3 -m mab.demo
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

from .builder import Builder, BuildResult
from .model import Plan, Step, StepKind
from .scheduler import Cluster, Emulator, Node, Policy
from .store import SHARED, ArtifactStore

DEMO_ROOT = os.path.join(tempfile.gettempdir(), "mab-demo")

# ------------------------------------------------------------------ 演示计划
def demo_plan(arches: tuple[str, ...]) -> Plan:
    return Plan(
        steps=(
            Step("fetch-src", StepKind.FILE, 1.5, payload=b"tarball-v3"),
            Step("render-config", StepKind.FILE, 1.0, payload=b"config.tmpl"),
            Step("configure", StepKind.PROBE, 2.0,
                 deps=("fetch-src",), tool="gcc", payload=b"./configure --host=$TRIPLE"),
            Step("core", StepKind.BINARY, 3.0,
                 deps=("configure",), tool="gcc", payload=b"cc -c core.c"),
            Step("plugins", StepKind.BINARY, 2.5,
                 deps=("configure",), tool="gcc", payload=b"cc -c plugins.c"),
            Step("link", StepKind.BINARY, 2.0,
                 deps=("core", "plugins"), tool="gcc", payload=b"cc -o app *.o"),
        ),
        arches=arches,
    )


def fresh_store(name: str) -> ArtifactStore:
    root = os.path.join(DEMO_ROOT, name)
    shutil.rmtree(root, ignore_errors=True)
    return ArtifactStore(root)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"    ✓ {msg}")


def banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  场景 {title}")
    print("=" * 72)


def show_records(result: BuildResult, limit: int | None = None) -> None:
    rows = sorted(result.records.values(), key=lambda r: (r.arch or "", r.step))
    if limit:
        rows = rows[:limit]
    for r in rows:
        tag = "命中缓存" if r.cache_hit else f"执行({r.mode}@{r.executor})"
        arch = r.arch or "shared"
        print(f"    {r.step:<14} {arch:<8} {tag:<22} addr={r.addr[:10]}")


# ------------------------------------------------------------------ 场景 A
def scenario_a() -> None:
    banner("A：完整多架构构建 + 全量缓存复用")
    store = fresh_store("a")
    cluster = Cluster(
        nodes=[Node("amd64-n1", "amd64"), Node("amd64-n2", "amd64"),
               Node("arm64-a1", "arm64")],
        emulator=Emulator(),
    )
    b = Builder(store, cluster, demo_plan(("amd64", "arm64")),
                tool_versions={"gcc": "12.1.0"})

    print("  -- 第一次构建（冷缓存）--")
    r1 = b.build(Policy())
    show_records(r1)
    check(len(r1.executed()) == 10, "2 个共享 FILE + 每架构 4 步 ×2 = 10 个实例全部实际执行")
    check(len(r1.hits()) == 0, "冷缓存没有任何命中")
    file_recs = [x for x in r1.records.values() if x.kind is StepKind.FILE]
    for rec in file_recs:
        check(SHARED in store._placements.get(rec.addr, set()),
              f"FILE 产物 {rec.step} 位于共享存储 shared，全架构共用同一份")
    probe_addrs = {x.arch: x.addr for x in r1.records.values() if x.step == "configure"}
    check(probe_addrs["amd64"] != probe_addrs["arm64"],
          "两个架构的探测结论地址不同，天然无法互借")
    print(f"    冷构建总工期（虚拟时钟）：{r1.makespan:.1f}s")

    print("  -- 第二次构建（热缓存，重建同一计划）--")
    r2 = b.build(Policy())
    check(len(r2.hits()) == 10 and len(r2.executed()) == 0,
          "10 个实例全部命中，零执行、零调度")
    check(r2.makespan == 0.0, "热构建工期为 0（没有任何步骤需要排队）")

    print("\n  -- 缓存键长这样（以 configure 探测为例）--")
    rec = r1.records["configure[amd64]"]
    for line in rec.key_text.splitlines():
        print(f"    {line}")


# ------------------------------------------------------------------ 场景 B
def scenario_b() -> None:
    banner("B：错误架构不得借用；模拟探测结论与原生分库")
    store = fresh_store("b")
    tv = {"gcc": "12.1.0"}

    # 预置 amd64/arm64 的产物
    base = Builder(store, Cluster([Node("amd64-n1", "amd64"), Node("arm64-a1", "arm64")],
                                  Emulator()),
                   demo_plan(("amd64", "arm64")), tv)
    base.build(Policy())

    print("  -- B1：新增 riscv64 架构，configure 强制走模拟器（队列过长场景）--")
    c1 = Cluster([Node("riscv-r1", "riscv64")], Emulator())
    b1 = Builder(store, c1, demo_plan(("riscv64",)), tv)
    rb1 = b1.build(Policy(allow_emulation=True),
                   force_emulated={"configure[riscv64]"})
    show_records(rb1)
    check(len(rb1.hits()) == 2, "两个 FILE 步骤命中共享缓存（跨架构共享的唯一一类产物）")
    emu_rec = rb1.records["configure[riscv64]"]
    check(emu_rec.mode == "emulated" and not emu_rec.cache_hit,
          "configure 在模拟器上执行，探测结论写入 emulated 键")
    check("mode=emulated" in emu_rec.key_text, "探测键显式带 mode=emulated")

    print("  -- B2：同一架构改用原生策略构建，模拟结论不得被借用 --")
    c2 = Cluster([Node("riscv-r1", "riscv64")], Emulator())
    b2 = Builder(store, c2, demo_plan(("riscv64",)), tv)
    rb2 = b2.build(Policy(allow_emulation=False))
    native_rec = rb2.records["configure[riscv64]"]
    check(not native_rec.cache_hit and native_rec.mode == "native",
          "原生策略下 emulated 探测产物不被借用，configure 在原生节点重做")
    check(native_rec.addr != emu_rec.addr,
          "同一架构的原生/模拟探测结论是两个独立地址（分库）")
    check(SHARED not in store._placements.get(emu_rec.addr, set()),
          "模拟探测结论只留在模拟器本地，从未进入共享存储")

    print("  -- B3：其他架构再次构建，命中的仍是各自的旧探测产物 --")
    rb3 = Builder(
        store,
        Cluster([Node("amd64-n1", "amd64"), Node("arm64-a1", "arm64")], Emulator()),
        demo_plan(("amd64", "arm64")), tv,
    ).build(Policy())
    for arch in ("amd64", "arm64"):
        other = rb3.records[f"configure[{arch}]"]
        check(other.cache_hit and other.addr not in (emu_rec.addr, native_rec.addr),
              f"{arch} 命中自己的旧探测产物，没有错借 riscv64 的结论")

    print("  -- B4：riscv64 再次原生构建，这次应命中 B2 的原生探测产物 --")
    c4 = Cluster([Node("riscv-r1", "riscv64")], Emulator())
    rb4 = Builder(store, c4, demo_plan(("riscv64",)), tv).build(Policy())
    check(rb4.records["configure[riscv64]"].cache_hit,
          "原生探测产物可被后续原生构建正常复用")
    check(len(store.all_addrs()) >= 12, "仓库中两套探测结论同时保留，互不覆盖")


# ------------------------------------------------------------------ 场景 C
def scenario_c() -> None:
    banner("C：构建工具版本变化不得借用旧产物")
    store = fresh_store("c")
    cluster = Cluster([Node("amd64-n1", "amd64"), Node("arm64-a1", "arm64")], Emulator())
    plan = demo_plan(("amd64", "arm64"))
    old = Builder(store, cluster, plan, {"gcc": "12.1.0"})
    r_old = old.build(Policy())
    addrs_before = set(store.all_addrs())
    check(len(addrs_before) == 10, "旧版本构建产出 10 个产物")

    print("  -- gcc 12.1.0 -> 13.2.0 后重建 --")
    new = Builder(store, cluster, plan, {"gcc": "13.2.0"})
    r_new = new.build(Policy())
    show_records(r_new)
    check(len(r_new.hits()) == 2, "仅两个 FILE 步骤命中（与工具链无关）")
    check(len(r_new.executed()) == 8, "8 个 BINARY/PROBE 步骤全部重做")
    for rec in r_new.executed():
        check("toolver=13.2.0" in rec.key_text,
              f"{rec.inst_id} 的新键携带 gcc 13.2.0")
        check(rec.addr not in addrs_before,
              f"{rec.inst_id} 没有借用任何旧版本地址")
    old_file_addrs = {r.addr for r in r_old.records.values() if r.kind is StepKind.FILE}
    new_file_addrs = {r.addr for r in r_new.records.values() if r.kind is StepKind.FILE}
    check(old_file_addrs == new_file_addrs, "FILE 产物地址不变，继续共享")
    check(addrs_before < set(store.all_addrs()),
          "旧版本产物原样保留在仓库中（可回滚），新版本只新增不覆盖")
    print(f"    仓库产物数：{len(addrs_before)} -> {len(store.all_addrs())}")


# ------------------------------------------------------------------ 场景 D
def scenario_d() -> None:
    banner("D：节点掉线，只补做失去产物的步骤")

    print("  -- D1：双节点构建完成后一个节点掉线，原地恢复 --")
    store = fresh_store("d1")
    cluster = Cluster([Node("arm64-a1", "arm64"), Node("arm64-a2", "arm64")], Emulator())
    b = Builder(store, cluster, demo_plan(("arm64",)), {"gcc": "12.1.0"})
    r0 = b.build(Policy())
    lost_addrs = set(store.drop_node("arm64-a1"))
    surviving = set(store.all_addrs())
    print(f"    arm64-a1 掉线：{len(lost_addrs)} 个产物失去放置，"
          f"{len(surviving)} 个仍可达")
    check(0 < len(lost_addrs) < len(r0.records), "只丢失掉线节点本地的部分产物")

    r1 = b.build(Policy())
    show_records(r1)
    check({r.addr for r in r1.executed()} == lost_addrs,
          "恢复构建执行的实例恰好对应丢失产物，一个不多一个不少")
    check({r.addr for r in r1.hits()} == surviving,
          "其余产物（含另一节点上的）全部命中，不重做")
    check(all(r.addr in lost_addrs for r in r1.executed()),
          "内容寻址保证补做产物与原地址一致，下游无需级联重建")
    print("  -- D2：构建进行中单节点掉线，无备用节点 -> 中止；换新节点恢复 --")
    store2 = fresh_store("d2")
    c2 = Cluster([Node("arm64-a1", "arm64")], Emulator())
    b2 = Builder(store2, c2, demo_plan(("arm64",)), {"gcc": "12.1.0"})
    ra = b2.build(Policy(), fault_at=4.0, fault_node="arm64-a1")
    check(ra.aborted, "唯一原生节点掉线且无模拟器许可时，构建中止（部分产物保留）")
    check(ra.schedule.fault_node == "arm64-a1", "故障节点与时刻已记录")
    done_before = set(ra.records)
    print(f"    中止前已完成：{sorted(done_before)}")

    lost2 = set(store2.drop_node("arm64-a1"))

    def reachable_step_arch(store: ArtifactStore) -> set[tuple[str, str]]:
        out: set[tuple[str, str]] = set()
        for addr in store.all_addrs():
            with open(os.path.join(store.meta_dir, f"{addr}.json"),
                      encoding="utf-8") as f:
                fields = dict(
                    line.split("=", 1)
                    for line in json.load(f)["key"].splitlines()
                )
            out.add((fields["step"], fields["arch"]))
        return out

    reachable_pairs = reachable_step_arch(store2)
    c3 = Cluster([Node("arm64-a2", "arm64")], Emulator())
    b3 = Builder(store2, c3, demo_plan(("arm64",)), {"gcc": "12.1.0"})
    rb = b3.build(Policy())
    reran_pairs = {(r.step, r.arch or "-") for r in rb.executed()}
    expected_reran = {
        (inst.step.name, inst.arch or "-")
        for inst in b3.plan.instances()
        if (inst.step.name, inst.arch or "-") not in reachable_pairs
    }
    check(reran_pairs == expected_reran,
          "恢复后重跑集合 == 掉线后仓库中无可达产物的实例集合")
    check(all(r.kind is StepKind.FILE for r in rb.hits()),
          "FILE 产物在共享存储上幸存，恢复时直接命中")
    check(not rb.aborted and len(rb.records) == 6, "恢复构建跑完全部 6 个实例")


# ------------------------------------------------------------------ 场景 E
def scenario_e() -> None:
    banner("E：等待原生节点 vs 使用模拟器的时间差")
    plan = demo_plan(("amd64", "arm64"))
    tv = {"gcc": "12.1.0"}
    common_nodes = [Node("amd64-n1", "amd64"), Node("arm64-a1", "arm64")]
    penalty, threshold = 1.8, 1.0

    s_native = fresh_store("e-native")
    r_native = Builder(s_native, Cluster(common_nodes, Emulator(penalty=penalty)),
                       plan, tv).build(Policy(allow_emulation=False))

    s_emu = fresh_store("e-emu")
    r_emu = Builder(s_emu, Cluster(common_nodes, Emulator(penalty=penalty)),
                    plan, tv).build(
        Policy(allow_emulation=True, emu_wait_threshold=threshold))

    print("  调度决策追踪（仅列发生排队判断的目标架构步骤）：")
    print(f"    {'实例':<22}{'时刻':>6}{'原生等待':>10}{'原生完成':>10}"
          f"{'模拟完成':>10}  决策")
    for tr in r_emu.trace:
        print(f"    {tr['item']:<22}{tr['at']:>6.1f}"
              f"{(tr['native_wait'] if tr['native_wait'] is not None else float('nan')):>10.1f}"
              f"{(tr['native_finish'] if tr['native_finish'] is not None else float('nan')):>10.1f}"
              f"{(tr['emu_finish'] if tr['emu_finish'] is not None else float('nan')):>10.1f}"
              f"  {tr['decision']}")

    emu_steps = [r for r in r_emu.by_mode("emulated")]
    check(len(emu_steps) >= 1, "排队超过阈值时确实有步骤转到模拟器")
    check(all("mode=emulated" in r.key_text for r in emu_steps if r.kind is StepKind.PROBE),
          "转模拟的探测步骤写入 emulated 键，不污染原生缓存")
    delta = r_native.makespan - r_emu.makespan
    check(delta > 0, f"模拟器方案总工期更短（{r_emu.makespan:.1f}s < {r_native.makespan:.1f}s）")

    print("\n  工期对比（虚拟时钟，相同计划、相同冷缓存）：")
    print(f"    只等原生节点          : {r_native.makespan:6.1f}s")
    print(f"    允许转模拟(p={penalty:<3}) : {r_emu.makespan:6.1f}s")
    print(f"    时间差                : {delta:6.1f}s "
          f"（节省 {100 * delta / r_native.makespan:.1f}%）")
    print("\n  盈亏平衡条件（模拟器什么时候真的更快）：")
    print("    设步骤原生耗时 d、模拟惩罚 p、原生排队 W_n、模拟器排队 W_e：")
    print("    W_e + p·d < W_n + d  ⇔  (p−1)·d < W_n − W_e")
    print(f"    以 plugins[d=2.5, p={penalty}] 为例："
          f"(p−1)·d = {(penalty - 1) * 2.5:.1f}s，原生排队 3.0s、模拟排队 0s → 转模拟")


# ------------------------------------------------------------------ main
def main() -> int:
    print(f"演示仓库根目录：{DEMO_ROOT}（每次运行重建，可直接 ls 检查文件布局）")
    try:
        scenario_a()
        scenario_b()
        scenario_c()
        scenario_d()
        scenario_e()
    except AssertionError as e:
        print(f"\n✗ 验证失败：{e}", file=sys.stderr)
        return 1
    print("\n" + "=" * 72)
    print("  全部场景验证通过 ✅")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
