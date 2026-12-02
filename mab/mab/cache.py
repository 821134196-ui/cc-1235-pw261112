"""缓存键与内容寻址。

键的设计是本构建器正确性的核心，三类步骤的键字段不同：

====== ========== ========== ========== ==========
步骤   kind       arch       toolver    mode
====== ========== ========== ========== ==========
FILE   ✓          ✗          ✗          ✗
BINARY ✓          ✓          ✓          ✗
PROBE  ✓          ✓          ✓          ✓
====== ========== ========== ========== ==========

* FILE 不含 arch：纯文件产物天然可在架构间共享；
* BINARY/PROBE 含 arch + 工具版本：错误架构的产物、升级过的编译器
  都不可能命中旧键；
* PROBE 额外含执行形态（native/emulated）：模拟运行得到的探测结论
  与原生节点的结论分库存放，绝不进入两个架构共用的缓存
  （而且每个架构自身的原生/模拟结果也分开）。

实例的输入依赖（上游产物地址 + 本步骤内容）以 Merkle 方式折叠进键，
任何上游变化都会改变本步骤的键，形成 DAG 级的内容寻址。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

from .model import Instance, StepKind


@dataclass(frozen=True)
class CacheKey:
    kind: StepKind
    step: str
    arch: Optional[str]
    tool: Optional[str]
    toolver: Optional[str]
    mode: Optional[str]  # 仅 PROBE 使用：native / emulated
    inputs_digest: str

    def to_text(self) -> str:
        """稳定、可读、可比较的序列化形式（同时作为寻址原文）。"""
        lines = [
            f"kind={self.kind.value}",
            f"step={self.step}",
            f"arch={self.arch or '-'}",
            f"tool={self.tool or '-'}",
            f"toolver={self.toolver or '-'}",
            f"mode={self.mode or '-'}",
            f"inputs={self.inputs_digest}",
        ]
        return "\n".join(lines)

    def short(self) -> str:
        return address_of(self)[:12]


def _fold_inputs(step_payload: bytes, input_addrs: dict[str, str]) -> str:
    h = hashlib.sha256()
    h.update(b"payload:")
    h.update(str(len(step_payload)).encode())
    h.update(b":")
    h.update(step_payload)
    for name in sorted(input_addrs):
        h.update(b"|dep:")
        h.update(name.encode())
        h.update(b"=")
        h.update(input_addrs[name].encode())
    return h.hexdigest()


def make_key(
    inst: Instance,
    *,
    tool_versions: dict[str, str],
    mode: Optional[str],
    input_addrs: dict[str, str],
) -> CacheKey:
    """为一个实例计算缓存键。

    :param tool_versions: 工具名 -> 版本（构建开始时快照，构建中不变）
    :param mode: PROBE 的执行形态 native/emulated；其他步骤传 None
    :param input_addrs: 上游依赖名 -> 产物地址
    """
    step = inst.step
    digest = _fold_inputs(step.payload, input_addrs)

    if step.kind is StepKind.FILE:
        if mode is not None:
            raise ValueError("FILE 步骤没有执行形态之分")
        return CacheKey(StepKind.FILE, step.name, None, None, None, None, digest)

    if step.tool is None:  # model 层已校验，这里只是让类型检查器满意
        raise AssertionError("non-FILE step must declare a tool")
    toolver = tool_versions.get(step.tool)
    if not toolver:
        raise KeyError(f"缺少工具 {step.tool!r} 的版本快照，拒绝构建（拒绝借用未知版本产物）")
    if inst.arch is None:
        raise AssertionError("non-FILE instance must carry an arch")

    if step.kind is StepKind.BINARY:
        if mode is not None:
            raise ValueError("BINARY 步骤不区分执行形态（产物本身由 arch+toolver 界定）")
        return CacheKey(StepKind.BINARY, step.name, inst.arch, step.tool, toolver, None, digest)

    # PROBE：执行形态进键
    if mode not in ("native", "emulated"):
        raise ValueError("PROBE 步骤必须显式指定 native/emulated")
    return CacheKey(StepKind.PROBE, step.name, inst.arch, step.tool, toolver, mode, digest)


def address_of(key: CacheKey) -> str:
    """键 -> 内容地址。键不同则地址必然不同。"""
    return hashlib.sha256(key.to_text().encode()).hexdigest()
