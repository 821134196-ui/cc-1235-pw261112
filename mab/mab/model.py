"""计划模型：步骤定义与按架构展开。

三类步骤严格区分：

* ``FILE`` —— 纯文件步骤（拷贝源码、解压、渲染配置），与目标指令集无关，
  全架构共享同一份产物，由宿主直接执行；
* ``BINARY`` —— 需要目标指令集的编译/链接步骤，结果与架构、工具链版本绑定；
* ``PROBE`` —— 含本地编译探测（configure / 试编译特性检测）的步骤，
  结果除与架构、工具链版本绑定外，还与执行形态（原生 / 模拟）绑定。
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional


class StepKind(str, enum.Enum):
    FILE = "file"
    BINARY = "binary"
    PROBE = "probe"


@dataclass(frozen=True)
class Step:
    """构建图中的一个步骤声明（与具体架构无关的模板）。"""

    name: str
    kind: StepKind
    duration: float
    """虚拟时钟下的耗时（秒），真实环境由执行后端回填实测值。"""
    deps: tuple[str, ...] = ()
    tool: Optional[str] = None
    """该步骤使用的构建工具名（如 gcc）；FILE 步骤为 None。"""
    payload: bytes = b""
    """步骤自身的输入内容（命令、脚本、配置等），参与内容寻址。"""


@dataclass(frozen=True)
class Plan:
    """一份多架构构建计划：步骤 DAG + 目标架构列表。"""

    steps: tuple[Step, ...]
    arches: tuple[str, ...]

    def by_name(self, name: str) -> Step:
        for s in self.steps:
            if s.name == name:
                return s
        raise KeyError(f"unknown step: {name}")

    def _validate(self) -> None:
        names = {s.name for s in self.steps}
        for s in self.steps:
            for d in s.deps:
                if d not in names:
                    raise ValueError(f"step {s.name!r} 依赖不存在的步骤 {d!r}")
            if s.kind is StepKind.FILE and s.tool is not None:
                raise ValueError(f"FILE 步骤 {s.name!r} 不应绑定工具链")
            if s.kind is not StepKind.FILE and not s.tool:
                raise ValueError(f"{s.kind.value} 步骤 {s.name!r} 必须声明 tool")

    def instances(self) -> list["Instance"]:
        """把步骤模板展开为可调度实例。

        FILE 步骤只有一个全架构共享实例（arch=None）；
        BINARY/PROBE 步骤每个目标架构各展开一个实例。
        """
        self._validate()
        out: list[Instance] = []
        for step in self.steps:
            if step.kind is StepKind.FILE:
                out.append(Instance(step=step, arch=None))
            else:
                for arch in self.arches:
                    out.append(Instance(step=step, arch=arch))
        return out


@dataclass(frozen=True)
class Instance:
    """步骤模板在某个架构上的一次具体展开。"""

    step: Step
    arch: Optional[str]

    @property
    def id(self) -> str:
        if self.arch is None:
            return self.step.name
        return f"{self.step.name}[{self.arch}]"

    @property
    def is_shared(self) -> bool:
        return self.arch is None
