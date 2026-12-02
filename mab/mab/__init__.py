"""mab —— 多架构镜像构建器（教学/演示实现）。"""

from .builder import Builder, BuildRecord, BuildResult
from .cache import CacheKey, address_of, make_key
from .model import Instance, Plan, Step, StepKind
from .scheduler import Cluster, Emulator, Node, Policy, simulate
from .store import ArtifactStore, SHARED

__all__ = [
    "Builder", "BuildRecord", "BuildResult",
    "CacheKey", "address_of", "make_key",
    "Instance", "Plan", "Step", "StepKind",
    "Cluster", "Emulator", "Node", "Policy", "simulate",
    "ArtifactStore", "SHARED",
]
