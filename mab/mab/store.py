"""产物仓库：内容寻址存储 + 节点放置表。

真实文件布局（根目录可直接用 ls 查看，便于演示核对）::

    root/
      objects/<addr前2位>/<addr>          # 产物载荷（内容寻址）
      meta/<addr>.json                    # 产物元数据（键、放置位置）
      placed/<node>.json                  # 每个节点本地保存的地址清单

放置（placement）语义：

* FILE 产物在产生时即位于共享存储 ``shared``，任何节点可达；
* BINARY/PROBE 产物保存在执行它的节点本地；只有另一个架构需要借用
  （FILE 场景）或显式提升时才上传到 shared；
* 节点掉线时调用 :meth:`ArtifactStore.drop_node`，仅移除该节点上的
  放置记录；shared 上与其他节点上的产物不受影响。
  恢复构建时，只有放置表中彻底不可达的键会被重跑——这正是
  「节点掉线后只补做失去产物的步骤」。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from .cache import CacheKey, address_of

SHARED = "shared"


@dataclass(frozen=True)
class Artifact:
    addr: str
    key: CacheKey
    size: int


class ArtifactStore:
    def __init__(self, root: str):
        self.root = root
        self.objects = os.path.join(root, "objects")
        self.meta_dir = os.path.join(root, "meta")
        self.placed_dir = os.path.join(root, "placed")
        os.makedirs(self.objects, exist_ok=True)
        os.makedirs(self.meta_dir, exist_ok=True)
        os.makedirs(self.placed_dir, exist_ok=True)
        # addr -> set[placement]，启动时从磁盘恢复
        self._placements: dict[str, set[str]] = {}
        self._load()

    # ------------------------------------------------------------------ 持久化
    def _load(self) -> None:
        for fn in os.listdir(self.placed_dir):
            if not fn.endswith(".json"):
                continue
            node = fn[:-5]
            with open(os.path.join(self.placed_dir, fn), encoding="utf-8") as f:
                for addr in json.load(f):
                    self._placements.setdefault(addr, set()).add(node)

    def _persist_node(self, node: str, addrs: set[str]) -> None:
        path = os.path.join(self.placed_dir, f"{node}.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(sorted(addrs), f, indent=2)
        os.replace(tmp, path)

    # ------------------------------------------------------------------ 查询
    def lookup(self, key: CacheKey, reachable: set[str]) -> Optional[Artifact]:
        """键在给定可达节点集合（含 shared）上是否有可用产物。"""
        addr = address_of(key)
        places = self._placements.get(addr)
        if not places:
            return None
        if not places & reachable:
            return None
        meta_path = os.path.join(self.meta_dir, f"{addr}.json")
        if not os.path.exists(meta_path):
            return None
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        # 双保险：即使地址碰撞（理论上不会），键字段也必须完全一致
        if meta["key"] != key.to_text():
            raise RuntimeError(f"地址 {addr[:12]} 命中但键不一致，拒绝借用")
        return Artifact(addr, key, meta["size"])

    def addr_of(self, key: CacheKey) -> str:
        return address_of(key)

    def placements_of(self, key: CacheKey) -> set[str]:
        return set(self._placements.get(address_of(key), ()))

    # ------------------------------------------------------------------ 写入
    def put(self, key: CacheKey, payload: bytes, placement: str) -> Artifact:
        """写入产物并登记放置位置。同地址重复写入是幂等的（内容寻址）。"""
        addr = address_of(key)
        obj_dir = os.path.join(self.objects, addr[:2])
        os.makedirs(obj_dir, exist_ok=True)
        obj_path = os.path.join(obj_dir, addr)
        if not os.path.exists(obj_path):
            tmp = obj_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(payload)
            os.replace(tmp, obj_path)
        with open(os.path.join(self.meta_dir, f"{addr}.json"), "w", encoding="utf-8") as f:
            json.dump({"key": key.to_text(), "size": len(payload)}, f, indent=2)

        places = self._placements.setdefault(addr, set())
        places.add(placement)
        self._persist_node(placement, self._addrs_on(placement))
        return Artifact(addr, key, len(payload))

    def _addrs_on(self, node: str) -> set[str]:
        return {a for a, ps in self._placements.items() if node in ps}

    def promote_to_shared(self, key: CacheKey) -> None:
        """把节点本地产物提升到共享存储（跨节点借用前调用）。"""
        addr = address_of(key)
        if addr not in self._placements:
            raise KeyError(f"产物 {addr[:12]} 不存在，无法提升")
        places = self._placements[addr]
        places.add(SHARED)
        self._persist_node(SHARED, self._addrs_on(SHARED))

    # ------------------------------------------------------------------ 故障
    def drop_node(self, node: str) -> list[str]:
        """节点掉线：移除其全部放置，返回因此变得不可达的产物地址。

        仍在 shared 或其他节点上有副本的产物不算丢失。
        共享存储 ``shared`` 不允许通过该接口掉线（属于另一类事故）。
        """
        if node == SHARED:
            raise ValueError("共享存储掉线不属于节点故障范畴，拒绝静默处理")
        lost: list[str] = []
        for addr, places in list(self._placements.items()):
            if node not in places:
                continue
            places.discard(node)
            if not places:
                lost.append(addr)
                del self._placements[addr]
        path = os.path.join(self.placed_dir, f"{node}.json")
        if os.path.exists(path):
            os.remove(path)
        return lost

    def all_addrs(self) -> set[str]:
        return set(self._placements)
