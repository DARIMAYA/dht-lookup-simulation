import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from sim_ping_pong import LookupRecord


@dataclass
class Zone:
    """Прямоугольная зона на 2D-торе [0, 1) x [0, 1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def contains(self, x: float, y: float) -> bool:
        return (self.x0 <= x < self.x1) and (self.y0 <= y < self.y1)

    def center(self) -> Tuple[float, float]:
        return ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)

    def torus_dist_to_point(self, px: float, py: float) -> float:
        cx = min(max(px, self.x0), self.x1)
        cy = min(max(py, self.y0), self.y1)
        dx = min(abs(cx - px), 1.0 - abs(cx - px))
        dy = min(abs(cy - py), 1.0 - abs(cy - py))
        return math.hypot(dx, dy)

    def is_neighbor(self, other: "Zone", eps: float = 1e-9) -> bool:
        touch_x = (
            abs(self.x1 - other.x0) < eps
            or abs(other.x1 - self.x0) < eps
            or (abs(self.x1 - 1.0) < eps and abs(other.x0) < eps)
            or (abs(other.x1 - 1.0) < eps and abs(self.x0) < eps)
        )
        overlap_y = min(self.y1, other.y1) - max(self.y0, other.y0) > eps

        touch_y = (
            abs(self.y1 - other.y0) < eps
            or abs(other.y1 - self.y0) < eps
            or (abs(self.y1 - 1.0) < eps and abs(other.y0) < eps)
            or (abs(other.y1 - 1.0) < eps and abs(self.y0) < eps)
        )
        overlap_x = min(self.x1, other.x1) - max(self.x0, other.x0) > eps

        return (touch_x and overlap_y) or (touch_y and overlap_x)

    def split(self) -> Tuple["Zone", "Zone"]:
        if (self.x1 - self.x0) >= (self.y1 - self.y0):
            mid = (self.x0 + self.x1) * 0.5
            return Zone(self.x0, self.y0, mid, self.y1), Zone(mid, self.y0, self.x1, self.y1)
        mid = (self.y0 + self.y1) * 0.5
        return Zone(self.x0, self.y0, self.x1, mid), Zone(self.x0, mid, self.x1, self.y1)


class CANSimulator:
    """Симулятор алгоритма CAN на 2D-торе [0, 1)^2."""

    def __init__(self, num_nodes: int, seed: int = 42):
        self.target_nodes = num_nodes
        self.rng = random.Random(seed)
        self.zones: Dict[int, Zone] = {}
        self.neighbors: Dict[int, List[int]] = {}
        self._next_node_id = 0

        first_id = self._alloc_id()
        self.zones[first_id] = Zone(0.0, 0.0, 1.0, 1.0)
        self.neighbors[first_id] = []

        for _ in range(num_nodes - 1):
            self.join_node()

    def _alloc_id(self) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        return nid

    def rebuild_neighbors(self) -> None:
        ids = list(self.zones.keys())
        nbrs: Dict[int, List[int]] = {nid: [] for nid in ids}
        for i, u in enumerate(ids):
            zu = self.zones[u]
            for v in ids[i + 1 :]:
                if zu.is_neighbor(self.zones[v]):
                    nbrs[u].append(v)
                    nbrs[v].append(u)
        self.neighbors = nbrs

    def active_nodes(self) -> List[int]:
        return list(self.zones.keys())

    def avg_state_size(self) -> float:
        if not self.neighbors:
            return 0.0
        return sum(len(v) for v in self.neighbors.values()) / len(self.neighbors)

    def _find_owner(self, x: float, y: float) -> Optional[int]:
        for nid, z in self.zones.items():
            if z.contains(x, y):
                return nid
        return None

    def join_node(self) -> int:
        new_id = self._alloc_id()
        if not self.zones:
            self.zones[new_id] = Zone(0.0, 0.0, 1.0, 1.0)
            self.neighbors[new_id] = []
            return new_id

        px = self.rng.random()
        py = self.rng.random()
        host_id = self._find_owner(px, py)
        if host_id is None:
            host_id = self.rng.choice(list(self.zones.keys()))

        z_old, z_new = self.zones[host_id].split()
        self.zones[host_id] = z_old
        self.zones[new_id] = z_new
        self.rebuild_neighbors()
        return new_id

    def fail_nodes(self, count: int) -> List[int]:
        act = self.active_nodes()
        if not act or count <= 0:
            return []
        victims = self.rng.sample(act, min(count, len(act)))
        for vid in victims:
            dead_zone = self.zones.pop(vid, None)
            self.neighbors.pop(vid, None)
            if dead_zone is None or not self.zones:
                continue
            cx, cy = dead_zone.center()
            best_nid = min(
                self.zones.keys(),
                key=lambda nid: (self.zones[nid].torus_dist_to_point(cx, cy), self.zones[nid].area()),
            )
            cur = self.zones[best_nid]
            self.zones[best_nid] = Zone(
                min(cur.x0, dead_zone.x0),
                min(cur.y0, dead_zone.y0),
                max(cur.x1, dead_zone.x1),
                max(cur.y1, dead_zone.y1),
            )
        self.rebuild_neighbors()
        return victims

    def rejoin_nodes(self, count: int) -> List[int]:
        joined = []
        for _ in range(count):
            joined.append(self.join_node())
        return joined

    def maintenance_step(self, dt: float) -> float:
        act = self.active_nodes()
        if not act or dt <= 0:
            return 0.0
        total_msgs = 0
        for u in act:
            total_msgs += len(self.neighbors.get(u, ()))
        return total_msgs / (len(act) * dt)

    def lookup(
        self,
        t: float,
        req_id: int,
        timeout_sec: float = 5.0,
        hop_latency: float = 0.015,
    ) -> LookupRecord:
        act = self.active_nodes()
        if not act:
            return LookupRecord(req_id, t, False, 0, timeout_sec, 0, "no_active_nodes")

        curr = self.rng.choice(act)
        tx = self.rng.random()
        ty = self.rng.random()
        hops = 0
        messages = 0
        visited = {curr}
        max_hops = max(20, int(timeout_sec / hop_latency))

        if self.zones[curr].contains(tx, ty):
            return LookupRecord(req_id, t, True, 0, 0.0, 1)

        while hops < max_hops:
            z_curr = self.zones.get(curr)
            if z_curr is None:
                return LookupRecord(
                    req_id, t, False, hops, min(timeout_sec, hops * hop_latency + 0.02), messages, "zone_lost"
                )

            best_dist = z_curr.torus_dist_to_point(tx, ty)
            best_next = None
            for nb in self.neighbors.get(curr, ()):
                if nb in visited or nb not in self.zones:
                    continue
                d = self.zones[nb].torus_dist_to_point(tx, ty)
                if d < best_dist:
                    best_dist = d
                    best_next = nb

            if best_next is None:
                if best_dist < 0.05:
                    hops += 1
                    messages += 2
                    latency = hops * hop_latency
                    if latency <= timeout_sec:
                        return LookupRecord(req_id, t, True, hops, latency, messages)
                return LookupRecord(
                    req_id, t, False, hops, min(timeout_sec, hops * hop_latency + 0.03), messages, "route_dead_end"
                )

            hops += 1
            messages += 1
            visited.add(best_next)
            curr = best_next

            if self.zones[curr].contains(tx, ty):
                messages += 1
                latency = hops * hop_latency
                if latency <= timeout_sec:
                    return LookupRecord(req_id, t, True, hops, latency, messages)
                return LookupRecord(req_id, t, False, hops, timeout_sec, messages, "timeout")

            if hops * hop_latency > timeout_sec:
                return LookupRecord(req_id, t, False, hops, timeout_sec, messages, "timeout")

        return LookupRecord(req_id, t, False, hops, timeout_sec, messages, "max_hops")