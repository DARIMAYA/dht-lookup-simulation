import random
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple


@dataclass
class LookupRecord:
    req_id: int
    time: float
    success: bool
    hops: int
    latency: float
    messages: int
    failed_reason: Optional[str] = None


@dataclass
class SimResult:
    algorithm: str
    experiment: str
    records: List[LookupRecord] = field(default_factory=list)
    state_sizes_over_time: List[Tuple[float, float]] = field(default_factory=list)
    success_rate_over_time: List[Tuple[float, float]] = field(default_factory=list)
    maintenance_msgs_per_node_per_sec: List[Tuple[float, float]] = field(default_factory=list)
    recovery_time: Optional[float] = None


class PingPongSimulator:
    """Базовый алгоритм маршрутизации по графу соседства (ping-pong)."""

    def __init__(self, num_nodes: int, mean_degree: int = 8, seed: int = 42):
        self.num_nodes = num_nodes
        self.mean_degree = mean_degree
        self.rng = random.Random(seed)
        self.alive: List[bool] = [True] * num_nodes
        self.neighbors: List[Set[int]] = [set() for _ in range(num_nodes)]
        self._build_graph()

    def _build_graph(self) -> None:
        for i in range(self.num_nodes):
            nxt = (i + 1) % self.num_nodes
            prv = (i - 1) % self.num_nodes
            self.neighbors[i].add(nxt)
            self.neighbors[nxt].add(i)
            self.neighbors[i].add(prv)
            self.neighbors[prv].add(i)

        target_edges = (self.num_nodes * self.mean_degree) // 2
        current_edges = sum(len(s) for s in self.neighbors) // 2
        while current_edges < target_edges:
            u = self.rng.randrange(self.num_nodes)
            v = self.rng.randrange(self.num_nodes)
            if u != v and v not in self.neighbors[u]:
                self.neighbors[u].add(v)
                self.neighbors[v].add(u)
                current_edges += 1

    def active_nodes(self) -> List[int]:
        return [i for i, is_alive in enumerate(self.alive) if is_alive]

    def avg_state_size(self) -> float:
        act = self.active_nodes()
        if not act:
            return 0.0
        return sum(len(self.neighbors[u]) for u in act) / len(act)

    def fail_nodes(self, count: int) -> List[int]:
        act = self.active_nodes()
        if not act or count <= 0:
            return []
        victims = self.rng.sample(act, min(count, len(act)))
        for u in victims:
            self.alive[u] = False
        return victims

    def rejoin_nodes(self, count: int) -> List[int]:
        dead = [i for i, is_alive in enumerate(self.alive) if not is_alive]
        if not dead or count <= 0:
            return []
        rejoined = self.rng.sample(dead, min(count, len(dead)))
        for u in rejoined:
            self.alive[u] = True
            live_candidates = [x for x in self.active_nodes() if x != u]
            if live_candidates:
                k = min(self.mean_degree, len(live_candidates))
                new_nbrs = set(self.rng.sample(live_candidates, k))
                for old_n in list(self.neighbors[u]):
                    self.neighbors[old_n].discard(u)
                self.neighbors[u].clear()
                for n in new_nbrs:
                    self.neighbors[u].add(n)
                    self.neighbors[n].add(u)
        return rejoined

    def maintenance_step(self, dt: float) -> float:
        act = self.active_nodes()
        if not act or dt <= 0:
            return 0.0
        total_msgs = 0
        for u in act:
            dead_nbrs = [n for n in self.neighbors[u] if not self.alive[n]]
            live_nbrs = [n for n in self.neighbors[u] if self.alive[n]]
            total_msgs += 2 * len(live_nbrs) + len(dead_nbrs)
            for n in dead_nbrs:
                self.neighbors[u].discard(n)
                self.neighbors[n].discard(u)
        return total_msgs / (len(act) * dt)

    def lookup(
        self,
        t: float,
        req_id: int,
        timeout_sec: float = 5.0,
        hop_latency: float = 0.015,
    ) -> LookupRecord:
        act = self.active_nodes()
        if len(act) < 2:
            return LookupRecord(req_id, t, False, 0, timeout_sec, 0, "no_active_nodes")

        src, target = self.rng.sample(act, 2)
        curr = src
        prev: Optional[int] = None
        hops = 0
        messages = 0
        max_hops = max(10, int(timeout_sec / hop_latency))

        if curr == target:
            return LookupRecord(req_id, t, True, 0, 0.0, 1)

        while hops < max_hops:
            if not self.alive[curr]:
                latency = min(timeout_sec, hops * hop_latency + 0.02)
                return LookupRecord(req_id, t, False, hops, latency, messages, "node_died")

            live_nbrs = [n for n in self.neighbors[curr] if self.alive[n]]
            if not live_nbrs:
                latency = min(timeout_sec, hops * hop_latency + 0.02)
                return LookupRecord(req_id, t, False, hops, latency, messages, "dead_end")

            if target in live_nbrs:
                hops += 1
                messages += 2
                latency = hops * hop_latency
                if latency <= timeout_sec:
                    return LookupRecord(req_id, t, True, hops, latency, messages)
                return LookupRecord(req_id, t, False, hops, timeout_sec, messages, "timeout")

            candidates = [n for n in live_nbrs if n != prev] or live_nbrs
            nxt = self.rng.choice(candidates)
            hops += 1
            messages += 1
            prev = curr
            curr = nxt

            if hops * hop_latency > timeout_sec:
                return LookupRecord(req_id, t, False, hops, timeout_sec, messages, "timeout")

        return LookupRecord(req_id, t, False, hops, timeout_sec, messages, "max_hops")