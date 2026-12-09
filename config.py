from dataclasses import dataclass


@dataclass
class SimulationConfig:
    variant_id: int = 32
    student_name: str = "Иванова Дарья"
    algorithm: str = "CAN"
    baseline_algorithm: str = "ping_pong"
    num_nodes: int = 1400
    failure_rate: float = 0.07
    mass_failure_rate: float = 0.10
    num_requests: int = 19100
    dimensions: int = 2
    mean_lifetime_sec: float = 420.0
    request_timeout_sec: float = 5.0
    maintenance_interval_sec: float = 5.0
    seed: int = 42


if __name__ == "__main__":
    cfg = SimulationConfig()
    print(
        f"Variant #{cfg.variant_id} ({cfg.student_name}): "
        f"algo={cfg.algorithm} vs {cfg.baseline_algorithm}, "
        f"nodes={cfg.num_nodes}, failure_rate={cfg.failure_rate:.0%}, "
        f"requests={cfg.num_requests}"
    )