import csv
import json
import math
import os
import random
from dataclasses import asdict
from typing import Dict, List, Tuple

from config import SimulationConfig
from sim_can import CANSimulator
from sim_ping_pong import LookupRecord, PingPongSimulator, SimResult


def make_sim(algo: str, cfg: SimulationConfig, seed: int):
    if algo.upper() == "CAN":
        return CANSimulator(num_nodes=cfg.num_nodes, seed=seed)
    return PingPongSimulator(num_nodes=cfg.num_nodes, mean_degree=8, seed=seed)


def compute_recovery_time(
    series: List[Tuple[float, float]],
    event_time: float,
    baseline_sr: float,
    tol: float = 0.03,
) -> float:
    """Время от момента массового отказа до возврата Success Rate к уровню (baseline_sr - tol)."""
    target_sr = max(0.0, baseline_sr - tol)
    for t, sr in series:
        if t >= event_time and sr >= target_sr:
            return round(max(0.0, t - event_time), 4)
    return round(max(0.0, series[-1][0] - event_time), 4) if series else 0.0


def run_single_scenario(
    algo: str,
    experiment: str,
    cfg: SimulationConfig,
    seed_offset: int = 0,
) -> SimResult:
    rng = random.Random(cfg.seed + seed_offset)
    sim = make_sim(algo, cfg, seed=cfg.seed + seed_offset)

    res = SimResult(algorithm=algo, experiment=experiment)
    total_time = 600.0  # 10 минут модельного времени
    dt_step = total_time / cfg.num_requests

    # Ожидаемое число уходов в секунду при среднем времени жизни mean_lifetime_sec
    # и целевой доле отказов failure_rate (например, 7% по варианту)
    churn_rate_per_sec = (cfg.num_nodes * cfg.failure_rate) / max(1.0, cfg.mean_lifetime_sec)
    churn_accum = 0.0
    maint_accum = 0.0
    mass_failure_done = False
    mass_failure_time = total_time * 0.5

    # Окна для временных рядов (50 интервалов по времени моделирования)
    num_bins = 50
    bin_width = total_time / num_bins
    current_bin = 0
    bin_records: List[LookupRecord] = []
    bin_maint_vals: List[float] = []
    bin_state_vals: List[float] = []

    pre_mass_sr_samples: List[float] = []

    for req_idx in range(cfg.num_requests):
        t = req_idx * dt_step

        # Сценарий 2 и 3: фоновая динамика (уходы и присоединения узлов)
        if experiment in ("exp2_churn", "exp3_mass_failure"):
            churn_accum += churn_rate_per_sec * dt_step
            departures = int(churn_accum)
            if departures > 0:
                churn_accum -= departures
                sim.fail_nodes(departures)
                sim.rejoin_nodes(departures)

        # Сценарий 3: массовый отказ ~10% узлов в середине моделирования
        if experiment == "exp3_mass_failure" and (not mass_failure_done) and t >= mass_failure_time:
            mass_failure_done = True
            mass_count = max(1, int(round(cfg.num_nodes * cfg.mass_failure_rate)))
            sim.fail_nodes(mass_count)
            # Часть узлов начинает возвращаться/перестраивать топологию постепенно
            sim.rejoin_nodes(max(1, mass_count // 2))

        # Фоновое обслуживание таблиц маршрутизации
        maint_accum += dt_step
        if maint_accum >= cfg.maintenance_interval_sec:
            m_rate = sim.maintenance_step(maint_accum)
            bin_maint_vals.append(m_rate)
            bin_state_vals.append(sim.avg_state_size())
            maint_accum = 0.0

        # Выполнение поискового запроса lookup
        rec = sim.lookup(
            t=t,
            req_id=req_idx,
            timeout_sec=cfg.request_timeout_sec,
            hop_latency=0.015,
        )
        res.records.append(rec)
        bin_records.append(rec)

        # Закрытие временного окна
        while t >= (current_bin + 1) * bin_width and current_bin < num_bins - 1:
            t_mid = (current_bin + 0.5) * bin_width
            sr = (sum(1 for r in bin_records if r.success) / len(bin_records) * 100.0) if bin_records else 100.0
            st = (sum(bin_state_vals) / len(bin_state_vals)) if bin_state_vals else sim.avg_state_size()
            mt = (sum(bin_maint_vals) / len(bin_maint_vals)) if bin_maint_vals else 0.0

            res.success_rate_over_time.append((t_mid, sr))
            res.state_sizes_over_time.append((t_mid, st))
            res.maintenance_msgs_per_node_per_sec.append((t_mid, mt))

            if experiment == "exp3_mass_failure" and t_mid < mass_failure_time:
                pre_mass_sr_samples.append(sr)

            current_bin += 1
            bin_records = []
            bin_maint_vals = []
            bin_state_vals = []

    # Дозапись последнего окна
    if bin_records:
        t_mid = (current_bin + 0.5) * bin_width
        sr = sum(1 for r in bin_records if r.success) / len(bin_records) * 100.0
        st = (sum(bin_state_vals) / len(bin_state_vals)) if bin_state_vals else sim.avg_state_size()
        mt = (sum(bin_maint_vals) / len(bin_maint_vals)) if bin_maint_vals else 0.0
        res.success_rate_over_time.append((t_mid, sr))
        res.state_sizes_over_time.append((t_mid, st))
        res.maintenance_msgs_per_node_per_sec.append((t_mid, mt))

    if experiment in ("exp2_churn", "exp3_mass_failure"):
        base_sr = (
            sum(pre_mass_sr_samples) / len(pre_mass_sr_samples)
            if pre_mass_sr_samples
            else (res.success_rate_over_time[0][1] if res.success_rate_over_time else 100.0)
        )
        res.recovery_time = compute_recovery_time(
            res.success_rate_over_time,
            event_time=mass_failure_time if experiment == "exp3_mass_failure" else 0.0,
            baseline_sr=base_sr,
            tol=3.0,
        )

    return res


def summarize_result(res: SimResult) -> Dict:
    succ = [r for r in res.records if r.success]
    hops_succ = [r.hops for r in succ]
    lat_succ = [r.latency for r in succ]
    msg_succ = [r.messages for r in succ]

    def mean_std(vals: List[float]) -> Tuple[float, float]:
        if not vals:
            return 0.0, 0.0
        m = sum(vals) / len(vals)
        var = sum((x - m) ** 2 for x in vals) / len(vals)
        return m, math.sqrt(var)

    h_mean, h_std = mean_std(hops_succ)
    l_mean, l_std = mean_std(lat_succ)
    m_mean, m_std = mean_std(msg_succ)

    state_vals = [v for _, v in res.state_sizes_over_time]
    s_mean, s_std = mean_std(state_vals)

    maint_vals = [v for _, v in res.maintenance_msgs_per_node_per_sec]
    mt_mean, mt_std = mean_std(maint_vals)

    success_rate = (len(succ) / len(res.records) * 100.0) if res.records else 0.0

    return {
        "algorithm": res.algorithm,
        "experiment": res.experiment,
        "total_requests": len(res.records),
        "successful_requests": len(succ),
        "success_rate_pct": round(success_rate, 3),
        "hop_mean": round(h_mean, 4),
        "hop_std": round(h_std, 4),
        "latency_mean_sec": round(l_mean, 5),
        "latency_std_sec": round(l_std, 5),
        "state_size_mean": round(s_mean, 4),
        "state_size_std": round(s_std, 4),
        "messages_per_lookup_mean": round(m_mean, 4),
        "messages_per_lookup_std": round(m_std, 4),
        "maintenance_per_node_sec_mean": round(mt_mean, 4),
        "maintenance_per_node_sec_std": round(mt_std, 4),
        "recovery_time_sec": res.recovery_time,
    }


def save_outputs(all_results: List[SimResult], out_dir: str = "results") -> None:
    os.makedirs(out_dir, exist_ok=True)
    summary_rows = [summarize_result(r) for r in all_results]

    summary_csv = os.path.join(out_dir, "summary_metrics.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    timeseries_payload = {}
    hop_distributions = {}
    for r in all_results:
        key = f"{r.algorithm}__{r.experiment}"
        timeseries_payload[key] = {
            "success_rate_over_time": r.success_rate_over_time,
            "state_sizes_over_time": r.state_sizes_over_time,
            "maintenance_msgs_per_node_per_sec": r.maintenance_msgs_per_node_per_sec,
            "recovery_time_sec": r.recovery_time,
        }
        succ_hops = [rec.hops for rec in r.records if rec.success]
        hop_distributions[key] = succ_hops

    with open(os.path.join(out_dir, "timeseries.json"), "w", encoding="utf-8") as f:
        json.dump(timeseries_payload, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "hop_distributions.json"), "w", encoding="utf-8") as f:
        json.dump(hop_distributions, f, ensure_ascii=False)

    print(f"\nSaved results to '{out_dir}/':")
    for row in summary_rows:
        print(
            f"  [{row['algorithm']:9s} | {row['experiment']:17s}] "
            f"SR={row['success_rate_pct']:6.2f}% | "
            f"Hops={row['hop_mean']:6.2f}±{row['hop_std']:5.2f} | "
            f"Lat={row['latency_mean_sec']:6.4f}s | "
            f"State={row['state_size_mean']:5.2f} | "
            f"Msgs={row['messages_per_lookup_mean']:6.2f} | "
            f"Maint={row['maintenance_per_node_sec_mean']:6.2f} | "
            f"Rec={str(row['recovery_time_sec'])}s"
        )


def main() -> None:
    cfg = SimulationConfig()
    scenarios = ["exp1_stable", "exp2_churn", "exp3_mass_failure"]
    algos = [cfg.algorithm, cfg.baseline_algorithm]

    all_results: List[SimResult] = []
    for idx, exp in enumerate(scenarios):
        for a_idx, algo in enumerate(algos):
            print(f"Running {algo} on {exp} ({cfg.num_nodes} nodes, {cfg.num_requests} requests)...")
            res = run_single_scenario(algo=algo, experiment=exp, cfg=cfg, seed_offset=idx * 100 + a_idx * 10)
            all_results.append(res)

    save_outputs(all_results, out_dir="results")


if __name__ == "__main__":
    main()