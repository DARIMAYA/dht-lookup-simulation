import csv
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def load_summary(path: str = "results/summary_metrics.csv") -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_bar_comparison(
    rows: List[Dict[str, str]],
    metric_key: str,
    ylabel: str,
    title: str,
    out_path: str,
    std_key: str = "",
) -> None:
    experiments = ["exp1_stable", "exp2_churn", "exp3_mass_failure"]
    exp_labels = ["Эксп. 1\n(Стабильная)", "Эксп. 2\n(Churn 7%)", "Эксп. 3\n(Масс. отказ)"]
    algos = ["CAN", "ping_pong"]

    x = np.arange(len(experiments))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for idx, algo in enumerate(algos):
        vals = []
        errs = []
        for exp in experiments:
            row = next(r for r in rows if r["algorithm"] == algo and r["experiment"] == exp)
            raw = row.get(metric_key, "0")
            vals.append(float(raw) if raw not in ("", "None", None) else 0.0)
            if std_key:
                s_raw = row.get(std_key, "0")
                errs.append(float(s_raw) if s_raw not in ("", "None", None) else 0.0)

        offset = (-width / 2) if idx == 0 else (width / 2)
        ax.bar(
            x + offset,
            vals,
            width,
            yerr=errs if std_key else None,
            capsize=4,
            label=algo,
        )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(exp_labels)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_hop_boxplots(hop_dists: Dict[str, List[int]], out_path: str) -> None:
    scenarios = [
        ("exp1_stable", "Эксп. 1: Стабильная"),
        ("exp2_churn", "Эксп. 2: Churn 7%"),
        ("exp3_mass_failure", "Эксп. 3: Масс. отказ"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=False)

    for ax, (exp, label) in zip(axes, scenarios):
        can_data = hop_dists.get(f"CAN__{exp}", [0])
        pp_data = hop_dists.get(f"ping_pong__{exp}", [0])
        ax.boxplot([can_data, pp_data], tick_labels=["CAN", "ping_pong"], showfliers=False)
        ax.set_title(label)
        ax.set_ylabel("Число хопов (успешные)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Распределение числа хопов (Hop Count) при успешном поиске", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_timeseries(ts_data: Dict, series_key: str, ylabel: str, title: str, out_path: str) -> None:
    scenarios = [
        ("exp1_stable", "Эксп. 1: Стабильная"),
        ("exp2_churn", "Эксп. 2: Churn 7%"),
        ("exp3_mass_failure", "Эксп. 3: Масс. отказ"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    for ax, (exp, label) in zip(axes, scenarios):
        for algo in ["CAN", "ping_pong"]:
            pts = ts_data.get(f"{algo}__{exp}", {}).get(series_key, [])
            if pts:
                t_vals = [p[0] for p in pts]
                y_vals = [p[1] for p in pts]
                ax.plot(t_vals, y_vals, label=algo, linewidth=1.6)
        if exp == "exp3_mass_failure":
            ax.axvline(300.0, color="red", linestyle=":", linewidth=1.2, label="Масс. отказ (300s)")
        ax.set_title(label)
        ax.set_xlabel("Время моделирования, с")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    plt.suptitle(title, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = "results/plots"
    os.makedirs(out_dir, exist_ok=True)

    rows = load_summary("results/summary_metrics.csv")
    ts_data = load_json("results/timeseries.json")
    hop_dists = load_json("results/hop_distributions.json")

    plot_bar_comparison(
        rows,
        metric_key="hop_mean",
        std_key="hop_std",
        ylabel="Среднее число хопов",
        title="Среднее количество хопов (Hop Count)",
        out_path=os.path.join(out_dir, "01_hop_count_bar.png"),
    )
    plot_hop_boxplots(hop_dists, os.path.join(out_dir, "02_hop_count_boxplot.png"))

    plot_bar_comparison(
        rows,
        metric_key="latency_mean_sec",
        std_key="latency_std_sec",
        ylabel="Задержка, с",
        title="Средняя задержка поиска (Lookup Latency)",
        out_path=os.path.join(out_dir, "03_lookup_latency_bar.png"),
    )
    plot_bar_comparison(
        rows,
        metric_key="state_size_mean",
        std_key="state_size_std",
        ylabel="Число записей на узел",
        title="Размер таблицы маршрутизации (State Size)",
        out_path=os.path.join(out_dir, "04_state_size_bar.png"),
    )
    plot_bar_comparison(
        rows,
        metric_key="messages_per_lookup_mean",
        std_key="messages_per_lookup_std",
        ylabel="Сообщений на поиск",
        title="Трафик на поиск (Messages per Lookup)",
        out_path=os.path.join(out_dir, "05_messages_per_lookup_bar.png"),
    )
    plot_bar_comparison(
        rows,
        metric_key="success_rate_pct",
        ylabel="Доля успешных поисков, %",
        title="Доля успешных поисков (Success Rate)",
        out_path=os.path.join(out_dir, "06_success_rate_bar.png"),
    )
    plot_bar_comparison(
        rows,
        metric_key="maintenance_per_node_sec_mean",
        std_key="maintenance_per_node_sec_std",
        ylabel="Служебных сообщ. / (узел·с)",
        title="Стоимость поддержки (Maintenance Overhead)",
        out_path=os.path.join(out_dir, "07_maintenance_overhead_bar.png"),
    )
    plot_bar_comparison(
        rows,
        metric_key="recovery_time_sec",
        ylabel="Время восстановления, с",
        title="Время восстановления (Recovery Time)",
        out_path=os.path.join(out_dir, "08_recovery_time_bar.png"),
    )

    plot_timeseries(
        ts_data,
        series_key="success_rate_over_time",
        ylabel="Success Rate, %",
        title="Динамика доли успешных поисков во времени",
        out_path=os.path.join(out_dir, "09_ts_success_rate.png"),
    )
    plot_timeseries(
        ts_data,
        series_key="state_sizes_over_time",
        ylabel="State Size (записей)",
        title="Динамика размера таблицы маршрутизации во времени",
        out_path=os.path.join(out_dir, "10_ts_state_size.png"),
    )
    plot_timeseries(
        ts_data,
        series_key="maintenance_msgs_per_node_per_sec",
        ylabel="Сообщ. / (узел·с)",
        title="Динамика стоимости поддержки во времени",
        out_path=os.path.join(out_dir, "11_ts_maintenance.png"),
    )

    print(f"Plots saved to '{out_dir}/'")


if __name__ == "__main__":
    main()