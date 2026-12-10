"""Расчёт стендовых серий ESP32 DevKit V1 и DRF1278F."""

from copy import deepcopy
from itertools import product

import pandas as pd

from src.node import evaluate_node_energy_budget
from src.states import NodeState, PowerCircuit, resolve_band_plan


def _bench_profile(config: dict, bench: dict, power_dbm: int) -> dict:
    config = deepcopy(config)
    settings = bench["settings"]
    _, plan = resolve_band_plan(config, settings["band_plan"])
    plan["system"].update(bench["system"])
    plan["class_b"].update(bench["class_b"])
    plan["channel_adr"]["tx_power_dbm"] = power_dbm
    config["radio_modules"][settings["radio_module"]]["supply_voltage_v"] = bench["radio_voltage_v"]
    config["sensor"]["sleep_current_ma"] = 0
    return config


def build_g6_comparison(configs: dict, bench: dict, period_s: int) -> pd.DataFrame:
    """Рассчитать профили в условиях стенда и восстановить средний ток на VIN."""
    settings = bench["settings"]
    profiles = {
        name: _bench_profile(configs[name], bench, bench["tx_power_dbm"])
        for name in ("apriori", "calibrated")
    }

    rows = []
    for sample in sorted(bench["series"], key=lambda row: (row["sf"], row["sleep_mode"] != "light_sleep")):
        mode = sample["sleep_mode"]
        window_s = sample["window_s"]
        if period_s < window_s:
            raise ValueError("Период передачи должен вмещать активное окно стенда.")
        results = {
            name: evaluate_node_energy_budget(
                config, **settings, sf=sample["sf"], sleep_mode=mode, tx_period_s=period_s,
            )
            for name, config in profiles.items()
        }
        apriori, calibrated = results["apriori"], results["calibrated"]
        hold_ma = bench["sleep_current_vin_ma"][mode]
        charge_mc = sample["charge_vin_mc"]
        rows.append({
            "run": sample["run"],
            "sf": sample["sf"],
            "sleep_mode": mode,
            "period_s": period_s,
            "sleep_vin_ma": hold_ma,
            "window_vin_s": window_s,
            "window_charge_vin_mc": charge_mc,
            "reconstructed_avg_vin_ma": (charge_mc + hold_ma * (period_s - window_s)) / period_s,
            "avg_apriori_ma": apriori.i_avg_total_ma,
            "avg_calibrated_ma": calibrated.i_avg_total_ma,
            "sleep_apriori_ma": apriori.i_sleep_total_ua / 1000,
            "sleep_calibrated_ma": calibrated.i_sleep_total_ua / 1000,
            "reference_apriori_v": apriori.profile.voltage_v,
            "reference_calibrated_v": calibrated.profile.voltage_v,
        })
    return pd.DataFrame(rows)


def build_bench_model_tables(configs: dict, bench: dict) -> dict[str, pd.DataFrame]:
    """Модельные матрицы из стендовых сценариев Г1–Г6."""
    base_power = bench["tx_power_dbm"]
    configs_by_power = {
        power: _bench_profile(configs["apriori"], bench, power) for power in (base_power, 2)
    }
    scenarios = {
        "g1": [dict(sf=sf) for sf in range(7, 13)],
        "g2": [
            dict(sf=sf, sleep_mode=mode, tx_period_s=period)
            for period, sf, mode in product(bench["periods_s"], (7, 12), ("light_sleep", "deep_sleep"))
        ],
        "g3": [
            dict(sf=7, tx_period_s=period, device_class="A" if k is None else "B", ping_periodicity_k=k)
            for period, k in product((384, 60, 600, 3600), (None, 7, 4, 1))
        ],
        "g4": [
            dict(profile=profile, arm=arm, sf=sf, tx_power_dbm=power)
            for profile, profile_sf, profile_power in (("A01", 7, 2), ("A02", 9, 7), ("A03", 12, 7))
            for arm, sf, power in (("base", 12, base_power), ("profile", profile_sf, profile_power))
        ],
        "g5": [
            dict(sf=sf, cpu_freq_mhz=freq, wait_mode=mode)
            for sf, freq, mode in product((7, 12), (80, 160, 240), ("active", "light_sleep"))
        ],
    }
    settings = {**bench["settings"], "sleep_mode": "light_sleep", "tx_period_s": bench["periods_s"][0]}
    tables = {}
    for name, cases in scenarios.items():
        rows = []
        for case in cases:
            config = configs_by_power[case.get("tx_power_dbm", base_power)]
            overrides = {key: value for key, value in case.items() if key not in {"profile", "arm", "tx_power_dbm"}}
            params = settings | overrides
            result = evaluate_node_energy_budget(config, **params)
            info = result.class_b_info
            # Доля ожидания в транзакции. Штатный share_wait_windows_pct относится к полному циклу.
            q_wait = result.share_wait_windows_pct / 100 * result.i_avg_total_ma * result.tx_period_s
            rows.append({
                **case, **params,
                "tx_power_dbm": result.tx_power_dbm,
                "reference_voltage_v": result.profile.voltage_v,
                "toa_ms": result.profile.states[NodeState.TX][PowerCircuit.RADIO].duration_ms,
                "transaction_charge_mc": result.q_tx_rx_total_mc,
                "transaction_energy_mj": result.e_tx_rx_cycle_mj,
                "sleep_current_ua": result.i_sleep_total_ua,
                "mean_current_ma": result.i_avg_total_ma,
                "sleep_share_pct": result.share_sleep_pct,
                "lifetime_years": result.battery.lifetime_years,
                "class_b_addon_ma": result.delta_i_class_b_ma,
                "class_b_addon_share_pct": result.share_class_b_pct,
                "slots_per_beacon": info.slots_per_beacon if info else 0,
                "wait_charge_mc": q_wait,
                "wait_share_transaction_pct": q_wait / result.q_tx_rx_total_mc * 100,
            })
        tables[name] = pd.DataFrame(rows)
    tables["g6"] = pd.concat(
        [build_g6_comparison(configs, bench, period) for period in bench["periods_s"]], ignore_index=True,
    )
    return tables
