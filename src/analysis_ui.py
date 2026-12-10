"""Зависимости таблиц и графиков, загружаемые после расчёта показателей."""
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
import pandas as pd
from src.bench_drf1278f import build_bench_model_tables, build_g6_comparison
from src.experiments import (
    compute_p2p_analysis, compute_sensitivity_ranking, p2p_result_tables, run_pfe_2_3_experiment,
)
from src.report_export import (
    MODEL_SHUNT_OHM, csv_bundle_bytes, csv_table_bytes, export_p2p_report_bundle,
    make_analysis_figure, model_scope_frame,
)
