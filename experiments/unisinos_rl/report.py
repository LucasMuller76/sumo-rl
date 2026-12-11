"""Relatório: tabelas (CSV + LaTeX), figuras e relatorio.pdf (LaTeX via tectonic).

Se o tectonic falhar, CSVs, .tex e figuras continuam sendo gerados.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from .demand import MAIN_TEST_GROUPS, STRESS_TEST_GROUPS


GROUP_LABELS = {
    "0.8x": "demanda 0,8x",
    "1.0x": "demanda 1,0x",
    "1.2x": "demanda 1,2x",
    "eduardo": "arquivo do Eduardo (origens corrigidas)",
    "como_esta": "arquivo do Eduardo como está",
    "estresse_1.4x": "estresse 1,4x",
    "od_deslocada": "OD deslocada (σ = 0,5)",
}
GROUP_SHORT = {
    "0.8x": "0,8x",
    "1.0x": "1,0x",
    "1.2x": "1,2x",
    "eduardo": "Eduardo corrigido",
    "como_esta": "Eduardo como está",
    "estresse_1.4x": "estresse 1,4x",
    "od_deslocada": "OD deslocada",
}
BASELINE_ORDER = ["fixed_nominal", "fixed_opt", "actuated", "actuated_opt", "delay_based", "max_pressure", "lqf", "sotl", "random"]
SHORT_LABELS = {
    "fixed_nominal": "Fixo nominal",
    "fixed_opt": "Fixo otimizado",
    "actuated": "Atuado (Eduardo)",
    "actuated_opt": "Atuado otimizado",
    "delay_based": "Delay-based",
    "max_pressure": "Max-Pressure",
    "lqf": "LQF",
    "sotl": "SOTL",
    "random": "Aleatório",
    "rl_final": "RL final",
}
REFERENCE_LABELS = {
    "actuated": "atuado original",
    "max_pressure": "Max-Pressure",
    "lqf": "LQF",
    "fixed_opt": "tempo fixo otimizado",
    "actuated_opt": "atuado otimizado",
    "delay_based": "delay-based",
    "sotl": "SOTL",
}

# Métricas por seção: (chave no episódio, rótulo, formato)
TRAFFIC_METRICS = [
    ("mean_delay", "Atraso médio (s)", "{:.1f}"),
    ("median_delay", "Atraso mediano (s)", "{:.1f}"),
    ("p95_delay", "Atraso p95 (s)", "{:.0f}"),
    ("mean_travel_time", "Tempo de viagem (s)", "{:.1f}"),
    ("mean_wait", "Espera média (s)", "{:.1f}"),
    ("p95_wait", "Espera p95 (s)", "{:.0f}"),
    ("max_wait", "Espera máxima (s)", "{:.0f}"),
    ("mean_depart_delay", "Atraso de inserção (s)", "{:.1f}"),
    ("stops_per_vehicle", "Paradas por veículo", "{:.2f}"),
    ("n_demand", "Veículos na demanda", "{:.0f}"),
    ("throughput_per_h_by_3600", "Vazão até 3600 s (veíc.)", "{:.0f}"),
    ("backlog_at_3600", "Backlog em 3600 s (veíc.)", "{:.0f}"),
    ("queue_mean", "Fila média nas zonas (veíc.)", "{:.1f}"),
    ("queue_max", "Fila máxima nas zonas (veíc.)", "{:.0f}"),
    ("co2_g_per_vehicle", "CO2 por veículo (g)", "{:.0f}"),
    ("t_end", "Fim da simulação (s)", "{:.0f}"),
]
FINISHED_METRICS = [
    ("finished", "Veículos que terminaram", "{:.0f}"),
    ("finished_mean_time_loss", "timeLoss médio (s)", "{:.1f}"),
    ("finished_mean_depart_delay", "departDelay médio (s)", "{:.1f}"),
]
SIGNAL_METRICS = [
    ("switches_per_h_oeste", "Trocas por hora, oeste", "{:.0f}"),
    ("switches_per_h_leste", "Trocas por hora, leste", "{:.0f}"),
    ("green_frac_oeste_P0", "Fração de verde, oeste P0", "{:.2f}"),
    ("green_frac_oeste_P1", "Fração de verde, oeste P1", "{:.2f}"),
    ("green_frac_leste_P0", "Fração de verde, leste P0", "{:.2f}"),
    ("green_frac_leste_P1", "Fração de verde, leste P1", "{:.2f}"),
    ("green_frac_leste_P2", "Fração de verde, leste P2", "{:.2f}"),
    ("transition_frac_oeste", "Fração em transição, oeste", "{:.2f}"),
    ("transition_frac_leste", "Fração em transição, leste", "{:.2f}"),
]
SAFETY_METRICS = [
    ("undeparted", "Não inseridos (veíc.)", "{:.1f}"),
    ("unfinished", "Não finalizados (veíc.)", "{:.1f}"),
    ("teleports", "Teleportes", "{:.1f}"),
    ("collisions", "Colisões", "{:.1f}"),
    ("emergency_braking", "Frenagens de emergência", "{:.1f}"),
    ("emergency_stops", "Paradas de emergência", "{:.1f}"),
    ("hit_cap", "Bateu no teto de 5400 s (fração)", "{:.2f}"),
    ("gridlock", "Travou (fração)", "{:.2f}"),
    ("max_no_move_s", "Maior período sem movimento (s)", "{:.0f}"),
]
COST_LABELS = {
    "queue": "fila (veíc.)",
    "delay": "atraso (veíc. equivalentes)",
    "wait_sqrt": "Σ w^0,5",
    "wait": "Σ w (s)",
    "speed": "velocidade relativa",
    "pressure": "pressão",
}
COST_METRICS = [(f"cost_{k}_{t}", f"{lab}, {t}", "auto") for k, lab in COST_LABELS.items() for t in ("oeste", "leste")]
CI_METRICS = {"mean_delay", "p95_delay", "mean_travel_time", "mean_wait", "p95_wait", "queue_mean", "co2_g_per_vehicle"}


def metric_catalog(rows: Sequence[dict]) -> List[Tuple[str, List[Tuple[str, str, str]]]]:
    """Seções de métricas do relatório (as de aproximação vêm dos próprios episódios)."""
    approach = sorted({k for r in rows for k in r if k.startswith("approach_delay::")})
    sections = [
        ("Tráfego, sobre todos os veículos da demanda", TRAFFIC_METRICS),
        ("Só os veículos que terminaram (como a estatística do SUMO)", FINISHED_METRICS),
        ("Sinal", SIGNAL_METRICS),
        ("Segurança e validade do episódio", SAFETY_METRICS),
        ("Atraso na zona por veículo servido, por aproximação (s)", [(k, k.split("::", 1)[1], "auto") for k in approach]),
        ("Recompensas candidatas, média por segundo (velocidade e pressão: maior é melhor)", COST_METRICS),
    ]
    return [(title, metrics) for title, metrics in sections if metrics]


# ---------------------------------------------------------------------------
# utilidades
# ---------------------------------------------------------------------------
def _read(path: Path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def _tex(s) -> str:
    """Escapa texto comum para LaTeX (caractere a caractere)."""
    out = []
    for ch in str(s):
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "^":
            out.append(r"\^{}")
        elif ch == "~":
            out.append(r"\~{}")
        elif ch == "σ":
            out.append(r"$\sigma$")
        elif ch == "Σ":
            out.append(r"$\Sigma$")
        elif ch == "Δ":
            out.append(r"$\Delta$")
        else:
            out.append(ch)
    return "".join(out)


def _fmt(v, f="{:.1f}") -> str:
    """Formata um número ("auto": 0, 1 ou 2 casas conforme a magnitude; "--" para ausente)."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    if f == "auto":
        try:
            a = abs(float(v))
        except (TypeError, ValueError):
            return str(v)
        f = "{:.0f}" if a >= 100 else "{:.1f}" if a >= 10 else "{:.2f}"
    try:
        return f.format(v)
    except (ValueError, TypeError):
        return str(v)


def _fmt_value(v) -> str:
    """Valor de hiperparâmetro ou parâmetro legível (floats com 4 algarismos significativos)."""
    if isinstance(v, bool):
        return "sim" if v else "não"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_fmt_value(x)}" for k, x in v.items())
    return str(v)


def _num(v) -> float:
    if v is None:
        return float("nan")
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _nanmean(a) -> float:
    """Média dos valores finitos (nan, sem aviso, se não houver nenhum)."""
    a = np.asarray(a, dtype=float).ravel()
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def _seeds_txt(n: int) -> str:
    return f"{n} semente" if n == 1 else f"{n} sementes"


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _int(n: int) -> str:
    """Inteiro com espaço fino de milhar (LaTeX)."""
    return f"{int(n):,}".replace(",", "\\,")


def latex_table(path: Path, caption: str, header: Sequence[str], rows: Sequence[Sequence[str]], notes: str = "",
                align: Optional[str] = None, size: str = r"\footnotesize", landscape: bool = False,
                placement: str = "H", tabcolsep: Optional[str] = None, arraystretch: Optional[float] = None):
    """Tabela booktabs + threeparttable (mesmo estilo de outputs/4x4/rewards).

    Uma linha com uma só célula é escrita como está (útil para \\multicolumn de seção).
    """
    align = align or ("l" + "r" * (len(header) - 1))
    lines = []
    if landscape:
        lines.append(r"\begin{landscape}")
    lines += [f"\\begin{{table}}[{placement}]", r"\centering", size]
    if tabcolsep:
        lines.append(f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}")
    if arraystretch:
        lines.append(f"\\renewcommand{{\\arraystretch}}{{{arraystretch}}}")
    lines += [r"\begin{threeparttable}", f"\\caption{{{caption}}}",
              f"\\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines += [r"\begin{tablenotes}\footnotesize", f"\\item {notes}", r"\end{tablenotes}"]
    lines += [r"\end{threeparttable}", r"\end{table}"]
    if landscape:
        lines.append(r"\end{landscape}")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# agregação dos episódios
# ---------------------------------------------------------------------------
class Episodes:
    """Episódios de avaliação organizados por método e grupo de cenários."""

    def __init__(self, rows: List[dict]):
        self.rows = [r for r in rows if "error" not in r]
        self.rl_names = sorted({r["method"] for r in self.rows if r["method"].startswith("rl_final_s")})
        self.variants = sorted({r["method"] for r in self.rows if r["method"].startswith("var_")})
        present = {r["method"] for r in self.rows}
        self.baselines = [m for m in BASELINE_ORDER if m in present]
        self.labels = {r["method"]: r.get("method_label", r["method"]) for r in self.rows}

    def values(self, method: str, group: str, metric: str) -> Dict[str, float]:
        return {r["scenario"]: _num(r.get(metric)) for r in self.rows if r["method"] == method and r["group"] == group}

    def rl_matrix(self, group: str, metric: str, names: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, List[str]]:
        names = list(names or self.rl_names)
        per = [self.values(m, group, metric) for m in names]
        scen = sorted(set.intersection(*[set(p) for p in per])) if per else []
        return np.array([[p[s] for s in scen] for p in per]), scen

    def rl_per_episode(self, group: str, metric: str) -> Dict[str, float]:
        """RL final por episódio: média das sementes em cada cenário."""
        mat, scen = self.rl_matrix(group, metric)
        if mat.size == 0:
            return {}
        return {s: _nanmean(mat[:, j]) for j, s in enumerate(scen)}

    def summary(self, method: str, group: str, metric: str, with_ci: bool = True) -> Tuple[float, float, float]:
        """(estimativa, IC inferior, IC superior). RL: IQM das sementes; baselines: média dos episódios."""
        from .stats import bootstrap_ci, iqm, stratified_bootstrap_iqm

        nan3 = (float("nan"),) * 3
        if method == "rl_final":
            m, _ = self.rl_matrix(group, metric)
            if m.size == 0:
                return nan3
            per_seed = [_nanmean(row) for row in m]
            per_seed = [x for x in per_seed if math.isfinite(x)]
            if not per_seed:
                return nan3
            if not with_ci or not np.isfinite(m).all():
                return iqm(per_seed), float("nan"), float("nan")
            return stratified_bootstrap_iqm(m)
        v = np.array(list(self.values(method, group, metric).values()))
        v = v[np.isfinite(v)]
        if v.size == 0:
            return nan3
        if not with_ci:
            return float(v.mean()), float("nan"), float("nan")
        lo, hi = bootstrap_ci(v)
        return float(v.mean()), lo, hi

    def methods(self) -> List[str]:
        return self.baselines + (["rl_final"] if self.rl_names else [])

    def label(self, method: str) -> str:
        if method == "rl_final":
            return f"RL final (IQM, {_seeds_txt(len(self.rl_names))})"
        return self.labels.get(method, method)

    def short(self, method: str) -> str:
        return SHORT_LABELS.get(method, self.labels.get(method, method))


def ep_count(ep: Episodes, groups: Sequence[str]) -> int:
    """Episódios por cenário (o maior número entre os baselines nos grupos dados)."""
    return max((len(ep.values(m, g, "mean_delay")) for m in ep.baselines for g in groups), default=0)


# ---------------------------------------------------------------------------
# figuras
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _log_axis(axis):
    """Escala log com rótulos em números comuns (20, 50, 100, ...)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


PALETTE = ["#1f5f8b", "#c0392b", "#2e8b57", "#d68910", "#6c3483", "#117a65", "#7f8c8d", "#a04000", "#2c3e50", "#b03a2e"]


def fig_zones(path: Path):
    """Mapa das zonas de detecção (cada grupo numa cor) e das saídas."""
    import sumolib

    from .network import load_network

    plt = _plt()
    model = load_network()
    net = sumolib.net.readNet(str(C.NET_FILE))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for e in net.getEdges():
        xs, ys = zip(*e.getShape())
        ax.plot(xs, ys, color="#d0d3d4", lw=0.8, zorder=1)
    for g in model.groups:
        color = PALETTE[g.index % len(PALETTE)]
        for eid, start in model.zones[g.approach].items():
            edge = net.getEdge(eid)
            shape = edge.getShape()
            pts = _clip_shape(shape, start, edge.getLength())
            if len(pts) > 1:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, lw=2.4, alpha=0.75, zorder=2)
        ax.plot([], [], color=color, lw=2.4, label=g.label)
    for s in model.signals:
        x, y = net.getNode(s.node).getCoord()
        ax.scatter([x], [y], s=60, c="black", zorder=3, marker="s")
        ax.annotate(f"semáforo {s.label}", (x, y), xytext=(5, 8), textcoords="offset points", fontsize=8)
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="upper left", frameon=False, ncol=2)
    ax.set_title("Zonas de detecção de 200 m (classificação pela rota)")
    ax.set_xticks([])
    ax.set_yticks([])
    xs = [net.getNode(s.node).getCoord()[0] for s in model.signals]
    ys = [net.getNode(s.node).getCoord()[1] for s in model.signals]
    ax.set_xlim(min(xs) - 450, max(xs) + 450)
    ax.set_ylim(min(ys) - 350, max(ys) + 350)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _clip_shape(shape, start: float, length: float):
    """Pedaço da geometria a partir de `start` m (aproximação por comprimento acumulado)."""
    pts = [np.asarray(p, dtype=float) for p in shape]
    seg = [np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])]
    total = sum(seg) or 1.0
    target = start * total / max(length, 1e-6)
    acc = 0.0
    out = []
    for a, b, d in zip(pts[:-1], pts[1:], seg):
        if acc + d >= target:
            if not out:
                t = (target - acc) / d if d > 0 else 0.0
                out.append(a + t * (b - a))
            out.append(b)
        acc += d
    return [tuple(p) for p in out]


def _curve_iqm(histories: Sequence[Sequence[dict]]):
    from .stats import iqm

    if not histories:
        return None
    n = min(len(h) for h in histories)
    if n == 0:
        return None
    hours = np.array([histories[0][i]["hours"] for i in range(n)])
    mat = np.array([[h[i]["mean_delay"] for i in range(n)] for h in histories])
    mid = np.array([iqm(mat[:, i]) for i in range(n)])
    lo = np.nanpercentile(mat, 25, axis=0)
    hi = np.nanpercentile(mat, 75, axis=0)
    return hours, mid, lo, hi


def fig_learning(path: Path, curves: Dict[str, Sequence[Sequence[dict]]], refs: Dict[str, float], title: str):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, (name, hists) in enumerate(curves.items()):
        c = _curve_iqm(hists)
        if c is None:
            continue
        hours, mid, lo, hi = c
        color = PALETTE[i % len(PALETTE)]
        ax.plot(hours, mid, color=color, marker="o", ms=3, label=f"{name} (IQM de {len(hists)})")
        ax.fill_between(hours, lo, hi, color=color, alpha=0.15)
    for j, (name, val) in enumerate(refs.items()):
        if math.isfinite(val):
            ax.axhline(val, ls="--", lw=1, color=PALETTE[(j + 3) % len(PALETTE)], label=name)
    ax.set_xlabel("horas simuladas de treino")
    ax.set_ylabel("atraso médio na validação (s)")
    ax.set_title(title)
    ax.set_yscale("log")
    _log_axis(ax.yaxis)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_bars(path: Path, labels: Sequence[str], means: Sequence[float], points: Sequence[Sequence[float]], title: str, winner: Optional[str] = None):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(labels) + 2), 3.6))
    x = np.arange(len(labels))
    colors = [PALETTE[1] if lab == winner else PALETTE[0] for lab in labels]
    ax.bar(x, means, color=colors, alpha=0.8)
    for xi, pts in zip(x, points):
        ax.scatter([xi] * len(pts), pts, color="black", s=10, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("atraso médio na validação (s)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_box(path: Path, ep: Episodes, groups: Sequence[str]):
    """Boxplots horizontais do atraso por episódio, um painel por grupo de cenários."""
    plt = _plt()
    methods = ep.methods()
    ncols = 2 if len(groups) > 1 else 1
    nrows = int(math.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, (0.28 * len(methods) + 1.0) * nrows), squeeze=False)
    labels = [ep.short(m) for m in methods]
    for idx, grp in enumerate(groups):
        ax = axes[idx // ncols][idx % ncols]
        data = []
        for m in methods:
            if m == "rl_final":
                d = np.array(list(ep.rl_per_episode(grp, "mean_delay").values()))
            else:
                d = np.array(list(ep.values(m, grp, "mean_delay").values()))
            data.append(d[np.isfinite(d)] if d.size else d)
        ax.boxplot(data, vert=False, showfliers=True, widths=0.6, medianprops={"color": PALETTE[1]})
        ax.set_yticks(range(1, len(methods) + 1))
        ax.set_yticklabels(labels, fontsize=7)
        ax.invert_yaxis()
        if all(d.size == 0 or (d > 0).all() for d in data):
            ax.set_xscale("log")
            _log_axis(ax.xaxis)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", alpha=0.3)
        ax.set_title(GROUP_LABELS.get(grp, grp), fontsize=8)
    for k in range(len(groups), nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.supxlabel("atraso médio por veículo no episódio (s, escala log)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_queue(path: Path, series_dir: Path, methods: Sequence[str], labels: Dict[str, str]):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, m in enumerate(methods):
        s = _read(series_dir / f"{m}.json")
        if not s:
            continue
        q = np.asarray(s["queue"], dtype=float)
        k = 30
        smooth = np.convolve(q, np.ones(k) / k, mode="valid") if q.size > k else q
        ax.plot(np.arange(smooth.size) / 60.0, smooth, color=PALETTE[i % len(PALETTE)], lw=1.2, label=labels.get(m, m))
    ax.axvline(60, color="grey", ls=":", lw=1)
    ax.set_xlabel("tempo (min); a demanda termina aos 60 min")
    ax.set_ylabel("veículos parados nas zonas\n(média móvel de 30 s)")
    ax.set_title("Fila ao longo do tempo (1º cenário de teste 1,0x)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_phases(path: Path, series_dir: Path, methods: Sequence[str], labels: Dict[str, str], window=(1800, 2400)):
    plt = _plt()
    rows = [(m, k) for m in methods for k in range(2)]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.2))
    cmap = {-1: "#f4d03f", 0: "#1f5f8b", 1: "#2e8b57", 2: "#c0392b"}
    ylabels = []
    for y, (m, k) in enumerate(rows):
        s = _read(series_dir / f"{m}.json")
        ylabels.append(f"{labels.get(m, m)[:28]} - {'oeste' if k == 0 else 'leste'}")
        if not s:
            continue
        ph = np.asarray(s["phases"][k][window[0]:window[1]])
        start = 0
        for t in range(1, ph.size + 1):
            if t == ph.size or ph[t] != ph[start]:
                ax.barh(y, t - start, left=window[0] + start, color=cmap.get(int(ph[start]), "#999"), height=0.8)
                start = t
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.set_xlabel("tempo (s)")
    ax.set_title("Linha do tempo das fases (azul P0, verde P1, vermelho P2, amarelo transição)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_approach(path: Path, ep: Episodes, group: str, methods: Sequence[str]):
    plt = _plt()
    keys = sorted({k for r in ep.rows for k in r if k.startswith("approach_delay::")})
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.8 / max(1, len(methods))
    x = np.arange(len(keys))
    for i, m in enumerate(methods):
        vals = []
        for k in keys:
            if m == "rl_final":
                vals.append(ep.summary("rl_final", group, k, with_ci=False)[0])
            else:
                vals.append(_nanmean(list(ep.values(m, group, k).values())))
        ax.bar(x + i * width, vals, width=width, color=PALETTE[i % len(PALETTE)], label=ep.label(m))
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([k.split("::")[1] for k in keys], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("atraso na zona por veículo servido (s)")
    ax.set_title(f"Atraso por aproximação ({GROUP_LABELS.get(group, group)})")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_tuning(path: Path, trials_csv: Dict[str, Path], importance: Dict[str, dict]):
    from matplotlib.ticker import MaxNLocator

    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (algo, p) in enumerate(trials_csv.items()):
        if not p.exists():
            continue
        with open(p) as f:
            rows = list(csv.DictReader(f))
        xs = [int(r["number"]) for r in rows if r["value"] not in ("", "None")]
        ys = [float(r["value"]) for r in rows if r["value"] not in ("", "None")]
        if ys:
            axes[0].scatter(xs, ys, s=12, color=PALETTE[i], label=C.ALGO_LABELS.get(algo, algo))
            axes[0].step(xs, np.minimum.accumulate(ys), where="post", color=PALETTE[i], lw=1)
    axes[0].set_xlabel("trial")
    axes[0].set_ylabel("objetivo: atraso médio na validação (s)")
    axes[0].set_yscale("log")
    _log_axis(axes[0].yaxis)
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(fontsize=7, frameon=False)
    axes[0].set_title("Histórico do Optuna (pontos: trials; linha: melhor até ali)", fontsize=8)
    offset = 0
    for i, (algo, imp) in enumerate(importance.items()):
        if not imp:
            continue
        items = sorted(imp.items(), key=lambda kv: kv[1])[-8:]
        ys = np.arange(len(items)) + offset
        axes[1].barh(ys, [v for _, v in items], color=PALETTE[i])
        for y, (k, _) in zip(ys, items):
            axes[1].text(0, y, f" {C.ALGO_LABELS.get(algo, algo)}: {k}", va="center", fontsize=6)
        offset += len(items) + 1
    axes[1].set_yticks([])
    axes[1].set_title("Importância dos hiperparâmetros (fANOVA)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# relatório
# ---------------------------------------------------------------------------
def decision_table(path: Path, title: str, first: str, labels: Dict[str, str], tbl: List[dict]) -> None:
    """Tabela de uma decisão pela regra pré-registrada (triagens, algoritmo, arquitetura)."""
    lead = next((r["option"] for r in tbl if r.get("leader")), None)
    if lead is None:  # decisões gravadas antes da marcação "leader"
        lead = min(tbl, key=lambda r: r["mean_delay"])["option"]
    body = []
    for r in tbl:
        name = _tex(labels.get(r["option"], r["option"]))
        if r.get("winner"):
            name = r"\textbf{" + name + "}"
        if r["option"] == lead:
            diff, ci, tie = "--", "--", "referência"
        else:
            diff = _fmt(r["diff"], "{:+.1f}")
            ci = f"[{_fmt(r['ci_low'], '{:+.1f}')}, {_fmt(r['ci_high'], '{:+.1f}')}]"
            tie = "sim" if r["tie"] else "não"
        body.append([name, _fmt(r["mean_delay"]), _fmt(r.get("p95_wait")), diff, ci, tie])
    reason = next((r["reason"] for r in tbl if r.get("winner")), "")
    latex_table(
        path, title, [first, "Atraso (s)", "p95 espera (s)", "Dif. (s)", "IC 95\\%", "Empate"], body,
        align=r">{\raggedright\arraybackslash}p{6.0cm}rrrrl", tabcolsep="4pt",
        notes=(f"Em negrito, a escolhida. Critério: {_tex(reason)}. "
               "Dif.: diferença pareada de atraso para a opção de menor atraso (referência), com IC 95\\% por bootstrap "
               "hierárquico (sementes e episódios). Empate: diferença abaixo de 2\\% ou IC contendo 0."),
    )


def build_report(ctx) -> Path:
    from .pipeline import write_csv
    from .stats import compare_paired, holm

    out = ctx.stage_dir("report")
    figs = out / "figures"
    tabs = out / "tables"
    for d in (figs, tabs):  # tudo é refeito: nada de arquivo velho de uma versão anterior do relatório
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
    base = ctx.out
    prep = base / "prepare"
    rows = [json.loads(x) for x in (base / "evaluate" / "episodes.jsonl").read_text().splitlines()]
    ep = Episodes(rows)
    methods = ep.methods()
    groups = [g for g in MAIN_TEST_GROUPS + STRESS_TEST_GROUPS if any(r["group"] == g for r in ep.rows)]
    catalog = metric_catalog(ep.rows)

    # ---------------- todas as métricas × todos os métodos × todos os cenários
    summary_rows = []
    for g in groups:
        for m in methods:
            row = {"group": g, "method": m, "label": ep.label(m)}
            for _, metrics in catalog:
                for key, _, _ in metrics:
                    mean, lo, hi = ep.summary(m, g, key, with_ci=key in CI_METRICS)
                    row[key] = mean
                    if key in CI_METRICS:
                        row[f"{key}_ci_low"] = lo
                        row[f"{key}_ci_high"] = hi
            summary_rows.append(row)
    write_csv(tabs / "summary_all.csv", summary_rows)
    by_gm = {(r["group"], r["method"]): r for r in summary_rows}
    tex_metric_tables = []
    ncol = 1 + len(methods)
    for g in groups:
        header = ["Métrica"] + [r"\rotatebox{90}{" + _tex(ep.short(m)) + "}" for m in methods]
        body = []
        for title, metrics in catalog:
            body.append([f"\\addlinespace[3pt]\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{_tex(title)}}}}}"])
            for key, label, f in metrics:
                body.append([_tex(label)] + [_fmt(by_gm[(g, m)].get(key), f) for m in methods])
        name = f"metricas_{g}.tex"
        latex_table(
            tabs / name,
            f"Todas as métricas: {_tex(GROUP_LABELS.get(g, g))}",
            header,
            body,
            notes=(f"Baselines: média dos episódios. RL final: IQM das sementes ({_seeds_txt(len(ep.rl_names))}), "
                   "cada uma com a média dos seus episódios. Atraso = timeLoss + departDelay sobre todos os veículos."),
            size=r"\scriptsize",
            placement="H",
            tabcolsep="3.5pt",
            arraystretch=0.9,
        )
        tex_metric_tables.append(name)

    # ---------------- tabela principal: atraso por cenário (com IC), em duas tabelas (principais e robustez)
    for fname, title, sel, extra in (
        ("atraso_por_cenario.tex", "Atraso médio por veículo (s) nos cenários principais de teste, com IC 95\\%", MAIN_TEST_GROUPS,
         " Eduardo corrigido = arquivo de rotas do Eduardo com as origens curtas corrigidas; como está = sem correção."),
        ("atraso_robustez.tex", "Atraso médio por veículo (s) nos cenários de robustez, com IC 95\\%", STRESS_TEST_GROUPS,
         " Estresse = 1,4x a demanda nominal; OD deslocada = pesos das rotas com $\\sigma = 0{,}5$."),
    ):
        gs = [g for g in groups if g in sel]
        if not gs:
            continue
        body = []
        for m in methods:
            cells = [_tex(ep.short(m))]
            for g in gs:
                r = by_gm[(g, m)]
                cells.append(f"{_fmt(r['mean_delay'])} [{_fmt(r['mean_delay_ci_low'], '{:.0f}')}, {_fmt(r['mean_delay_ci_high'], '{:.0f}')}]")
            body.append(cells)
        latex_table(
            tabs / fname,
            title,
            ["Método"] + [_tex(GROUP_SHORT.get(g, g)) for g in gs],
            body,
            notes=(f"Baselines: média de {_plural(ep_count(ep, gs), 'episódio', 'episódios')} por cenário e IC por bootstrap. "
                   f"RL final: IQM de {_seeds_txt(len(ep.rl_names))} com IC por bootstrap estratificado." + extra),
            size=r"\scriptsize",
            tabcolsep="4pt",
        )

    # ---------------- comparações pareadas RL × baselines
    comp_rows = []
    if ep.rl_names:
        for g in groups:
            rl_ep = ep.rl_per_episode(g, "mean_delay")
            if not rl_ep:
                continue
            stats_g = []
            for b in ep.baselines:
                bv = ep.values(b, g, "mean_delay")
                common = [s for s in rl_ep if s in bv and math.isfinite(rl_ep[s]) and math.isfinite(bv[s])]
                if len(common) < 2:
                    continue
                st = compare_paired([rl_ep[s] for s in common], [bv[s] for s in common])
                stats_g.append({"group": g, "baseline": b, "n": len(common), **st})
            adj = holm([s["p_wilcoxon"] for s in stats_g]) if stats_g else []
            for s, a in zip(stats_g, adj):
                s["p_holm"] = a
            comp_rows += stats_g
    write_csv(tabs / "comparacoes.csv", comp_rows)
    if comp_rows:
        body = [
            [_tex(GROUP_LABELS.get(r["group"], r["group"])), _tex(ep.label(r["baseline"])), str(r["n"]), _fmt(r["gain_pct"], "{:+.1f}"),
             _fmt(r["win_rate"], "{:.2f}"), _fmt(r["prob_improvement"], "{:.2f}"), _fmt(r["p_holm"], "{:.3g}")]
            for r in comp_rows
        ]
        latex_table(
            tabs / "comparacoes.tex",
            "RL final × cada baseline nos mesmos episódios",
            ["Cenário", "Baseline", "n", r"Ganho (\%)", "Vitórias", "P(melhoria)", "p (Wilcoxon, Holm)"],
            body,
            notes="Ganho positivo = RL com menor atraso. RL por episódio = média das sementes. Holm dentro de cada cenário.",
            size=r"\scriptsize",
        )

    # ---------------- variantes de RL (triagem e ablação) nos cenários principais de escala
    var_rows = []
    scales = [f"{x:.1f}x" for x in C.TEST_SCALES]
    by_label: Dict[str, List[str]] = {}
    for v in ep.variants:
        by_label.setdefault(ep.labels.get(v, v), []).append(v)
    for label, names in by_label.items():
        row = {"variant": label, "seeds": len(names)}
        for g in scales:
            vals = [x for n in names for x in ep.values(n, g, "mean_delay").values()]
            row[g] = _nanmean(vals)
            row[f"{g}_episodes"] = len(vals)
        var_rows.append(row)
    # referências nos mesmos cenários das variantes
    var_scen = {g: sorted({s for n in ep.variants for s in ep.values(n, g, "mean_delay")}) for g in scales}
    ref_rows = []
    for m in ["actuated"] + (["rl_final"] if ep.rl_names else []):
        row = {"variant": ep.label(m), "seeds": len(ep.rl_names) if m == "rl_final" else 1}
        for g in scales:
            vals = ep.rl_per_episode(g, "mean_delay") if m == "rl_final" else ep.values(m, g, "mean_delay")
            row[g] = _nanmean([vals[s] for s in var_scen[g] if s in vals])
            row[f"{g}_episodes"] = len([s for s in var_scen[g] if s in vals])
        ref_rows.append(row)
    write_csv(tabs / "variantes.csv", var_rows + ref_rows)
    if var_rows:
        body = [[_tex(r["variant"]), str(r["seeds"])] + [_fmt(r[g]) for g in scales] for r in var_rows]
        body.append([r"\midrule " + _tex(ref_rows[0]["variant"]), str(ref_rows[0]["seeds"])] + [_fmt(ref_rows[0][g]) for g in scales])
        for r in ref_rows[1:]:
            body.append([_tex(r["variant"]), str(r["seeds"])] + [_fmt(r[g]) for g in scales])
        n_eps = max((r[f"{g}_episodes"] for r in var_rows for g in scales), default=0)
        latex_table(
            tabs / "variantes.tex",
            "Variantes de RL (triagem e ablação) no teste: atraso médio (s)",
            ["Variante", "Sementes"] + [_tex(GROUP_LABELS.get(g, g)) for g in scales],
            body,
            notes=(f"Até {_plural(n_eps, 'episódio', 'episódios')} por escala (os primeiros do banco de teste), média sobre sementes e episódios. "
                   "As referências usam os mesmos episódios."),
            size=r"\scriptsize",
        )

    # ---------------- decisões
    scr = _read(base / "screen" / "decisions.json") or {}
    tun = _read(base / "tune" / "decisions.json") or {}
    abl = _read(base / "ablate" / "decisions.json") or {}
    for key, title, first, labels, tbl in (
        ("obs_table", "Triagem da observação (validação)", "Observação", C.OBS_LABELS, scr.get("obs_table")),
        ("reward_table", "Triagem da recompensa (validação)", "Recompensa", C.REWARD_LABELS, scr.get("reward_table")),
        ("algoritmo", "Algoritmos após revalidação com sementes novas", "Algoritmo", C.ALGO_LABELS, tun.get("table")),
        ("arquitetura", "Ablação de arquitetura (validação)", "Arquitetura", C.ARCH_LABELS, abl.get("table")),
    ):
        if tbl:
            decision_table(tabs / f"decisao_{key}.tex", title, first, labels, tbl)
    final_cfg = (_read(base / "train" / "summary.json") or {}).get("config", {})
    if final_cfg:
        body = [[_tex(k), _tex(_fmt_value(v))] for k, v in final_cfg.get("hp", {}).items()]
        latex_table(tabs / "hiperparametros.tex", f"Hiperparâmetros finais ({_tex(C.ALGO_LABELS.get(final_cfg['algo'], final_cfg['algo']))})",
                    ["Hiperparâmetro", "Valor"], body, align="ll")
    baselines_tuned = _read(prep / "baselines.json") or {}
    if baselines_tuned:
        from .network import load_network

        tls_label = {s.id: s.label for s in load_network().signals}
        body = []
        for name, b in baselines_tuned.items():
            params = dict(b["best_params"])
            if name == "fixed_opt":
                params = {"ciclo": params["cycle"], "defasagem": params["offset"],
                          **{f"divisão {tls_label.get(k, k)}": v for k, v in params["splits"].items()}}
            body.append([_tex(ep.short(name)), _fmt(b["start_value"]), _fmt(b["best_value"]), _tex(_fmt_value(params))])
        latex_table(tabs / "baselines_ajustados.tex", "Baselines ajustados na validação (Optuna)",
                    ["Baseline", "Inicial (s)", "Ajustado (s)", "Parâmetros"],
                    body, align=r"lrr>{\raggedright\arraybackslash}p{8.2cm}", size=r"\scriptsize",
                    notes="Inicial = parâmetros padrão (trial 0); ajustado = melhor trial. Atraso médio na validação.")
    val_refs = _read(prep / "val_references.json") or {}
    if val_refs:
        body = [[_tex(ep.short(k)), _fmt(v["mean_delay"]), _fmt(v.get("p95_wait"), "{:.0f}")] for k, v in val_refs.items()]
        for name, b in baselines_tuned.items():
            body.append([_tex(ep.short(name)) + " (ajustado)", _fmt(b["best_value"]), "--"])
        latex_table(tabs / "referencias_validacao.tex", "Baselines na validação (referência para as curvas de aprendizado)",
                    ["Método", "Atraso (s)", "Espera p95 (s)"], body)
    cap = []
    if (prep / "capacity.csv").exists():
        with open(prep / "capacity.csv") as f:
            cap = list(csv.DictReader(f))
        body = [[r["scale"], _fmt(_num(r["mean_delay"])), _fmt(_num(r["finished_mean_time_loss"])), r["hit_cap"], r["gridlock"], r["episodes"]] for r in cap]
        latex_table(tabs / "capacidade.tex", "Varredura de capacidade com o atuado do Eduardo",
                    ["Escala", "Atraso (s)", "timeLoss dos que terminaram (s)", "Bateu no teto", "Travou", "Episódios"], body)
    origins = _read(prep / "origins.json") or {}
    if origins.get("moves"):
        body = [[_tex(m["de"]), _tex(m["para"]), str(m["veiculos"])] for m in origins["moves"]]
        latex_table(tabs / "origens.tex", f"Correção de origens curtas (< {origins['threshold_m']:.0f} m): {origins['vehicles_short_origin']} de {origins['vehicles_total']} veículos",
                    ["Origem original", "Nova origem", "Veículos/h"], body, align="llr")

    # ---------------- figuras
    try:
        fig_zones(figs / "zonas.png")
    except Exception as exc:  # pragma: no cover
        print(f"figura de zonas falhou: {exc}")
    refs = {}
    for name in ("actuated", "max_pressure"):
        if name in val_refs:
            refs[f"{REFERENCE_LABELS[name]} (validação)"] = val_refs[name]["mean_delay"]
    for name in ("fixed_opt", "actuated_opt", "delay_based", "sotl"):
        if name in baselines_tuned:
            refs[f"{REFERENCE_LABELS[name]} (validação)"] = baselines_tuned[name]["best_value"]
    train_sum = _read(base / "train" / "summary.json")
    if train_sum:
        fig_learning(figs / "curva_final.png", {"RL final": [r["history"] for r in train_sum["runs"]]}, refs, "Treino final: atraso na validação")
    sh = _read(base / "screen" / "histories.json")
    if sh:
        fig_learning(figs / "curva_triagem.png", {C.screen_label(*k.split("__")): v for k, v in sh.items()}, {}, "Triagem (PPO padrão)")
        runs_csv = base / "screen" / "screen_runs.csv"
        if runs_csv.exists():
            with open(runs_csv) as f:
                srows = list(csv.DictReader(f))
            labels = [C.screen_label(r["obs"], r["reward"]) for r in srows]
            means = [float(r["val_mean_delay"]) for r in srows]
            points = [[float(v) for v in r["seed_means"].split(";")] if r.get("seed_means") else [m] for r, m in zip(srows, means)]
            win = C.screen_label(scr.get("obs"), scr.get("reward"))
            fig_bars(figs / "triagem.png", labels, means, points, "Triagem de observação e recompensa", winner=win)
    ah = _read(base / "ablate" / "histories.json")
    if ah:
        fig_learning(figs / "curva_arquiteturas.png", {C.ARCH_LABELS.get(k, k): v for k, v in ah.items()}, {}, "Ablação de arquitetura")
    fig_tuning(
        figs / "optuna.png",
        {a: base / "tune" / f"{a}_trials.csv" for a in C.ALGORITHMS},
        {a: _read(base / "tune" / f"{a}_importance.json") or {} for a in C.ALGORITHMS},
    )
    fig_box(figs / "boxplots_principais.png", ep, [g for g in groups if g in MAIN_TEST_GROUPS])
    if any(g in groups for g in STRESS_TEST_GROUPS):
        fig_box(figs / "boxplots_estresse.png", ep, [g for g in groups if g in STRESS_TEST_GROUPS])
    series_dir = base / "evaluate" / "series"
    best_base = None
    if "1.0x" in groups:
        cand = [(m, by_gm[("1.0x", m)]["mean_delay"]) for m in ep.baselines]
        best_base = min(cand, key=lambda x: x[1] if math.isfinite(x[1]) else 1e18)[0] if cand else None
    show = [m for m in dict.fromkeys(["actuated", best_base, "max_pressure"] + ep.rl_names[:1]) if m]
    fig_queue(figs / "fila_tempo.png", series_dir, show, ep.labels)
    fig_phases(figs / "fases.png", series_dir, [m for m in dict.fromkeys(["actuated"] + ep.rl_names[:1]) if m], ep.labels)
    if "1.0x" in groups:
        fig_approach(figs / "atraso_aproximacao.png", ep, "1.0x", [m for m in dict.fromkeys(["actuated", best_base] + (["rl_final"] if ep.rl_names else [])) if m])

    # ---------------- LaTeX
    tex = _latex_document(ctx, ep, groups, by_gm, comp_rows, final_cfg, tex_metric_tables)
    (out / "relatorio.tex").write_text(tex)
    pdf = _compile(out)
    print(f"relatório: {pdf or 'PDF não gerado (veja relatorio.tex e tectonic_erro.log)'}")
    return out


def _compile(out: Path) -> Optional[Path]:
    exe = shutil.which("tectonic") or ("/opt/homebrew/bin/tectonic" if Path("/opt/homebrew/bin/tectonic").exists() else None)
    if not exe:
        return None
    try:
        proc = subprocess.run([exe, "--keep-logs", "relatorio.tex"], cwd=out, capture_output=True, text=True, timeout=600)
    except Exception:
        return None
    if proc.returncode != 0:
        (out / "tectonic_erro.log").write_text(proc.stdout[-20000:] + proc.stderr[-20000:])
        return None
    log_file = out / "relatorio.log"
    errors = [ln for ln in log_file.read_text(errors="replace").splitlines() if ln.startswith("!")] if log_file.exists() else []
    if errors:
        (out / "tectonic_erro.log").write_text("\n".join(errors) + "\n")
        print(f"aviso: o LaTeX registrou {len(errors)} erro(s) (veja tectonic_erro.log); o PDF pode estar incompleto")
    return out / "relatorio.pdf"


def _figure(path: str, caption: str, width: float) -> str:
    """Figura no fluxo do texto ([H]), limitada a 80% da altura da página."""
    return (r"\begin{figure}[H]\centering\includegraphics[width=" + f"{width}" + r"\linewidth,height=0.8\textheight,keepaspectratio]{"
            + path + r"}\caption{" + caption + r"}\end{figure}")


def _summary_paragraph(ep: Episodes, groups, by_gm, comp_rows) -> List[str]:
    """Parágrafo de resumo (demanda nominal e comparação com o atuado e o melhor baseline)."""
    if not ep.rl_names or "1.0x" not in groups:
        return ["O RL final não foi avaliado na demanda nominal (1,0x)."]
    rl = by_gm[("1.0x", "rl_final")]
    base = [by_gm[("1.0x", m)] for m in ep.baselines]
    best = min(base, key=lambda x: x["mean_delay"] if math.isfinite(x["mean_delay"]) else 1e18)
    act = by_gm.get(("1.0x", "actuated"))
    text = (
        "Na demanda nominal (1,0x), o RL final teve atraso médio de "
        f"{_fmt(rl['mean_delay'])} s (IQM de {_seeds_txt(len(ep.rl_names))}, IC 95\\% "
        f"[{_fmt(rl['mean_delay_ci_low'])}, {_fmt(rl['mean_delay_ci_high'])}]). "
        f"O melhor baseline foi {_tex(ep.label(best['method']))}, com {_fmt(best['mean_delay'])} s"
    )
    if act and best["method"] != "actuated":
        text += f"; o atuado original do Eduardo teve {_fmt(act['mean_delay'])} s."
    else:
        text += "."
    comps = {r["baseline"]: r for r in comp_rows if r["group"] == "1.0x"}
    for m in dict.fromkeys(["actuated", best["method"]]):
        r = comps.get(m)
        if r:
            text += (
                f" Contra {_tex(ep.label(m))}: ganho de {_fmt(r['gain_pct'], '{:+.1f}')}\\%, "
                f"vitória em {_fmt(100 * r['win_rate'], '{:.0f}')}\\% dos {r['n']} episódios, "
                f"P(melhoria) = {_fmt(r['prob_improvement'], '{:.2f}')}, p (Wilcoxon, Holm) = {_fmt(r['p_holm'], '{:.3g}')}."
            )
    return [text]


def _latex_document(ctx, ep: Episodes, groups, by_gm, comp_rows, final_cfg, metric_tables) -> str:
    b = ctx.budget
    prep = ctx.out / "prepare"
    tables = ctx.out / "report" / "tables"
    net = _read(prep / "network.json") or {}
    origins = _read(prep / "origins.json") or {}
    proto = _read(ctx.out / "protocol.json") or {}
    versions = proto.get("versions", {})
    figs = lambda name: f"figures/{name}"  # noqa: E731
    exists = lambda name: (ctx.out / "report" / "figures" / name).exists()  # noqa: E731
    lines = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[brazil]{babel}",
        r"\usepackage{fontspec}",
        r"\usepackage[margin=2.2cm]{geometry}",
        r"\usepackage{booktabs,threeparttable,graphicx,pdflscape,longtable,float,amsmath,array}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\title{Controle semafórico por aprendizado por reforço na Av.\ Unisinos\\\large Relatório gerado pelo pipeline (orçamento \texttt{" + _tex(b.name) + r"})}",
        r"\author{\texttt{experiments/train\_unisinos\_rl.py}}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\section{Resumo}",
    ]
    lines += _summary_paragraph(ep, groups, by_gm, comp_rows)
    lines += [
        "",
        "Configuração escolhida pelo protocolo pré-registrado: "
        f"observação \\emph{{{_tex(C.OBS_LABELS.get(final_cfg.get('obs', ''), final_cfg.get('obs', '')))}}}, "
        f"recompensa \\emph{{{_tex(C.REWARD_LABELS.get(final_cfg.get('reward', ''), final_cfg.get('reward', '')))}}}, "
        f"algoritmo \\emph{{{_tex(C.ALGO_LABELS.get(final_cfg.get('algo', ''), final_cfg.get('algo', '')))}}} e "
        f"arquitetura \\emph{{{_tex(C.ARCH_LABELS.get(final_cfg.get('architecture', ''), final_cfg.get('architecture', '')))}}}.",
        "",
        r"\textbf{Métrica principal:} " + _tex(C.PROTOCOL.primary_metric_definition) + ".",
        "",
        r"\textbf{Regra de seleção (pré-registrada):} " + _tex(C.PROTOCOL.selection_rule) + ".",
        "",
        r"\textbf{Orçamento:} "
        f"triagem {_seeds_txt(b.screen_seeds)} × {_int(b.screen_steps)} passos; "
        f"ajuste com {b.tune_trials} trials por algoritmo (até {_int(b.tune_max_steps)} passos) e revalidação do top-{b.tune_top_k} "
        f"com {_seeds_txt(b.tune_reval_seeds)}; ablação com {_seeds_txt(b.ablate_seeds)} × {_int(b.ablate_steps)} passos; "
        f"treino final com {_seeds_txt(b.train_seeds)} × {_int(b.train_steps)} passos; teste com {_plural(b.test_episodes, 'episódio', 'episódios')} por cenário. "
        r"Um passo é uma decisão de um semáforo (5 s); 1 milhão de passos $\approx$ 694 horas simuladas.",
        r"\section{Rede e ajustes}",
        f"Rede do repositório \\texttt{{networks}} (sha256 do .net.xml: \\texttt{{{_tex(net.get('sha256', '')[:16])}}}\\dots). "
        "Os arquivos do Eduardo não são alterados; os ajustes são feitos por código (METODOLOGIA.md, tabela de ajustes). "
        f"Correção de origens: {origins.get('vehicles_short_origin', '--')} dos {origins.get('vehicles_total', '--')} veículos nasciam em arestas com menos de 15 m.",
    ]
    if exists("zonas.png"):
        lines += [_figure(figs("zonas.png"), "Zonas de detecção por grupo de movimento.", 0.95)]
    for t in ("origens.tex", "capacidade.tex", "baselines_ajustados.tex", "referencias_validacao.tex"):
        if (tables / t).exists():
            lines.append(r"\input{tables/" + t + "}")
    lines.append(r"\section{Triagem, ajuste e ablação}")
    for t in ("decisao_obs_table.tex", "decisao_reward_table.tex", "decisao_algoritmo.tex", "decisao_arquitetura.tex", "hiperparametros.tex"):
        if (tables / t).exists():
            lines.append(r"\input{tables/" + t + "}")
    for name, cap_text in (
        ("triagem.png", "Triagem de observação e recompensa (PPO padrão): barra = média, ponto = uma semente; "
                        "em vermelho, a combinação escolhida."),
        ("curva_triagem.png", "Curvas de aprendizado da triagem."),
        ("optuna.png", "Histórico do Optuna e importância dos hiperparâmetros."),
        ("curva_arquiteturas.png", "Ablação de arquitetura."),
        ("curva_final.png", "Treino final: atraso na validação ao longo do treino (IQM e intervalo interquartil das sementes; "
                            "linhas tracejadas: baselines nos mesmos cenários de validação)."),
    ):
        if exists(name):
            lines += [_figure(figs(name), cap_text, 0.9)]
    lines.append(r"\section{Resultados no teste}")
    lines.append("Todos os métodos rodam nos mesmos episódios de teste (sementes 20\\,000+i), usados só nesta etapa.")
    for t in ("atraso_por_cenario.tex", "atraso_robustez.tex", "comparacoes.tex", "variantes.tex"):
        if (tables / t).exists():
            lines.append(r"\input{tables/" + t + "}")
    for name, cap_text in (
        ("boxplots_principais.png", "Atraso por episódio nos cenários principais."),
        ("boxplots_estresse.png", "Atraso por episódio nos cenários de robustez."),
        ("fila_tempo.png", "Fila ao longo do tempo."),
        ("fases.png", "Linha do tempo das fases."),
        ("atraso_aproximacao.png", "Atraso por aproximação."),
    ):
        if exists(name):
            lines += [_figure(figs(name), cap_text, 0.95)]
    lines += [
        r"\clearpage",
        r"\section{Todas as métricas}",
        "Nas páginas seguintes há uma tabela por cenário de teste, com todas as métricas medidas e todos os métodos. "
        "Baselines: média dos episódios; RL final: IQM das sementes. Intervalos de confiança das métricas principais: "
        "\\texttt{tables/summary\\_all.csv}; valores de cada episódio: \\texttt{evaluate/episodes.csv}.",
        "",
        r"\paragraph{Métodos.} \emph{Fixo nominal}: o plano do Eduardo como programa estático. "
        r"\emph{Fixo otimizado}: ciclo, divisão dos verdes e defasagem ajustados na validação. "
        r"\emph{Atuado (Eduardo)}: o programa atuado original, como está. "
        r"\emph{Atuado otimizado}: o atuado do SUMO com detectores próprios a montante, ajustado na validação. "
        r"\emph{Delay-based}: o controlador por perda de tempo do SUMO, ajustado. "
        r"\emph{Max-Pressure}, \emph{LQF} (fila mais longa primeiro) e \emph{SOTL}: usam as zonas de detecção e a mesma "
        r"temporização do RL (amarelo 3 s, limpeza 1 s, verde mínimo 10 s, verde máximo 60 s com chamada conflitante). "
        r"\emph{Aleatório}: piso. \emph{RL final}: a política escolhida pelo protocolo, com o melhor checkpoint de cada semente.",
        "",
        r"\paragraph{Definições.}",
        r"\begin{itemize}",
        r"\item \emph{Atraso} = timeLoss + departDelay de cada veículo da demanda, inclusive os que não entraram na rede "
        r"ou não terminaram a viagem; a simulação continua depois dos 3600 s de demanda até a rede esvaziar (teto de 5400 s).",
        r"\item \emph{Espera} = tempo parado (waitingTime) + departDelay. \emph{Paradas} = número de paradas por veículo.",
        r"\item \emph{Vazão até 3600 s} = veículos que chegaram ao destino até o fim da demanda; "
        r"\emph{backlog em 3600 s} = veículos na rede ou esperando para entrar nesse instante.",
        r"\item \emph{Fila} = veículos parados nas zonas de detecção, mais os que aguardam inserção nelas, a cada segundo.",
        r"\item \emph{Só os que terminaram}: as mesmas contas da estatística do próprio SUMO, que ignora quem não entrou "
        r"ou não terminou (por isso parece melhor do que é quando há travamento).",
        r"\item \emph{Fração de verde} e \emph{fração em transição}: tempo em cada fase verde e em amarelo/limpeza, "
        r"lidos do estado das luzes a cada segundo (P0, P1, P2 como no METODOLOGIA.md).",
        r"\item \emph{Bateu no teto}: a rede não esvaziou até 5400 s. \emph{Travou}: 300 s seguidos sem nenhum movimento nas zonas "
        r"(teleporte desligado, como na rede do Eduardo).",
        r"\item \emph{Atraso na zona por aproximação}: soma de $1 - v/v_{\text{lim}}$ a cada segundo em que o veículo está na zona "
        r"(ou aguardando inserção nela), dividida pelos veículos servidos. Separa as aproximações, o que o tripinfo não faz.",
        r"\item \emph{Recompensas candidatas}: a média por segundo de cada custo da triagem de recompensas, por semáforo. "
        r"Mostra o que cada recompensa “acha” de cada controlador.",
        r"\end{itemize}",
    ]
    for t in metric_tables:
        lines.append(r"\input{tables/" + t + "}")
    lines.append(r"\section{Reprodutibilidade}")
    lines.append(r"\begin{itemize}")
    lines.append(r"\item comando: \texttt{.venv/bin/python experiments/train\_unisinos\_rl.py all --budget " + _tex(b.name) + "}")
    lines.append(r"\item protocolo pré-registrado: \texttt{protocol.json}; configuração de cada treino: \texttt{run\_config.json}")
    for name, sha in (net.get("files") or {}).items():
        lines.append(r"\item sha256 de \texttt{" + _tex(name) + r"}: \texttt{" + _tex(sha[:16]) + r"}\dots")
    for k, v in versions.items():
        if k != "SUMO_HOME":  # caminho local: fica só no protocol.json
            lines.append(r"\item " + _tex(k) + ": \\texttt{" + _tex(v) + "}")
    lines.append(r"\end{itemize}")
    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"
