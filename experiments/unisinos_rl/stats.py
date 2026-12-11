"""Estatística (Agarwal et al. 2021) e a regra de seleção pré-registrada.

- IQM (média interquartil) das sementes de RL com IC 95% por bootstrap estratificado;
- média com IC 95% por bootstrap para os baselines;
- comparação pareada (mesmos episódios): Wilcoxon com correção de Holm, taxa de
  vitória, probabilidade de melhoria e % de ganho;
- regra de seleção: menor atraso; empate se diferença < 2% ou IC 95% pareado contém 0;
  no empate, menor p95 da espera; persistindo, a opção mais simples (ou, para
  algoritmos, a de menor dispersão entre sementes).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C


def iqm(x: Sequence[float]) -> float:
    """Média interquartil (descarta 25% de cada ponta; com n < 4 vira a média)."""
    a = np.sort(np.asarray(x, dtype=float))
    n = a.size
    if n == 0:
        return float("nan")
    if n < 4:
        return float(a.mean())
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(a[lo:hi].mean())


def bootstrap_ci(
    x: Sequence[float], stat: Callable = np.mean, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float]:
    """IC percentil por bootstrap simples."""
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan"), float("nan")
    if a.size == 1:
        return float(a[0]), float(a[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    vals = np.array([stat(a[i]) for i in idx])
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def stratified_bootstrap_iqm(matrix: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """IQM sobre sementes do escore por semente (média dos episódios), com bootstrap
    estratificado: reamostra sementes e, dentro de cada uma, episódios.

    matrix: sementes × episódios.
    """
    m = np.asarray(matrix, dtype=float)
    point = iqm(np.nanmean(m, axis=1))
    rng = np.random.default_rng(seed)
    n_s, n_e = m.shape
    vals = np.empty(n_boot)
    for b in range(n_boot):
        rows = rng.integers(0, n_s, size=n_s)
        cols = rng.integers(0, n_e, size=(n_s, n_e))
        sample = m[rows[:, None], cols]
        vals[b] = iqm(np.nanmean(sample, axis=1))
    return point, float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def paired_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """Diferença média (b - a) pareada por episódio, com bootstrap hierárquico.

    a, b: sementes × episódios (os mesmos episódios nas colunas; sementes não pareadas).
    Reamostra episódios (os mesmos para os dois) e sementes de cada lado.
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    point = float(np.nanmean(b) - np.nanmean(a))
    rng = np.random.default_rng(seed)
    n_e = a.shape[1]
    vals = np.empty(n_boot)
    for k in range(n_boot):
        cols = rng.integers(0, n_e, size=n_e)
        ra = rng.integers(0, a.shape[0], size=a.shape[0])
        rb = rng.integers(0, b.shape[0], size=b.shape[0])
        vals[k] = np.nanmean(b[rb][:, cols]) - np.nanmean(a[ra][:, cols])
    return point, float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def holm(pvalues: Sequence[float]) -> List[float]:
    """Correção de Holm-Bonferroni (p ajustados, na ordem original)."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj.tolist()


def wilcoxon_p(x: Sequence[float], y: Sequence[float]) -> float:
    """Wilcoxon pareado bilateral (1,0 se todas as diferenças são zero)."""
    from scipy.stats import wilcoxon

    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0 or np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def prob_improvement(x: Sequence[float], y: Sequence[float]) -> float:
    """P(X < Y) pareado (menor atraso é melhor): fração de episódios em que X vence, empates valem 1/2."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return float(np.mean((x < y) + 0.5 * (x == y)))


def compare_paired(rl: Sequence[float], base: Sequence[float]) -> Dict[str, float]:
    """RL × baseline nos mesmos episódios (antes da correção de Holm)."""
    rl, base = np.asarray(rl, dtype=float), np.asarray(base, dtype=float)
    return {
        "p_wilcoxon": wilcoxon_p(rl, base),
        "win_rate": float(np.mean(rl < base)),
        "prob_improvement": prob_improvement(rl, base),
        "gain_pct": float(100.0 * (np.mean(base) - np.mean(rl)) / np.mean(base)) if np.mean(base) else float("nan"),
    }


# ---------------------------------------------------------------------------
# Regra de seleção pré-registrada
# ---------------------------------------------------------------------------
def select(
    candidates: Dict[str, Dict[str, np.ndarray]],
    order: Sequence[str],
    dispersion_tiebreak: bool = False,
    tie_relative: float = C.PROTOCOL.tie_relative,
    seed: int = 0,
) -> Tuple[str, List[dict]]:
    """Aplica a regra pré-registrada.

    candidates[nome] = {"delay": sementes × episódios, "p95": sementes × episódios}
    order: ordem de simplicidade (o primeiro é o mais simples).
    Retorna (vencedor, tabela de decisão).
    """
    means = {k: float(np.nanmean(v["delay"])) for k, v in candidates.items()}
    p95 = {k: float(np.nanmean(v["p95"])) for k, v in candidates.items()}
    best = min(means, key=lambda k: (means[k], order.index(k) if k in order else 99))
    table = []
    tied = []
    for k in candidates:
        if k == best:  # referência das diferenças
            table.append({"option": k, "mean_delay": means[k], "p95_wait": p95[k], "diff": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                          "tie": True, "leader": True})
            tied.append(k)
            continue
        d, lo, hi = paired_diff_ci(candidates[best]["delay"], candidates[k]["delay"], seed=seed)
        rel = d / means[best] if means[best] else 0.0
        is_tie = rel < tie_relative or (lo <= 0.0 <= hi)
        table.append({"option": k, "mean_delay": means[k], "p95_wait": p95[k], "diff": d, "ci_low": lo, "ci_high": hi,
                      "tie": bool(is_tie), "leader": False})
        if is_tie:
            tied.append(k)
    winner = best
    reason = "menor atraso médio"
    if len(tied) > 1:
        best_p95 = min(p95[k] for k in tied)
        tied2 = [k for k in tied if p95[k] <= best_p95 * (1.0 + tie_relative)]
        if len(tied2) == 1:
            winner, reason = tied2[0], "empate no atraso; menor p95 da espera"
        elif dispersion_tiebreak:
            disp = {k: float(np.nanstd(np.nanmean(candidates[k]["delay"], axis=1))) for k in tied2}
            winner = min(tied2, key=lambda k: (disp[k], means[k]))
            reason = "empate no atraso e no p95; menor dispersão entre sementes"
        else:
            winner = min(tied2, key=lambda k: order.index(k) if k in order else 99)
            reason = "empate no atraso e no p95; opção mais simples"
    for row in table:
        row["winner"] = row["option"] == winner
        row["reason"] = reason if row["winner"] else ""
    return winner, table
