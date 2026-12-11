"""Avaliação: episódio até a rede esvaziar, leitura do tripinfo e métricas de todos os métodos.

Métrica principal: atraso médio por veículo = timeLoss + departDelay sobre TODOS os
veículos da demanda, inclusive os que não entraram (write-undeparted) e os que não
terminaram (write-unfinished). A demanda vai até 3600 s e a simulação continua, com
o controlador ativo, até esvaziar (teto 5400 s): a fila deixada no fim é cobrada.
A estatística do próprio SUMO só olha quem terminou (65,8 s contra 92,3 s, medido).
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from .controllers import PYTHON_CONTROLLERS, MethodSpec, PolicyController, write_native_files
from .demand import Scenario


# ---------------------------------------------------------------------------
# Leitura das saídas do SUMO
# ---------------------------------------------------------------------------
def parse_tripinfo(path: str) -> Dict[str, np.ndarray]:
    """Lê o tripinfo (inclui não finalizados e não inseridos) em vetores por veículo."""
    cols = {k: [] for k in ("depart", "departDelay", "arrival", "duration", "waitingTime", "waitingCount", "timeLoss", "co2")}
    ids = []
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag != "tripinfo":
            continue
        ids.append(el.get("id"))
        for k in ("depart", "departDelay", "arrival", "duration", "waitingTime", "waitingCount", "timeLoss"):
            cols[k].append(float(el.get(k, "nan")))
        em = el.find("emissions")
        cols["co2"].append(float(em.get("CO2_abs", "nan")) if em is not None else float("nan"))
        el.clear()
    out = {k: np.asarray(v, dtype=float) for k, v in cols.items()}
    out["id"] = np.asarray(ids)
    return out


def parse_statistics(path: str) -> Dict[str, float]:
    """Lê o --statistic-output em {"elemento.atributo": valor}."""
    out: Dict[str, float] = {}
    if not path or not Path(path).exists():
        return out
    root = ET.parse(path).getroot()
    for el in root:
        for k, v in el.attrib.items():
            try:
                out[f"{el.tag}.{k}"] = float(v)
            except ValueError:
                pass
    return out


def trip_metrics(trips: Dict[str, np.ndarray], n_demand: int, horizon: float = C.DEMAND_HORIZON) -> Dict[str, float]:
    """Métricas por veículo sobre toda a demanda.

    Não inserido: arrival=-1 e depart=-1 no tripinfo; o departDelay já conta a
    espera até o fim. Não finalizado: arrival=-1, duration até o fim.
    """
    n = len(trips["id"])
    if n == 0:
        return {"n_demand": n_demand, "n_trips": 0}
    arrival = trips["arrival"]
    depart = trips["depart"]
    dep_delay = np.nan_to_num(trips["departDelay"], nan=0.0)
    time_loss = np.nan_to_num(trips["timeLoss"], nan=0.0)
    undeparted = depart < 0
    unfinished = (arrival < 0) & ~undeparted
    finished = arrival >= 0
    time_loss = np.where(undeparted, 0.0, time_loss)
    duration = np.where(undeparted, 0.0, np.nan_to_num(trips["duration"], nan=0.0))
    delay = time_loss + dep_delay
    wait = np.nan_to_num(trips["waitingTime"], nan=0.0) * (~undeparted) + dep_delay
    travel = duration + dep_delay
    stops = np.where(undeparted, 0.0, np.nan_to_num(trips["waitingCount"], nan=0.0))
    co2 = trips["co2"]
    out = {
        "n_demand": int(n_demand),
        "n_trips": int(n),
        "mean_delay": float(delay.mean()),
        "median_delay": float(np.median(delay)),
        "p95_delay": float(np.percentile(delay, 95)),
        "mean_travel_time": float(travel.mean()),
        "mean_wait": float(wait.mean()),
        "p95_wait": float(np.percentile(wait, 95)),
        "max_wait": float(wait.max()),
        "mean_depart_delay": float(dep_delay.mean()),
        "stops_per_vehicle": float(stops.mean()),
        "finished": int(finished.sum()),
        "unfinished": int(unfinished.sum()),
        "undeparted": int(undeparted.sum()),
        "finished_mean_time_loss": float(time_loss[finished].mean()) if finished.any() else float("nan"),
        "finished_mean_depart_delay": float(dep_delay[finished].mean()) if finished.any() else float("nan"),
        "throughput_per_h_by_3600": float(((arrival >= 0) & (arrival <= horizon)).sum()),
    }
    if np.isfinite(co2).any():
        out["co2_g_per_vehicle"] = float(np.nanmean(np.where(undeparted, np.nan, co2)) / 1000.0)
    return out


def phase_metrics(phase_series: Sequence[Sequence[int]], labels: Sequence[str], n_phases: Sequence[int]) -> Dict[str, float]:
    """Trocas de fase por hora e fração de verde por fase, do estado das luzes gravado a cada segundo."""
    out: Dict[str, float] = {}
    for series, label, n in zip(phase_series, labels, n_phases):
        arr = np.asarray(series, dtype=int)
        if arr.size == 0:
            continue
        hours = arr.size / 3600.0
        greens = arr[arr >= 0]
        switches = int(np.count_nonzero(np.diff(greens) != 0)) if greens.size > 1 else 0
        out[f"switches_per_h_{label}"] = switches / hours
        for k in range(n):
            out[f"green_frac_{label}_P{k}"] = float(np.mean(arr == k))
        out[f"transition_frac_{label}"] = float(np.mean(arr < 0))
    return out


# ---------------------------------------------------------------------------
# Execução de um episódio
# ---------------------------------------------------------------------------
_ENV_CACHE: Dict[Tuple[str, str], object] = {}


def _get_env(obs_mode: str, architecture: str, reward: str, workdir: Path):
    from .env import UnisinosEnv  # importa traci/libsumo só no processo que simula

    key = (obs_mode, architecture, reward)
    env = _ENV_CACHE.get(key)
    if env is None:
        for other in _ENV_CACHE.values():
            other.close()
        env = UnisinosEnv(obs_mode=obs_mode, reward=reward, architecture=architecture, mode="eval", workdir=str(workdir))
        _ENV_CACHE[key] = env
    env.workdir = Path(workdir)  # o mesmo processo pode atender chamadas com pastas diferentes
    env.workdir.mkdir(parents=True, exist_ok=True)
    return env


def run_episode(
    method: MethodSpec,
    scenario: Scenario,
    workdir: Path,
    emissions: bool = False,
    record: bool = True,
    keep_series: bool = False,
    keep_files: bool = False,
) -> dict:
    """Roda um método num cenário até a rede esvaziar e devolve as métricas.

    Cada processo usa a sua subpasta (p<pid>): processos rodando o mesmo cenário não reescrevem o
    .rou.xml (nem os programas nativos) que o SUMO de outro processo ainda está lendo.
    """
    workdir = Path(workdir) / f"p{os.getpid()}"
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if method.kind == "policy":
        obs_mode, arch, reward = method.params["obs_mode"], method.params["architecture"], method.params["reward"]
    else:
        obs_mode, arch, reward = "zones", "local", "queue"
    env = _get_env(obs_mode, arch, reward, workdir)
    stem = f"{scenario.name}__{method.name}__{os.getpid()}"
    trip_path = workdir / f"{stem}.tripinfo.xml"
    stat_path = workdir / f"{stem}.stats.xml"
    options = {
        "scenario": scenario,
        "outputs": {"tripinfo": str(trip_path), "statistics": str(stat_path), "emissions": emissions},
        "record": record,
    }
    if method.kind == "native":
        options["native"] = method.params["programs"]
        options["additional"] = write_native_files(method, workdir)
    obs, _ = env.reset(options=options)
    controller = None
    if method.kind == "python":
        controller = PYTHON_CONTROLLERS[method.params["controller"]](method.params, seed=scenario.seed)
        controller.reset(env)
    elif method.kind == "policy":
        controller = PolicyController(method.params)
    terminated = truncated = False
    info: dict = {}
    while not (terminated or truncated):
        if method.kind == "python":
            actions = controller.act(env)
        elif method.kind == "policy":
            actions = controller.act(env, obs)
        else:
            actions = None
        obs, _, terminated, truncated, info = env.step(actions)
    summary = info["episode_summary"]
    series = {"queue": list(env.sensor.queue_series), "phases": [list(s) for s in env.phase_series]}
    labels = [ts.spec.label for ts in env._signals]
    n_phases = [ts.num_green_phases for ts in env._signals]
    n_demand = env.demand.n_vehicles
    env.close()  # grava tripinfo e estatísticas
    trips = parse_tripinfo(str(trip_path))
    stats = parse_statistics(str(stat_path))
    result = {
        "method": method.name,
        "method_label": method.label,
        "family": method.family,
        "scenario": scenario.name,
        "group": scenario.group,
        "kind": scenario.kind,
        "scale": scenario.scale,
        "seed": scenario.seed,
        "hit_cap": bool(truncated),
        "wall_s": time.time() - t0,
    }
    result.update(trip_metrics(trips, n_demand))
    result.update(phase_metrics(series["phases"], labels, n_phases))
    result["t_end"] = summary["t_end"]
    result["gridlock"] = bool(summary["max_no_move_s"] >= C.GRIDLOCK_SECONDS)
    for k in ("queue_mean", "queue_max", "max_no_move_s", "backlog_at_3600", "arrived_by_3600"):
        result[k] = summary[k]
    for label, vals in summary["per_group"].items():
        result[f"approach_delay::{label}"] = vals["zone_delay_per_vehicle"]
    for k, v in summary.items():
        if k.startswith("cost_"):
            result[k] = v
    result["teleports"] = stats.get("teleports.total", float("nan"))
    result["collisions"] = stats.get("safety.collisions", float("nan"))
    result["emergency_braking"] = stats.get("safety.emergencyBraking", float("nan"))
    result["emergency_stops"] = stats.get("safety.emergencyStops", float("nan"))
    result["sumo_stat_time_loss"] = stats.get("vehicleTripStatistics.timeLoss", float("nan"))
    result["sumo_stat_depart_delay"] = stats.get("vehicleTripStatistics.departDelay", float("nan"))
    if keep_series:
        result["series"] = series
    if not keep_files:
        files = [trip_path, stat_path]
        route = Path(env.demand.route_file)
        if route.parent == workdir:  # o arquivo original do Eduardo ("como está") nunca é apagado
            files.append(route)
        for f in files:
            try:
                f.unlink()
            except FileNotFoundError:
                pass
    return result


# ---------------------------------------------------------------------------
# Execução em paralelo (um processo por episódio; libsumo = 1 simulação por processo)
# ---------------------------------------------------------------------------
def _worker_init():
    os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:  # pragma: no cover
        pass


def _run_task(args):
    method, scenario, workdir, kwargs = args
    try:
        return run_episode(method, scenario, Path(workdir), **kwargs)
    except Exception as exc:  # devolve o erro para o processo principal registrar
        return {"method": method.name, "scenario": scenario.name, "error": f"{exc}\n{traceback.format_exc()}"}


def make_pool(workers: int) -> ProcessPoolExecutor:
    """Pool de simulação (spawn) para reaproveitar entre várias chamadas de `run_many`."""
    return ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn"), initializer=_worker_init)


def run_many(
    tasks: Iterable[Tuple[MethodSpec, Scenario]],
    workdir: Path,
    workers: int,
    progress: Optional[Callable[[int, int, dict], None]] = None,
    pool: Optional[ProcessPoolExecutor] = None,
    **kwargs,
) -> List[dict]:
    """Roda vários episódios num pool de processos (spawn).

    `pool`: um pool já aberto (`make_pool`), compartilhado entre chamadas (e entre threads);
    sem ele, abre um pool só para esta chamada, ou roda no próprio processo se workers <= 1.
    """
    tasks = list(tasks)
    results: List[dict] = []
    if not tasks:
        return results
    if pool is None and workers <= 1:
        _worker_init()
        for i, (m, s) in enumerate(tasks):
            r = _run_task((m, s, str(workdir), kwargs))
            results.append(r)
            if progress:
                progress(i + 1, len(tasks), r)
        return results

    def collect(ex: ProcessPoolExecutor):
        futs = [ex.submit(_run_task, (m, s, str(workdir), kwargs)) for m, s in tasks]
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            results.append(r)
            if progress:
                progress(i + 1, len(tasks), r)

    if pool is not None:
        collect(pool)
    else:
        with make_pool(workers) as own:
            collect(own)
    return results


def mean_metric(results: Sequence[dict], key: str = "mean_delay") -> float:
    """Média de uma métrica (ignora episódios com erro)."""
    vals = [r[key] for r in results if "error" not in r and r.get(key) is not None and math.isfinite(r[key])]
    return float(np.mean(vals)) if vals else float("inf")
