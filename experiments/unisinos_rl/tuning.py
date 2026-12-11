"""Ajuste de hiperparâmetros (Optuna) do RL e dos baselines, mais a revalidação com sementes novas.

RL (Eimer et al., ICML 2023: otimizadores de HP, sementes de ajuste separadas das de
teste, revalidação dos melhores com sementes novas):
- um estudo por algoritmo, com a configuração padrão como trial 0;
- TPE multivariado (10 trials iniciais aleatórios; constant_liar para trials em paralelo);
- HyperbandPruner com degraus em horas simuladas; degrau mínimo = 20% do máximo;
- SQLite com heartbeat e repetição de trials que falharem (retomável);
- objetivo: atraso médio na validação, média das 2 últimas avaliações determinísticas.

Baselines ajustáveis (tempo fixo otimizado, atuado otimizado, delay-based, SOTL):
TPE na mesma validação, com o ponto de partida enfileirado.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import config as C
from .demand import Scenario


def _optuna():
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna


def make_storage(db_path: Path, heartbeat: bool = True):
    """SQLite; com heartbeat, um trial cujo processo morreu é marcado como falho e repetido (até 2 vezes).

    Os estudos de baselines (trials de segundos) dispensam o heartbeat: um trial que ficou RUNNING
    depois de uma interrupção só deixa de contar como concluído, e o estudo roda outro no lugar.
    """
    import warnings

    optuna = _optuna()
    from optuna.storages import RDBStorage

    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    kwargs = {}
    if heartbeat:
        kwargs = {"heartbeat_interval": 60, "grace_period": 300}
        try:  # Optuna >= 4.9
            from optuna.storages import RetryHeartbeatStaleTrialCallback

            kwargs["heartbeat_stale_trial_callback"] = RetryHeartbeatStaleTrialCallback(max_retry=2)
        except ImportError:  # pragma: no cover
            from optuna.storages import RetryFailedTrialCallback

            kwargs["failed_trial_callback"] = RetryFailedTrialCallback(max_retry=2)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return RDBStorage(url=f"sqlite:///{db_path}", engine_kwargs={"connect_args": {"timeout": 120}}, **kwargs)


# ===========================================================================
# RL
# ===========================================================================
def rl_study(algo: str, db_path: Path, max_hours: float, seed: int = 0):
    """Cria/abre o estudo de um algoritmo (TPE multivariado + Hyperband em horas simuladas)."""
    optuna = _optuna()
    from .algorithms import DEFAULTS

    storage = make_storage(db_path)
    sampler = optuna.samplers.TPESampler(multivariate=True, n_startup_trials=10, constant_liar=True, seed=seed)
    min_hours = max(1, int(round(0.2 * max_hours)))
    pruner = optuna.pruners.HyperbandPruner(min_resource=min_hours, max_resource=max(min_hours + 1, int(round(max_hours))), reduction_factor=3)
    study = optuna.create_study(
        study_name=algo, storage=storage, sampler=sampler, pruner=pruner, direction="minimize", load_if_exists=True
    )
    if len(study.trials) == 0:
        study.enqueue_trial(DEFAULTS[algo](), user_attrs={"origin": "padrão"})
    return study


def _objective_factory(algo: str, spec: dict):
    def objective(trial):
        optuna = _optuna()
        from .algorithms import SAMPLERS
        from .train import RunConfig, train_run

        hp = SAMPLERS[algo](trial)
        run_dir = Path(spec["out"]) / f"trial_{trial.number:03d}"
        cfg = RunConfig(
            name=f"{algo}_t{trial.number:03d}",
            algo=algo,
            hp=hp,
            obs_mode=spec["obs_mode"],
            reward=spec["reward"],
            architecture="local",
            seed=spec["seed_base"] + trial.number,
            total_hours=spec["max_hours"],
            stage=f"tune_{algo}",
            run_dir=str(run_dir),
            val_scenarios=spec["val"],
            eval_points=spec["eval_points"],
            eval_workers=spec["eval_workers"],
            reward_scale=spec["reward_scale"],
        )
        res = train_run(cfg, trial=trial)
        trial.set_user_attr("run_dir", str(run_dir))
        trial.set_user_attr("history", [[h["hours"], h["mean_delay"]] for h in res["history"]])
        if res["status"] == "pruned":
            raise optuna.TrialPruned()
        return res["objective"]

    return objective


def _study_worker(algo: str, db_path: str, spec: dict, n_trials: int, log_path: str):
    os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
    import sys

    with open(log_path, "a", buffering=1) as log:
        sys.stdout = log
        sys.stderr = log
        optuna = _optuna()
        for attempt in range(5):  # erros do armazenamento (fora do objetivo) não encerram o worker de vez
            study = rl_study(algo, Path(db_path), spec["max_hours"], seed=spec["sampler_seed"])
            if len(study.trials) >= n_trials:
                break
            try:
                study.optimize(
                    _objective_factory(algo, spec),
                    callbacks=[optuna.study.MaxTrialsCallback(n_trials, states=None)],
                    gc_after_trial=True,
                    catch=(Exception,),  # um trial com erro fica FAIL (e no log) e o estudo continua: o run é longo e sem supervisão
                )
                break
            except Exception:
                import traceback

                traceback.print_exc()
                print(f"worker do estudo {algo}: erro fora do objetivo; reabrindo o estudo (tentativa {attempt + 2} de 5)", flush=True)
                time.sleep(5.0)


def run_rl_study(algo: str, out: Path, spec: dict, n_trials: int, parallel: int) -> "object":
    """Roda o estudo em `parallel` processos sobre o mesmo SQLite (retomável)."""
    optuna = _optuna()
    db = out / "optuna.db"
    study = rl_study(algo, db, spec["max_hours"], seed=spec["sampler_seed"])
    finished = [t for t in study.trials if t.state.is_finished()]
    if len(finished) >= n_trials:
        print(f"tune {algo}: {len(finished)} trials já concluídos", flush=True)
        return study
    ctx = mp.get_context("spawn")
    procs = []
    for k in range(max(1, parallel)):
        log = str(out / f"study_worker{k}.log")
        p = ctx.Process(target=_study_worker, args=(algo, str(db), spec, n_trials, log), daemon=False)
        p.start()
        procs.append(p)
        time.sleep(3.0)  # o trial 0 (padrão) sai da fila antes do 2º processo pedir o seu
    t0 = time.time()
    last = -1
    while any(p.is_alive() for p in procs):
        time.sleep(10.0)
        n_done = len([t for t in rl_study(algo, db, spec["max_hours"], spec["sampler_seed"]).trials if t.state.is_finished()])
        if n_done != last:
            print(f"tune {algo}: {n_done}/{n_trials} trials concluídos ({time.time() - t0:.0f} s)", flush=True)
            last = n_done
    for p in procs:
        p.join()
    return rl_study(algo, db, spec["max_hours"], seed=spec["sampler_seed"])


def top_trials(study, k: int) -> List[Any]:
    """Os k melhores trials completos (menor objetivo)."""
    optuna = _optuna()
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    return sorted(done, key=lambda t: t.value)[:k]


def trials_table(study) -> List[dict]:
    """Histórico do estudo para o relatório."""
    rows = []
    for t in study.trials:
        rows.append(
            {
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "origin": t.user_attrs.get("origin", "tpe"),
                "last_hours": (t.user_attrs.get("history") or [[None]])[-1][0],
                **{f"hp_{k}": v for k, v in t.params.items()},
            }
        )
    return rows


def hp_importance(study) -> Dict[str, float]:
    """Importância dos hiperparâmetros (fANOVA do Optuna); vazio se houver poucos trials."""
    optuna = _optuna()
    try:
        return dict(optuna.importance.get_param_importances(study))
    except Exception:
        return {}


# ===========================================================================
# Baselines
# ===========================================================================
def _baseline_params(name: str, trial, model) -> dict:
    if name == "fixed_opt":
        cycle = trial.suggest_float("cycle", 40.0, 160.0)
        offset = trial.suggest_float("offset_frac", 0.0, 1.0) * cycle
        splits = {}
        for s in model.signals:
            w = [trial.suggest_float(f"w_{s.label}_{k}", 0.05, 1.0) for k in range(s.n_phases)]
            splits[s.id] = [x / sum(w) for x in w]
        return {"cycle": cycle, "offset": offset, "splits": splits}
    if name == "actuated_opt":
        return {
            "detector_distance": trial.suggest_float("detector_distance", 10.0, 150.0),
            "max_gap": trial.suggest_float("max_gap", 1.0, 6.0),
            "passing_time": trial.suggest_float("passing_time", 1.0, 4.0),
            "min_green": trial.suggest_float("min_green", 5.0, 20.0),
            "max_green": trial.suggest_float("max_green", 30.0, 90.0),
        }
    if name == "delay_based":
        return {
            "detector_range": trial.suggest_float("detector_range", 25.0, 200.0),
            "min_timeloss": trial.suggest_float("min_timeloss", 0.2, 5.0),
            "min_green": trial.suggest_float("min_green", 5.0, 20.0),
            "max_green": trial.suggest_float("max_green", 30.0, 90.0),
        }
    if name == "sotl":
        return {"theta": trial.suggest_float("theta", 5.0, 400.0, log=True), "mu": trial.suggest_int("mu", 1, 6)}
    raise ValueError(name)


def baseline_start_point(name: str, model) -> dict:
    """Parâmetros iniciais (enfileirados como trial 0)."""
    from .controllers import DEFAULT_ACTUATED_OPT, DEFAULT_DELAY_BASED, DEFAULT_SOTL, default_fixed_opt

    if name == "fixed_opt":
        d = default_fixed_opt(model)
        out = {"cycle": d["cycle"], "offset_frac": 0.0}
        for s in model.signals:
            for k, w in enumerate(d["splits"][s.id]):
                out[f"w_{s.label}_{k}"] = max(0.05, min(1.0, w))
        return out
    if name == "actuated_opt":
        return dict(DEFAULT_ACTUATED_OPT)
    if name == "delay_based":
        return dict(DEFAULT_DELAY_BASED)
    if name == "sotl":
        return dict(DEFAULT_SOTL)
    raise ValueError(name)


def baseline_spec(name: str, params: dict, model=None):
    """MethodSpec a partir dos parâmetros ajustados."""
    from .controllers import native_spec, python_spec

    if name == "sotl":
        return python_spec("sotl", params)
    return native_spec(name, params, model)


def tune_baseline(name: str, out: Path, val: Sequence[Scenario], n_trials: int, workers: int, seed: int = 0) -> dict:
    """Ajusta um baseline na validação (TPE). Retomável pelo SQLite.

    Dois trials por vez (threads) sobre um único pool de simulação: os episódios dos dois
    preenchem os núcleos e o pool não é recriado a cada trial (no `full` são 600 trials).
    """
    optuna = _optuna()
    from .evaluate import make_pool, mean_metric, run_many
    from .network import load_network

    model = load_network()
    n_jobs = 2 if workers >= 4 and n_trials > 2 else 1
    storage = make_storage(out / "baselines.db", heartbeat=False)
    sampler = optuna.samplers.TPESampler(
        multivariate=True, n_startup_trials=min(10, max(1, n_trials // 3)), seed=seed, constant_liar=n_jobs > 1
    )
    study = optuna.create_study(study_name=name, storage=storage, sampler=sampler, direction="minimize", load_if_exists=True)
    if len(study.trials) == 0:
        study.enqueue_trial(baseline_start_point(name, model))

    def remaining() -> int:
        return n_trials - len([t for t in study.trials if t.state.is_finished()])

    if remaining() > 0:
        with make_pool(workers) as pool:

            def objective(trial):
                params = _baseline_params(name, trial, model)
                spec = baseline_spec(name, params, model)
                res = run_many([(spec, s) for s in val], out / "_work", workers=workers, pool=pool, record=False)
                errors = [r for r in res if "error" in r]
                if errors:
                    raise RuntimeError(errors[0]["error"][-1500:])
                trial.set_user_attr("params", json.loads(json.dumps(params)))
                trial.set_user_attr("p95_wait", mean_metric(res, "p95_wait"))
                trial.set_user_attr("hit_cap", int(sum(r["hit_cap"] for r in res)))
                return mean_metric(res, "mean_delay")

            # trials enfileirados (o ponto de partida) saem um de cada vez: no SQLite, duas threads poderiam pegar o mesmo
            n_waiting = len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,)))
            if n_waiting:
                study.optimize(objective, n_trials=min(n_waiting, remaining()), n_jobs=1, gc_after_trial=True, catch=(Exception,))
            if remaining() > 0:
                study.optimize(objective, n_trials=remaining(), n_jobs=n_jobs, gc_after_trial=True, catch=(Exception,))
    best = study.best_trial
    result = {
        "name": name,
        "best_value": best.value,
        "best_params": best.user_attrs["params"],
        "trials": len(study.trials),
        "start_value": study.trials[0].value,
        "history": [t.value for t in study.trials if t.value is not None],
    }
    (out / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


# ===========================================================================
# Escala fixa das recompensas para o QR-DQN
# ===========================================================================
def _reward_samples(scenario: Scenario, workdir: str) -> Dict[str, List[float]]:
    os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
    from .controllers import MaxPressure
    from .env import UnisinosEnv
    from .sensing import REWARD_KEYS

    env = UnisinosEnv(reward="diff-waiting-time", mode="eval", workdir=workdir, horizon=C.DEMAND_HORIZON, eval_cap=C.DEMAND_HORIZON)
    env.reset(options={"scenario": scenario})
    ctrl = MaxPressure({}, seed=scenario.seed)
    ctrl.reset(env)
    samples: Dict[str, List[float]] = {k: [] for k in C.REWARDS}
    done = False
    while not done:
        _, rewards, term, trunc, _ = env.step(ctrl.act(env))
        done = term or trunc
        for i in range(len(env._signals)):
            for k, key in enumerate(REWARD_KEYS):
                sign = -1.0 if key in ("queue", "delay", "wait_sqrt", "wait") else 1.0
                samples[key].append(sign * float(env.last_costs[i, k]))
        samples["diff-waiting-time"].extend(float(r) for r in rewards.values())
    env.close()
    return samples


def measure_reward_scales(val: Sequence[Scenario], workdir: Path, workers: int) -> Dict[str, float]:
    """1/desvio-padrão de cada recompensa por decisão sob Max-Pressure (validação)."""
    from concurrent.futures import ProcessPoolExecutor

    ctx = mp.get_context("spawn")
    merged: Dict[str, List[float]] = {k: [] for k in C.REWARDS}
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(val))), mp_context=ctx) as pool:
        futs = [pool.submit(_reward_samples, s, str(workdir / f"rs{i}")) for i, s in enumerate(val)]
        for f in futs:
            for k, v in f.result().items():
                merged[k].extend(v)
    scales = {}
    for k, v in merged.items():
        sd = float(np.std(v)) if v else 1.0
        scales[k] = 1.0 / sd if sd > 1e-9 else 1.0
    return scales


# ===========================================================================
# Revalidação dos melhores trials com sementes novas
# ===========================================================================
REVAL_SEED_BASE = 777_000


def reval_configs(algo: str, trials: Sequence[Any], spec: dict, n_seeds: int, out: Path) -> List[Any]:
    """RunConfigs da revalidação (top-k × sementes novas, orçamento máximo)."""
    from .algorithms import DEFAULTS
    from .train import RunConfig

    cfgs = []
    for t in trials:
        hp = dict(DEFAULTS[algo]())
        hp.update(t.params)
        for j in range(n_seeds):
            cfgs.append(
                RunConfig(
                    name=f"{algo}_t{t.number:03d}_s{j}",
                    algo=algo,
                    hp=hp,
                    obs_mode=spec["obs_mode"],
                    reward=spec["reward"],
                    architecture="local",
                    seed=REVAL_SEED_BASE + 100 * t.number + j,
                    total_hours=spec["max_hours"],
                    stage=f"reval_{algo}",
                    run_dir=str(out / f"trial_{t.number:03d}_seed{j}"),
                    val_scenarios=spec["val"],
                    eval_points=spec["eval_points"],
                    eval_workers=spec["eval_workers"],
                    reward_scale=spec["reward_scale"],
                )
            )
    return cfgs
