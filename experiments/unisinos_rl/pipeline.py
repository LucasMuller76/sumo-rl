"""Etapas do experimento: prepare → screen → tune → ablate → train → evaluate → report.

Cada etapa grava um marcador DONE.json e é pulada se já estiver concluída (retomável).
Resultados leves ficam em <out>/<orçamento>/; arquivos pesados (modelos, Optuna,
tensorboard, simulações) em <out>/_cache/<orçamento>/.
"""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config as C
from .demand import Scenario, final_test_bank, origin_report, validation_bank, MAIN_TEST_GROUPS, STRESS_TEST_GROUPS


STAGES = ("prepare", "screen", "tune", "ablate", "train", "evaluate", "report")
TUNE_SEED_BASE = 500_000
SCREEN_SEED_BASE = 300_000
ABLATE_SEED_BASE = 600_000
FINAL_SEED_BASE = 900_000
CAPACITY_SEED_BASE = 90_000


@dataclass
class Context:
    """Caminhos e opções de uma execução do pipeline."""

    budget: C.Budget
    out_root: Path
    workers: int
    force: bool = False

    @property
    def out(self) -> Path:
        return self.out_root / self.budget.name

    @property
    def cache(self) -> Path:
        return self.out_root / "_cache" / self.budget.name

    def stage_dir(self, stage: str) -> Path:
        d = self.out / stage
        d.mkdir(parents=True, exist_ok=True)
        return d

    def cache_dir(self, stage: str) -> Path:
        d = self.cache / stage
        d.mkdir(parents=True, exist_ok=True)
        return d

    def done(self, stage: str) -> bool:
        return (self.out / stage / "DONE.json").exists() and not self.force

    def mark_done(self, stage: str, info: Optional[dict] = None):
        payload = {"stage": stage, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {})}
        (self.stage_dir(stage) / "DONE.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def log(msg: str):
    """Mensagem com hora."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default))


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_csv(path: Path, rows: Sequence[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def package_versions() -> Dict[str, str]:
    """Versões dos pacotes relevantes (vão para o relatório)."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("sumo-rl", "stable-baselines3", "sb3-contrib", "torch", "gymnasium", "optuna", "numpy", "scipy", "libsumo", "traci", "sumolib"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "ausente"
    out["SUMO_HOME"] = os.environ.get("SUMO_HOME", "")
    return out


def ensure_protocol(ctx: Context):
    """Grava protocol.json antes de qualquer resultado (regras pré-registradas)."""
    path = ctx.out / "protocol.json"
    proto = {
        "protocol": C.PROTOCOL.to_dict(),
        "budget": ctx.budget.to_dict(),
        "timing": {
            "delta_time": C.DELTA_TIME,
            "yellow": C.YELLOW_TIME,
            "clearance": C.CLEARANCE_TIME,
            "min_green": C.MIN_GREEN,
            "max_green": C.MAX_GREEN,
        },
        "seeds": {
            "train_base": C.TRAIN_SEED_BASE,
            "val_base": C.VAL_SEED_BASE,
            "test_base": C.TEST_SEED_BASE,
            "screen_run_base": SCREEN_SEED_BASE,
            "tune_run_base": TUNE_SEED_BASE,
            "ablate_run_base": ABLATE_SEED_BASE,
            "final_run_base": FINAL_SEED_BASE,
        },
        "scenarios": {
            "train_scale_range": C.TRAIN_SCALE_RANGE,
            "train_route_sigma": C.TRAIN_ROUTE_SIGMA,
            "val_scales": ctx.budget.val_scales,
            "test_scales": C.TEST_SCALES,
            "stress_scale": C.STRESS_SCALE,
            "od_shift_sigma": C.OD_SHIFT_SIGMA,
        },
    }
    if path.exists():
        old = read_json(path)
        if old.get("protocol") != json.loads(json.dumps(proto["protocol"], default=_json_default)):
            log("AVISO: protocol.json existente difere do atual; mantido o original (pré-registro)")
        return
    write_json(path, {**proto, "written_at": time.strftime("%Y-%m-%d %H:%M:%S"), "versions": package_versions()})


def val_scenarios(ctx: Context) -> List[Scenario]:
    return validation_bank(ctx.budget.val_scales, ctx.budget.val_seeds)


def val_dicts(ctx: Context) -> List[dict]:
    return [s.to_dict() for s in val_scenarios(ctx)]


def eval_workers(ctx: Context) -> int:
    per_run = max(1, ctx.workers // max(1, ctx.budget.parallel_runs) - 1)
    return max(1, min(per_run, len(val_scenarios(ctx))))


# ===========================================================================
# prepare
# ===========================================================================
def stage_prepare(ctx: Context):
    from .controllers import native_spec, python_spec
    from .evaluate import mean_metric, run_many
    from .network import describe, file_sha256, load_network
    from .tuning import measure_reward_scales, tune_baseline

    out = ctx.stage_dir("prepare")
    cache = ctx.cache_dir("prepare")
    model = load_network()
    info = describe(model)
    info["files"] = {p.name: file_sha256(p) for p in (C.NET_FILE, C.ROUTE_FILE, C.SUMOCFG_FILE)}
    write_json(out / "network.json", info)
    write_json(out / "origins.json", origin_report(model))
    write_json(out / "val_bank.json", val_dicts(ctx))
    write_json(out / "test_bank.json", {k: [s.to_dict() for s in v] for k, v in final_test_bank(ctx.budget.test_episodes).items()})
    log(f"prepare: rede ({len(model.groups)} grupos de movimento) e bancos de cenários gravados")

    # velocidade da simulação (para estimar o tempo dos orçamentos)
    bench = Scenario(name="bench_1.0x", scale=1.0, seed=CAPACITY_SEED_BASE + 999)
    t0 = time.time()
    res = run_many([(python_spec("lqf"), bench), (native_spec("actuated"), bench)], cache / "_bench", workers=2, record=False)
    sec_per_hour = float(np.mean([r["wall_s"] / (r["t_end"] / 3600.0) for r in res if "error" not in r]))
    write_json(out / "benchmark.json", {"sec_per_sim_hour_single_process": sec_per_hour, "wall_s": time.time() - t0})
    log(f"prepare: {sec_per_hour:.2f} s por hora simulada (1 processo, controlador adaptativo)")
    print_eta(ctx, sec_per_hour)

    # varredura de capacidade com o atuado do Eduardo
    tasks = []
    for s in ctx.budget.capacity_scales:
        for i in range(2 if ctx.budget.name != "smoke" else 1):
            tasks.append((native_spec("actuated"), Scenario(name=f"cap_{s:.1f}x_{i}", scale=s, seed=CAPACITY_SEED_BASE + i, group=f"{s:.1f}x")))
    rows = run_many(tasks, cache / "_capacity", workers=ctx.workers, record=False)
    cap_rows = []
    for s in ctx.budget.capacity_scales:
        rs = [r for r in rows if "error" not in r and abs(r["scale"] - s) < 1e-9]
        cap_rows.append(
            {
                "scale": s,
                "mean_delay": mean_metric(rs, "mean_delay"),
                "finished_mean_time_loss": mean_metric(rs, "finished_mean_time_loss"),
                "hit_cap": sum(r["hit_cap"] for r in rs),
                "gridlock": sum(r["gridlock"] for r in rs),
                "episodes": len(rs),
            }
        )
    write_csv(out / "capacity.csv", cap_rows)
    log("prepare: varredura de capacidade concluída")

    # baselines sem parâmetros a ajustar, na validação (referência das curvas de aprendizado)
    val = val_scenarios(ctx)
    ref_specs = [native_spec("actuated", model=model), python_spec("max_pressure"), python_spec("lqf")]
    rows = run_many([(m, s) for m in ref_specs for s in val], cache / "_val_refs", workers=ctx.workers, record=False)
    refs = {}
    for m in ref_specs:
        rs = [r for r in rows if "error" not in r and r["method"] == m.name]
        refs[m.name] = {"label": m.label, "mean_delay": mean_metric(rs, "mean_delay"), "p95_wait": mean_metric(rs, "p95_wait"), "episodes": len(rs)}
    write_json(out / "val_references.json", refs)
    log("prepare: validação dos baselines sem ajuste: " + ", ".join(f"{k} {v['mean_delay']:.1f} s" for k, v in refs.items()))

    # ajuste dos baselines na validação
    tuned = {}
    for name in ("fixed_opt", "actuated_opt", "delay_based", "sotl"):
        log(f"prepare: ajustando {name} ({ctx.budget.baseline_trials} trials)")
        tuned[name] = tune_baseline(name, cache / "baselines", val, ctx.budget.baseline_trials, ctx.workers)
        start = tuned[name]["start_value"]
        log(f"prepare: {name}: {'--' if start is None else f'{start:.1f}'} s -> {tuned[name]['best_value']:.1f} s")
    write_json(out / "baselines.json", tuned)

    # escala fixa das recompensas (QR-DQN)
    scales = measure_reward_scales(val, cache / "_scales", ctx.workers)
    write_json(out / "reward_scales.json", scales)
    log("prepare: escalas de recompensa medidas")
    ctx.mark_done("prepare", {"sec_per_sim_hour": sec_per_hour})


def _duration(sec: float) -> str:
    """Duração legível: minutos abaixo de 1 h."""
    return f"{sec / 60:.0f} min" if sec < 3600 else f"{sec / 3600:.1f} h"


def print_eta(ctx: Context, sec_per_hour: float):
    """Estimativa grosseira do tempo de cada orçamento, a partir da velocidade medida."""
    from .demand import STRESS_TEST_GROUPS

    # um episódio de avaliação vai até a rede esvaziar (~1,3 h simulada) e fica mais lento com filas grandes
    # (travamentos, robustez): ~4x a velocidade medida, calibrado pelo smoke no M5
    episode_sec = 1.3 * sec_per_hour * 4.0
    n_groups = len(C.TEST_SCALES) + 2 + len(STRESS_TEST_GROUPS)  # escalas, Eduardo corrigido, como está, robustez
    lines = []
    for name, b in C.BUDGETS.items():
        h = C.steps_to_hours
        train_hours = (
            len(b.screen_obs) * b.screen_seeds * h(b.screen_steps)
            + (len(b.screen_rewards) - 1) * b.screen_seeds * h(b.screen_steps)
            + 2 * b.tune_trials * 0.6 * h(b.tune_max_steps)
            + 2 * b.tune_top_k * b.tune_reval_seeds * h(b.tune_max_steps)
            + 3 * b.ablate_seeds * h(b.ablate_steps)
            + b.train_seeds * h(b.train_steps)
        )
        # cópias em paralelo, ~2x para atualização da rede, IPC e validações, ~25 s fixos por treino (processos,
        # validações), treinos em paralelo
        n_runs = (
            (len(b.screen_obs) + len(b.screen_rewards) - 1) * b.screen_seeds
            + 2 * (b.tune_trials + b.tune_top_k * b.tune_reval_seeds)
            + len(C.ARCHITECTURES) * b.ablate_seeds
            + b.train_seeds
        )
        train_wall = (train_hours * sec_per_hour * 2.0 / C.N_COPIES + 25.0 * n_runs) / max(1, b.parallel_runs)
        # ajuste dos 4 baselines (cada trial roda a validação) e avaliação (9 baselines + sementes finais + variantes)
        baseline_eps = 4 * b.baseline_trials * len(b.val_scales) * b.val_seeds
        n_variants = (len(b.screen_obs) + len(b.screen_rewards) - 1) * b.screen_seeds + len(C.ARCHITECTURES) * b.ablate_seeds
        eval_eps = n_groups * b.test_episodes * (9 + b.train_seeds) + n_variants * len(C.TEST_SCALES) * max(1, min(5, b.test_episodes))
        other_wall = (baseline_eps + eval_eps) * episode_sec / max(1, ctx.workers)
        lines.append(
            f"  {name:9s} treino ~{_duration(train_wall)} ({train_hours:.0f} h simuladas) + baselines e avaliação "
            f"~{_duration(other_wall)}  =  ~{_duration(train_wall + other_wall)}"
        )
    log("prepare: tempo estimado por orçamento (estimativa grosseira, nesta máquina):\n" + "\n".join(lines))


# ===========================================================================
# auxiliares de seleção
# ===========================================================================
def candidate_matrix(results: Sequence[dict]) -> Dict[str, np.ndarray]:
    """sementes × episódios de validação (média das 2 últimas avaliações por episódio)."""
    delays, p95s = [], []
    for res in results:
        hist = res["history"][-2:]
        names = sorted(hist[-1]["per_episode"])
        d = np.mean([[h["per_episode"][n]["mean_delay"] for n in names] for h in hist], axis=0)
        p = np.mean([[h["per_episode"][n]["p95_wait"] for n in names] for h in hist], axis=0)
        delays.append(d)
        p95s.append(p)
    return {"delay": np.array(delays), "p95": np.array(p95s)}


def _run_configs(ctx: Context, stage: str, label: str, algo: str, hp: dict, obs: str, reward: str, arch: str,
                 seeds: int, steps: int, seed_base: int, reward_scale: float = 1.0, eval_points: Optional[int] = None):
    from .train import RunConfig

    hours = C.steps_to_hours(steps, "local")
    return [
        RunConfig(
            name=f"{label}_s{j}",
            algo=algo,
            hp=hp,
            obs_mode=obs,
            reward=reward,
            architecture=arch,
            seed=seed_base + j,
            total_hours=hours,
            stage=stage,
            run_dir=str(ctx.cache_dir(stage) / label / f"seed{j}"),
            val_scenarios=val_dicts(ctx),
            eval_points=eval_points or ctx.budget.evals_per_run,
            eval_workers=eval_workers(ctx),
            reward_scale=reward_scale,
        )
        for j in range(seeds)
    ]


def reward_scale_for(ctx: Context, algo: str, reward: str) -> float:
    if algo != "qrdqn":
        return 1.0
    scales = read_json(ctx.out / "prepare" / "reward_scales.json")
    return float(scales.get(reward, 1.0))


# ===========================================================================
# screen
# ===========================================================================
def stage_screen(ctx: Context):
    from .algorithms import ppo_default
    from .stats import select
    from .train import run_parallel

    b = ctx.budget
    out = ctx.stage_dir("screen")
    hp = ppo_default()
    results: Dict[str, List[dict]] = {}

    def run(obs: str, reward: str) -> List[dict]:
        key = f"{obs}__{reward}"
        if key not in results:
            cfgs = _run_configs(ctx, "screen", key, "maskable_ppo", hp, obs, reward, "local", b.screen_seeds, b.screen_steps, SCREEN_SEED_BASE)
            results[key] = run_parallel(cfgs, b.parallel_runs, label=f"screen {key}")
        return results[key]

    decisions = {}
    obs_opts = list(b.screen_obs)
    for o in obs_opts:
        run(o, C.SCREEN_DEFAULT_REWARD)
    if len(obs_opts) > 1:
        cands = {o: candidate_matrix(results[f"{o}__{C.SCREEN_DEFAULT_REWARD}"]) for o in obs_opts}
        obs, table = select(cands, list(C.OBS_MODES))
    else:
        obs, table = obs_opts[0], []
    decisions["obs"] = obs
    decisions["obs_table"] = table
    log(f"screen: observação escolhida = {obs}")
    for r in b.screen_rewards:
        run(obs, r)
    cands = {r: candidate_matrix(results[f"{obs}__{r}"]) for r in b.screen_rewards}
    reward, table = select(cands, list(C.REWARDS))
    decisions["reward"] = reward
    decisions["reward_table"] = table
    log(f"screen: recompensa escolhida = {reward}")
    rows = []
    for key, rs in results.items():
        o, r = key.split("__")
        m = candidate_matrix(rs)
        rows.append(
            {
                "obs": o,
                "reward": r,
                "seeds": len(rs),
                "val_mean_delay": float(np.mean(m["delay"])),
                "val_p95_wait": float(np.mean(m["p95"])),
                "seed_std": float(np.std(np.mean(m["delay"], axis=1))),
                "seed_means": ";".join(f"{v:.2f}" for v in np.mean(m["delay"], axis=1)),
            }
        )
    write_csv(out / "screen_runs.csv", rows)
    write_json(out / "decisions.json", decisions)
    write_json(out / "histories.json", {k: [r["history"] for r in rs] for k, rs in results.items()})
    write_json(out / "models.json", {k: [r["best_model"] for r in rs] for k, rs in results.items()})
    ctx.mark_done("screen", {"obs": obs, "reward": reward})


# ===========================================================================
# tune
# ===========================================================================
def stage_tune(ctx: Context):
    from .algorithms import DEFAULTS
    from .stats import select
    from .train import run_parallel
    from .tuning import hp_importance, reval_configs, run_rl_study, top_trials, trials_table

    b = ctx.budget
    out = ctx.stage_dir("tune")
    scr = read_json(ctx.out / "screen" / "decisions.json")
    obs, reward = scr["obs"], scr["reward"]
    max_hours = C.steps_to_hours(b.tune_max_steps, "local")
    per_algo = {}
    cands = {}
    for k, algo in enumerate(C.ALGORITHMS):
        spec = {
            "out": str(ctx.cache_dir("tune") / algo),
            "obs_mode": obs,
            "reward": reward,
            "seed_base": TUNE_SEED_BASE + 10_000 * k,
            "max_hours": max_hours,
            "val": val_dicts(ctx),
            "eval_points": b.evals_per_run,
            "eval_workers": eval_workers(ctx),
            "reward_scale": reward_scale_for(ctx, algo, reward),
            "sampler_seed": k,
        }
        log(f"tune: estudo {algo} ({b.tune_trials} trials, até {max_hours:.0f} h simuladas cada)")
        study = run_rl_study(algo, ctx.cache_dir("tune") / algo, spec, b.tune_trials, b.parallel_runs)
        write_csv(out / f"{algo}_trials.csv", trials_table(study))
        write_json(out / f"{algo}_importance.json", hp_importance(study))
        write_json(
            out / f"{algo}_curves.json",
            {t.number: t.user_attrs.get("history", []) for t in study.trials},
        )
        best = top_trials(study, b.tune_top_k)
        if not best:
            raise RuntimeError(f"nenhum trial completo no estudo {algo}")
        cfgs = reval_configs(algo, best, spec, b.tune_reval_seeds, ctx.cache_dir("tune") / f"reval_{algo}")
        res = run_parallel(cfgs, b.parallel_runs, label=f"revalidação {algo}")
        by_trial: Dict[int, List[dict]] = {}
        for t, r in zip([t for t in best for _ in range(b.tune_reval_seeds)], res):
            by_trial.setdefault(t.number, []).append(r)
        reval_rows = []
        for t in best:
            m = candidate_matrix(by_trial[t.number])
            reval_rows.append(
                {
                    "trial": t.number,
                    "tune_value": t.value,
                    "reval_mean_delay": float(np.mean(m["delay"])),
                    "reval_seed_std": float(np.std(np.mean(m["delay"], axis=1))),
                    "reval_p95_wait": float(np.mean(m["p95"])),
                }
            )
        best_row = min(reval_rows, key=lambda r: r["reval_mean_delay"])
        best_trial = next(t for t in best if t.number == best_row["trial"])
        hp = dict(DEFAULTS[algo]())
        hp.update(best_trial.params)
        per_algo[algo] = {"hp": hp, "trial": best_trial.number, "reval": reval_rows}
        cands[algo] = candidate_matrix(by_trial[best_trial.number])
        log(f"tune: {algo}: melhor trial {best_trial.number} com {best_row['reval_mean_delay']:.2f} s na revalidação")
    winner, table = select(cands, list(C.ALGORITHMS), dispersion_tiebreak=True)
    decisions = {"obs": obs, "reward": reward, "algo": winner, "hp": per_algo[winner]["hp"], "per_algo": per_algo, "table": table}
    write_json(out / "decisions.json", decisions)
    log(f"tune: algoritmo escolhido = {winner}")
    ctx.mark_done("tune", {"algo": winner})


# ===========================================================================
# ablate
# ===========================================================================
def stage_ablate(ctx: Context):
    from .stats import select
    from .train import run_parallel

    b = ctx.budget
    out = ctx.stage_dir("ablate")
    tun = read_json(ctx.out / "tune" / "decisions.json")
    if b.ablate_seeds == 0:
        write_json(out / "decisions.json", {**tun, "architecture": "local", "table": [], "skipped": True})
        ctx.mark_done("ablate", {"architecture": "local", "skipped": True})
        log("ablate: pulado neste orçamento (arquitetura local)")
        return
    cands, results = {}, {}
    for arch in C.ARCHITECTURES:
        cfgs = _run_configs(
            ctx, "ablate", f"arch_{arch}", tun["algo"], tun["hp"], tun["obs"], tun["reward"], arch, b.ablate_seeds, b.ablate_steps,
            ABLATE_SEED_BASE, reward_scale_for(ctx, tun["algo"], tun["reward"]),
        )
        results[arch] = run_parallel(cfgs, b.parallel_runs, label=f"ablate {arch}")
        cands[arch] = candidate_matrix(results[arch])
    arch, table = select(cands, list(C.ARCHITECTURES))
    write_json(out / "decisions.json", {**tun, "architecture": arch, "table": table})
    write_json(out / "histories.json", {k: [r["history"] for r in rs] for k, rs in results.items()})
    write_json(out / "models.json", {k: [r["best_model"] for r in rs] for k, rs in results.items()})
    log(f"ablate: arquitetura escolhida = {arch}")
    ctx.mark_done("ablate", {"architecture": arch})


# ===========================================================================
# train
# ===========================================================================
def stage_train(ctx: Context):
    from .train import run_parallel

    b = ctx.budget
    out = ctx.stage_dir("train")
    dec = read_json(ctx.out / "ablate" / "decisions.json")
    cfgs = _run_configs(
        ctx, "train", "final", dec["algo"], dec["hp"], dec["obs"], dec["reward"], dec["architecture"], b.train_seeds, b.train_steps,
        FINAL_SEED_BASE, reward_scale_for(ctx, dec["algo"], dec["reward"]),
    )
    res = run_parallel(cfgs, b.parallel_runs, label="train final")
    summary = {
        "config": {k: dec[k] for k in ("algo", "hp", "obs", "reward", "architecture")},
        "runs": [
            {"seed": c.seed, "best_model": r["best_model"], "best_val": r["best"], "objective": r["objective"], "history": r["history"]}
            for c, r in zip(cfgs, res)
        ],
    }
    write_json(out / "summary.json", summary)
    ctx.mark_done("train")


# ===========================================================================
# evaluate
# ===========================================================================
def evaluation_methods(ctx: Context) -> List:
    from .controllers import native_spec, policy_spec, python_spec
    from .network import load_network
    from .tuning import baseline_spec

    model = load_network()
    tuned = read_json(ctx.out / "prepare" / "baselines.json")
    methods = [
        native_spec("fixed_nominal", model=model),
        baseline_spec("fixed_opt", tuned["fixed_opt"]["best_params"], model),
        native_spec("actuated", model=model),
        baseline_spec("actuated_opt", tuned["actuated_opt"]["best_params"], model),
        baseline_spec("delay_based", tuned["delay_based"]["best_params"], model),
        python_spec("max_pressure"),
        python_spec("lqf"),
        baseline_spec("sotl", tuned["sotl"]["best_params"]),
        python_spec("random"),
    ]
    summary = read_json(ctx.out / "train" / "summary.json")
    cfg = summary["config"]
    for run in summary["runs"]:
        if run["best_model"]:
            methods.append(
                policy_spec(
                    f"rl_final_s{run['seed']}", f"RL final (semente {run['seed']})", run["best_model"], cfg["algo"], cfg["obs"],
                    cfg["architecture"], cfg["reward"],
                )
            )
    return methods


def variant_methods(ctx: Context) -> List:
    """Variantes de RL da triagem e da ablação (só nos cenários principais de escala)."""
    from .controllers import policy_spec

    out = []
    scr = ctx.out / "screen" / "models.json"
    if scr.exists():
        for key, paths in read_json(scr).items():
            obs, reward = key.split("__")
            for j, p in enumerate(paths):
                if p:
                    label = f"triagem: {C.screen_label(obs, reward)}"
                    out.append(policy_spec(f"var_screen_{key}_s{j}", label, p, "maskable_ppo", obs, "local", reward))
    abl = ctx.out / "ablate" / "models.json"
    if abl.exists():
        dec = read_json(ctx.out / "ablate" / "decisions.json")
        for arch, paths in read_json(abl).items():
            for j, p in enumerate(paths):
                if p:
                    label = f"arquitetura: {C.ARCH_SHORT.get(arch, arch)}"
                    out.append(policy_spec(f"var_arch_{arch}_s{j}", label, p, dec["algo"], dec["obs"], arch, dec["reward"]))
    return out


def stage_evaluate(ctx: Context):
    from .evaluate import run_many

    out = ctx.stage_dir("evaluate")
    cache = ctx.cache_dir("evaluate")
    bank = final_test_bank(ctx.budget.test_episodes)
    methods = evaluation_methods(ctx)
    tasks = [(m, s) for m in methods for grp in bank.values() for s in grp]
    variant_eps = max(1, min(5, ctx.budget.test_episodes))
    for m in variant_methods(ctx):
        for g in (f"{x:.1f}x" for x in C.TEST_SCALES):
            tasks += [(m, s) for s in bank[g][:variant_eps]]
    ep_path = out / "episodes.jsonl"
    done = set()
    if ep_path.exists():
        for line in ep_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["method"], r["scenario"]))
    todo = [(m, s) for m, s in tasks if (m.name, s.name) not in done]
    series_key = bank["1.0x"][0].name
    log(f"evaluate: {len(tasks)} episódios ({len(todo)} a rodar) com {ctx.workers} processos")
    t0 = time.time()

    def progress(i, n, r):
        if "error" in r:
            log(f"evaluate: ERRO em {r['method']} / {r['scenario']}:\n{r['error'][-1500:]}")
            return
        series = r.pop("series", None)
        with open(ep_path, "a") as f:
            f.write(json.dumps(r, default=_json_default) + "\n")
        if series is not None:
            write_json(out / "series" / f"{r['method']}.json", series)
        if i % 25 == 0 or i == n:
            log(f"evaluate: {i}/{n} episódios ({time.time() - t0:.0f} s)")

    # séries temporais (fila e fases) só do primeiro cenário 1,0x
    series_tasks = [(m, s) for m, s in todo if s.name == series_key]
    other = [(m, s) for m, s in todo if s.name != series_key]
    run_many(series_tasks, cache, ctx.workers, progress, emissions=True, keep_series=True)
    run_many(other, cache, ctx.workers, progress, emissions=True)
    rows = [json.loads(line) for line in ep_path.read_text().splitlines()]
    missing = {(m.name, s.name) for m, s in tasks} - {(r["method"], r["scenario"]) for r in rows}
    if missing:
        raise RuntimeError(f"evaluate: {len(missing)} episódios falharam; rode de novo para tentar só os que faltam")
    write_csv(out / "episodes.csv", rows)
    ctx.mark_done("evaluate", {"episodes": len(rows)})


# ===========================================================================
# report
# ===========================================================================
def stage_report(ctx: Context):
    from .report import build_report

    build_report(ctx)
    ctx.mark_done("report")


STAGE_FUNCS = {
    "prepare": stage_prepare,
    "screen": stage_screen,
    "tune": stage_tune,
    "ablate": stage_ablate,
    "train": stage_train,
    "evaluate": stage_evaluate,
    "report": stage_report,
}


def run_stage(ctx: Context, stage: str):
    """Roda uma etapa (pula se já concluída, a menos de --force)."""
    ensure_protocol(ctx)
    if stage != "report" and ctx.done(stage):
        log(f"{stage}: já concluída (marcador DONE.json); use --force para refazer")
        return
    deps = {"screen": "prepare", "tune": "screen", "ablate": "tune", "train": "ablate", "evaluate": "train", "report": "evaluate"}
    dep = deps.get(stage)
    if dep and not (ctx.out / dep / "DONE.json").exists():
        raise SystemExit(f"a etapa {stage} precisa de {dep} concluída antes")
    t0 = time.time()
    log(f"===== {stage} (orçamento {ctx.budget.name}) =====")
    STAGE_FUNCS[stage](ctx)
    log(f"{stage}: concluída em {(time.time() - t0) / 60:.1f} min")
