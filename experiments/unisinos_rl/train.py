"""Treino de uma configuração (algoritmo, hiperparâmetros, observação, recompensa, arquitetura, semente).

- Orçamento em horas simuladas: o agente central (1 linha por cópia) recebe as mesmas
  horas que os descentralizados com metade dos passos.
- Validação determinística periódica (validação = escalas × sementes 10 000+i,
  em paralelo) com relato ao Optuna (degraus do Hyperband em horas simuladas).
- Guarda o melhor checkpoint pela validação e o histórico (curva de aprendizado).
- Retomável: um treino com result.json é pulado.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import shutil
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import config as C
from .demand import Scenario


@dataclass
class RunConfig:
    """Uma execução de treino."""

    name: str
    algo: str
    hp: Dict[str, Any]
    obs_mode: str
    reward: str
    architecture: str
    seed: int
    total_hours: float
    stage: str
    run_dir: str
    val_scenarios: List[dict]
    n_copies: int = C.N_COPIES
    eval_points: int = 10
    eval_workers: int = 6
    reward_scale: float = 1.0

    def to_dict(self) -> dict:
        """Versão serializável."""
        return asdict(self)

    @property
    def total_steps(self) -> int:
        """Passos do SB3 para o orçamento em horas."""
        return C.hours_to_steps(self.total_hours, self.architecture)


def scenarios_from_dicts(items: Sequence[dict]) -> List[Scenario]:
    """Reconstrói cenários serializados."""
    return [Scenario(**d) for d in items]


def validate(model_path: str, cfg: RunConfig, workdir: Path) -> dict:
    """Avalia uma política salva nos cenários de validação (em paralelo)."""
    from .controllers import policy_spec
    from .evaluate import run_many

    spec = policy_spec(cfg.name, cfg.name, model_path, cfg.algo, cfg.obs_mode, cfg.architecture, cfg.reward)
    scenarios = scenarios_from_dicts(cfg.val_scenarios)
    workers = max(1, min(cfg.eval_workers, len(scenarios)))
    results = run_many([(spec, s) for s in scenarios], workdir, workers=workers, record=False)
    errors = [r for r in results if "error" in r]
    if errors:
        raise RuntimeError(f"erro na validação: {errors[0]['error'][-2000:]}")
    results.sort(key=lambda r: r["scenario"])
    delays = [r["mean_delay"] for r in results]
    return {
        "mean_delay": float(np.mean(delays)),
        "p95_wait": float(np.mean([r["p95_wait"] for r in results])),
        "per_episode": {r["scenario"]: {"mean_delay": r["mean_delay"], "p95_wait": r["p95_wait"], "hit_cap": r["hit_cap"]} for r in results},
        "hit_cap": int(sum(r["hit_cap"] for r in results)),
    }


def _callback_class():
    from stable_baselines3.common.callbacks import BaseCallback

    class ValidationCallback(BaseCallback):
        """Valida a cada fração do orçamento, relata ao Optuna e guarda o melhor checkpoint."""

        def __init__(self, cfg: RunConfig, trial=None):
            super().__init__()
            self.cfg = cfg
            self.trial = trial
            self.run_dir = Path(cfg.run_dir)
            self.every = max(1, cfg.total_steps // max(1, cfg.eval_points))
            self.next_eval = self.every
            self.history: List[dict] = []
            self.episodes: List[dict] = []
            self.best = math.inf
            self.pruned = False
            self.k = 0
            self.t0 = time.time()

        def _evaluate(self):
            self.k += 1
            path = self.run_dir / f"_eval_{self.k}.zip"
            self.model.save(str(path))
            res = validate(str(path), self.cfg, self.run_dir / "_val")
            hours = C.steps_to_hours(self.num_timesteps, self.cfg.architecture)
            entry = {
                "eval": self.k,
                "steps": int(self.num_timesteps),
                "hours": round(hours, 2),
                "mean_delay": res["mean_delay"],
                "p95_wait": res["p95_wait"],
                "hit_cap": res["hit_cap"],
                "wall_s": round(time.time() - self.t0, 1),
                "per_episode": res["per_episode"],
            }
            self.history.append(entry)
            if res["mean_delay"] < self.best:
                self.best = res["mean_delay"]
                shutil.copy(path, self.run_dir / "best_model.zip")
            path.unlink(missing_ok=True)
            print(
                f"[{self.cfg.name}] {hours:7.1f} h  atraso val {res['mean_delay']:8.2f} s  p95 espera {res['p95_wait']:8.1f} s"
                f"  ({entry['wall_s']:.0f} s)",
                flush=True,
            )
            if self.trial is not None:
                self.trial.report(res["mean_delay"], step=int(round(hours)))
                if self.trial.should_prune():
                    self.pruned = True
                    return False
            return True

        def _on_step(self) -> bool:
            per_copy = C.AGENTS_PER_COPY[self.cfg.architecture]
            for i, (info, done) in enumerate(zip(self.locals.get("infos", []), self.locals.get("dones", []))):
                if done and i % per_copy == 0 and "unisinos" in info:
                    s = info["unisinos"]
                    self.episodes.append(
                        {
                            "hours": round(C.steps_to_hours(self.num_timesteps, self.cfg.architecture), 2),
                            "scale": s.get("scale"),
                            "queue_mean": s.get("queue_mean"),
                            "gridlock_truncated": s.get("gridlock_truncated"),
                            "return": info["episode"]["r"],
                        }
                    )
            if self.num_timesteps >= self.next_eval:
                self.next_eval += self.every
                return self._evaluate()
            return True

    return ValidationCallback


def train_run(cfg: RunConfig, trial=None) -> dict:
    """Treina uma configuração e devolve o resultado (também gravado em result.json)."""
    import torch

    torch.set_num_threads(1)
    from .algorithms import make_model, wrap_env
    from .vecenv import make_vec_env

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
    t0 = time.time()
    venv = make_vec_env(
        cfg.n_copies, cfg.obs_mode, cfg.reward, cfg.architecture, cfg.seed, cfg.stage, str(run_dir / "_sim"), cfg.reward_scale
    )
    env = wrap_env(cfg.algo, venv, cfg.hp["gamma"])
    callback = _callback_class()(cfg, trial)
    status = "complete"
    try:
        model = make_model(cfg.algo, cfg.hp, env, seed=cfg.seed, tensorboard_log=str(run_dir / "tb"))
        model.learn(total_timesteps=cfg.total_steps, callback=callback, tb_log_name="run")
        if callback.pruned:
            status = "pruned"
        elif not callback.history or callback.history[-1]["steps"] < cfg.total_steps - callback.every // 2:
            callback._evaluate()
        model.save(str(run_dir / "final_model.zip"))
        from stable_baselines3.common.vec_env import VecNormalize

        if isinstance(env, VecNormalize):
            env.save(str(run_dir / "vecnormalize.pkl"))
    finally:
        env.close()
        shutil.rmtree(run_dir / "_sim", ignore_errors=True)
        shutil.rmtree(run_dir / "_val", ignore_errors=True)
    hist = callback.history
    last = [h["mean_delay"] for h in hist[-2:]] or [math.inf]
    result = {
        "name": cfg.name,
        "status": status,
        "objective": float(np.mean(last)),
        "best": float(callback.best),
        "best_model": str(run_dir / "best_model.zip") if (run_dir / "best_model.zip").exists() else None,
        "history": hist,
        "episodes": callback.episodes,
        "wall_s": round(time.time() - t0, 1),
        "config": cfg.to_dict(),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def load_result(run_dir: Path) -> Optional[dict]:
    """Resultado gravado de um treino (ou None)."""
    p = Path(run_dir) / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def _run_entry(cfg_dict: dict, log_path: str):
    os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
    import sys

    with open(log_path, "a", buffering=1) as log:
        sys.stdout = log
        sys.stderr = log
        try:
            train_run(RunConfig(**cfg_dict))
        except Exception:
            traceback.print_exc()
            raise


def run_parallel(configs: Sequence[RunConfig], parallel: int, label: str = "", attempts: int = 2) -> List[dict]:
    """Roda vários treinos em processos separados (no máximo `parallel` ao mesmo tempo).

    Retomável (treinos com result.json são pulados) e com `attempts` tentativas por treino,
    para que uma falha esporádica não pare um run longo sem supervisão.
    """
    pending = [c for c in configs if load_result(Path(c.run_dir)) is None]
    done = len(configs) - len(pending)
    if done:
        print(f"{label}: {done} treinos já concluídos, pulando", flush=True)
    ctx = mp.get_context("spawn")
    running: List[tuple] = []
    tries: Dict[str, int] = {}
    t0 = time.time()
    while pending or running:
        while pending and len(running) < max(1, parallel):
            cfg = pending.pop(0)
            Path(cfg.run_dir).mkdir(parents=True, exist_ok=True)
            log = str(Path(cfg.run_dir) / "train.log")
            p = ctx.Process(target=_run_entry, args=(cfg.to_dict(), log), daemon=False)
            p.start()
            running.append((p, cfg))
            tries[cfg.name] = tries.get(cfg.name, 0) + 1
            print(f"{label}: iniciado {cfg.name} (log em {log})", flush=True)
        time.sleep(2.0)
        still = []
        for p, cfg in running:
            if p.is_alive():
                still.append((p, cfg))
                continue
            p.join()
            res = load_result(Path(cfg.run_dir))
            if p.exitcode != 0 or res is None:
                again = tries[cfg.name] < attempts
                print(f"{label}: FALHOU {cfg.name} (código {p.exitcode}); veja {cfg.run_dir}/train.log"
                      + ("; tentando de novo" if again else ""), flush=True)
                if again:
                    pending.append(cfg)
            else:
                print(
                    f"{label}: concluído {cfg.name}: objetivo {res['objective']:.2f} s ({res['wall_s']:.0f} s)"
                    f"  [{time.time() - t0:.0f} s desde o início]",
                    flush=True,
                )
        running = still
    out = []
    for c in configs:
        res = load_result(Path(c.run_dir))
        if res is None:
            raise RuntimeError(f"treino {c.name} não terminou; veja {c.run_dir}/train.log")
        out.append(res)
    return out
