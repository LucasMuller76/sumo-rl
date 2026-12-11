"""Treino de RL para os dois semáforos da Av. Unisinos (rede do repositório `networks`), de ponta a ponta.

Um comando roda tudo e retoma de onde parou:

    caffeinate -i .venv/bin/python experiments/train_unisinos_rl.py all --budget full

Etapas (cada uma grava um marcador e é pulada se já concluída):

    prepare   zonas, bancos de cenários, varredura de capacidade, ajuste dos baselines,
              escala das recompensas e benchmark de velocidade (imprime o tempo estimado)
    screen    triagem de observação (3) e recompensa (7) com o PPO padrão
    tune      Optuna para MaskablePPO e QR-DQN + revalidação do top-k com sementes novas
    ablate    arquiteturas: local, observação global, agente central
    train     configuração vencedora × várias sementes, melhor checkpoint pela validação
    evaluate  todos os métodos nos mesmos episódios de teste
    report    relatorio.pdf, tabelas (CSV/LaTeX) e figuras

Outros comandos:

    smoke     tudo com orçamento mínimo (~10 min no M5), para conferir a instalação e todos os caminhos do código
    all       todas as etapas em ordem
    render    abre o melhor modelo no sumo-gui (usa TraCI)

Opções: --budget smoke|standard|full, --workers N (padrão: todos os núcleos), --out DIR, --force.
Metodologia: experiments/unisinos_rl/METODOLOGIA.md. Uso: experiments/unisinos_rl/README.md.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


if __name__ == "__main__" and not (len(sys.argv) > 1 and sys.argv[1] == "render"):
    os.environ.setdefault("LIBSUMO_AS_TRACI", "1")  # antes de qualquer import do traci
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.unisinos_rl import config as C  # noqa: E402
from experiments.unisinos_rl.pipeline import STAGES, Context, log, read_json, run_stage  # noqa: E402


def ensure_cache_gitignore(out_root: Path):
    """Arquivos pesados ficam em _cache/, fora do git."""
    cache = out_root / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    gi = cache / ".gitignore"
    if not gi.exists():
        gi.write_text("# modelos, bancos do Optuna, tensorboard e simulações (pesados)\n*\n!.gitignore\n")


def render(args):
    """Roda o melhor modelo do treino final no sumo-gui."""
    from experiments.unisinos_rl.controllers import PolicyController
    from experiments.unisinos_rl.demand import Scenario
    from experiments.unisinos_rl.env import UnisinosEnv

    out = Path(args.out) / args.budget
    summary = read_json(out / "train" / "summary.json")
    cfg = summary["config"]
    if args.model:
        path = args.model
    else:
        best = min((r for r in summary["runs"] if r["best_model"]), key=lambda r: r["best_val"])
        path = best["best_model"]
    print(f"modelo: {path}")
    env = UnisinosEnv(obs_mode=cfg["obs"], reward=cfg["reward"], architecture=cfg["architecture"], mode="eval", use_gui=True)
    obs, _ = env.reset(options={"scenario": Scenario(name="render", scale=args.scale, seed=C.TEST_SEED_BASE)})
    ctrl = PolicyController({"path": path, "algo": cfg["algo"], "obs_mode": cfg["obs"], "architecture": cfg["architecture"]})
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(ctrl.act(env, obs))
        done = term or trunc
    print({k: v for k, v in info["episode_summary"].items() if k != "per_group"})
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=list(STAGES) + ["all", "smoke", "render"])
    parser.add_argument("--budget", choices=list(C.BUDGETS), default="standard")
    parser.add_argument("--workers", type=int, default=C.default_workers(), help="processos em paralelo (padrão: núcleos)")
    parser.add_argument("--out", default=str(C.DEFAULT_OUT))
    parser.add_argument("--force", action="store_true", help="refaz a etapa mesmo com marcador de concluída")
    parser.add_argument("--model", help="render: caminho de um modelo .zip (padrão: melhor semente do treino final)")
    parser.add_argument("--scale", type=float, default=1.0, help="render: escala da demanda")
    args = parser.parse_args()

    if args.command == "render":
        render(args)
        return
    budget = C.BUDGETS["smoke" if args.command == "smoke" else args.budget]
    out_root = Path(args.out)
    ensure_cache_gitignore(out_root)
    ctx = Context(budget=budget, out_root=out_root, workers=max(1, args.workers), force=args.force)
    stages = list(STAGES) if args.command in ("all", "smoke") else [args.command]
    log(f"orçamento {budget.name}, {ctx.workers} processos, saída em {ctx.out}")
    for stage in stages:
        run_stage(ctx, stage)
    if "report" in stages:
        log(f"relatório: {ctx.out / 'report' / 'relatorio.pdf'}")


if __name__ == "__main__":
    main()
