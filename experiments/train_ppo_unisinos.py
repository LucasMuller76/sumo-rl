"""
PPO + SUMO-RL — Av. Unisinos (rede OSM)

Rede real da Av. Unisinos (São Leopoldo), extraída do OpenStreetMap, com 2
semáforos: 456990814 e joinedS_456990819_456990820. Arquivos em
sumo_rl/nets/unisinos-osm/ (copiados do repositório networks).

Um único PPO controla os dois semáforos (parameter sharing). Como eles têm
números diferentes de faixas e de fases verdes (2 e 3), o _common.make_env
iguala os espaços com padding (ver pad_heterogeneous) e o agent_indicator
injeta a identidade do semáforo na observação.

    python train_ppo_unisinos.py --show                 # ações aleatórias com GUI (sanity check)
    python train_ppo_unisinos.py --train [--seed N]     # treina uma semente (outputs/unisinos/ppo/seed_N/)
    python train_ppo_unisinos.py --evaluate             # avalia todas as sementes vs baselines
    python train_ppo_unisinos.py --render [--seed N]    # roda o modelo treinado com GUI

Para comparar com os outros algoritmos da mesma rede, rode
`python plot_compare.py --grid unisinos` depois de avaliar cada um.
"""

from __future__ import annotations

from pathlib import Path

import sumo_rl
from stable_baselines3 import PPO

import _common as common

# --------------------------------------------------------------------------
# Especificação do experimento
# --------------------------------------------------------------------------
_NETS = Path(sumo_rl.__file__).resolve().parent / "nets"

SPEC = common.ExperimentSpec(
    algo="PPO",
    short="ppo",
    grid_slug="unisinos",
    grid_label="Av. Unisinos (OSM)",
    model_slug="ppo_unisinos",
    net_file=_NETS / "unisinos-osm" / "unisinos.net.xml",
    route_file=_NETS / "unisinos-osm" / "unisinos.rou.xml",
)


# --------------------------------------------------------------------------
# Modelo (mesmos hiperparâmetros do train_ppo_2x2.py)
# --------------------------------------------------------------------------
def build_model(env, spec: common.ExperimentSpec) -> PPO:
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=spec.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": spec.net_arch},
        verbose=1,
        device="cpu",
    )


if __name__ == "__main__":
    common.run_cli(SPEC, PPO, common.make_default_train_fn(build_model))
