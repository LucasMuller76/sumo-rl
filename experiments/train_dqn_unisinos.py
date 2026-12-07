"""
DQN + SUMO-RL — Av. Unisinos (rede OSM)

Rede real da Av. Unisinos (São Leopoldo), extraída do OpenStreetMap, com 2
semáforos: 456990814 e joinedS_456990819_456990820. Arquivos em
sumo_rl/nets/unisinos-osm/ (copiados do repositório networks).

Um único DQN controla os dois semáforos (parameter sharing). Como eles têm
números diferentes de faixas e de fases verdes (2 e 3), o _common.make_env
iguala os espaços com padding (ver pad_heterogeneous) e o agent_indicator
injeta a identidade do semáforo na observação.

    python train_dqn_unisinos.py --show                 # ações aleatórias com GUI (sanity check)
    python train_dqn_unisinos.py --train [--seed N]     # treina uma semente (outputs/unisinos/dqn/seed_N/)
    python train_dqn_unisinos.py --evaluate             # avalia todas as sementes vs baselines
    python train_dqn_unisinos.py --render [--seed N]    # roda o modelo treinado com GUI

Para comparar com os outros algoritmos da mesma rede, rode
`python plot_compare.py --grid unisinos` depois de avaliar cada um.
"""

from __future__ import annotations

from pathlib import Path

import sumo_rl
from stable_baselines3 import DQN

import _common as common

# --------------------------------------------------------------------------
# Especificação do experimento
# --------------------------------------------------------------------------
_NETS = Path(sumo_rl.__file__).resolve().parent / "nets"

SPEC = common.ExperimentSpec(
    algo="DQN",
    short="dqn",
    grid_slug="unisinos",
    grid_label="Av. Unisinos (OSM)",
    model_slug="dqn_unisinos",
    net_file=_NETS / "unisinos-osm" / "unisinos.net.xml",
    route_file=_NETS / "unisinos-osm" / "unisinos.rou.xml",
)


# --------------------------------------------------------------------------
# Modelo (mesmos hiperparâmetros do train_dqn_2x2.py)
# --------------------------------------------------------------------------
def build_model(env, spec: common.ExperimentSpec) -> DQN:
    return DQN(
        "MlpPolicy",
        env,
        learning_rate=5e-4,
        buffer_size=100_000,
        learning_starts=10_000,
        batch_size=128,
        tau=1.0,
        gamma=spec.gamma,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=2_000,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        exploration_fraction=0.20,
        policy_kwargs={"net_arch": spec.net_arch},
        verbose=1,
        device="cpu",  # rede pequena: CPU é mais rápida que GPU aqui
    )


if __name__ == "__main__":
    common.run_cli(SPEC, DQN, common.make_default_train_fn(build_model))
