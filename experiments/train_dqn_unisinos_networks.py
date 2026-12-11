"""
DQN + SUMO-RL — Av. Unisinos, versão do repositório `networks`

Rede e demanda copiadas como estão do repositório `networks` (origin/main
66c7c42, 10/12/2026) para sumo_rl/nets/unisinos-networks/. É a rede montada
no netedit, com demanda de 2700 veículos/h (carro, moto, ônibus, caminhão).
Para a rede reconstruída do OSM, use train_dqn_unisinos.py.

Dois semáforos, 1 agente cada:

    456990814                     cruzamento oeste (2 fases verdes)
    joinedS_456990819_456990820   cruzamento leste (3 fases verdes)

Um único DQN controla os dois (parameter sharing). Como as observações têm
tamanhos 19 e 20 e as ações 2 e 3, o _common.make_env iguala os espaços com
padding (ver pad_heterogeneous) e o agent_indicator injeta a identidade do
cruzamento na observação.

Cuidado ao comparar: os semáforos da rede são `actuated`, então o baseline
"Fixed-Time" aqui é o programa atuado original, não tempo fixo. E as rotas
têm horários fixos: entre episódios só muda o comportamento dos motoristas.

    python train_dqn_unisinos_networks.py --show                 # ações aleatórias com GUI (sanity check)
    python train_dqn_unisinos_networks.py --train [--seed N]     # treina uma semente (outputs/unisinos-networks/dqn/seed_N/)
    python train_dqn_unisinos_networks.py --evaluate             # avalia todas as sementes vs baselines
    python train_dqn_unisinos_networks.py --render [--seed N]    # roda o modelo treinado com GUI

Para comparar com os outros algoritmos da mesma rede, rode
`python plot_compare.py --grid unisinos-networks` depois de avaliar cada um.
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
    grid_slug="unisinos-networks",
    grid_label="Av. Unisinos (networks)",
    model_slug="dqn_unisinos_networks",
    net_file=_NETS / "unisinos-networks" / "unisinos.net.xml",
    route_file=_NETS / "unisinos-networks" / "unisinos.rou.xml",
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
