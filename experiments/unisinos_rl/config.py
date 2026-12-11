"""Constantes do experimento: caminhos, temporização, sementes, cenários, orçamentos e protocolo.

Tudo o que define o experimento fica aqui, para que o protocolo pré-registrado
(protocol.json) seja gerado a partir de uma única fonte.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
NET_DIR = REPO_ROOT / "sumo_rl" / "nets" / "unisinos-networks"
NET_FILE = NET_DIR / "unisinos.net.xml"
ROUTE_FILE = NET_DIR / "unisinos.rou.xml"
SUMOCFG_FILE = NET_DIR / "unisinos.sumocfg"
DEFAULT_OUT = REPO_ROOT / "outputs" / "unisinos-networks-rl"

# --------------------------------------------------------------------------
# Temporização (FHWA Signal Timing Manual cap. 5; avenida a 50 km/h).
# Iguais para todos os controladores adaptativos (RL, Max-Pressure, LQF, SOTL, aleatório).
# --------------------------------------------------------------------------
DELTA_TIME = 5  # s entre decisões
YELLOW_TIME = 3  # s (o amarelo do Eduardo; ITE dá ~3,3 s a 50 km/h)
CLEARANCE_TIME = 1  # s de vermelho de limpeza, só para os movimentos que terminam
MIN_GREEN = 10  # s
MAX_GREEN = 60  # s (só vale com chamada numa fase conflitante)

# --------------------------------------------------------------------------
# Sensoriamento
# --------------------------------------------------------------------------
ZONE_LENGTH = 200.0  # m a montante de cada aproximação (como no RESCO)
EXIT_LENGTH = 50.0  # m a jusante de cada saída
VEHICLE_SPACE = 7.5  # m por veículo parado (5 m + 2,5 m de gap), para capacidades
HALT_SPEED = 0.1  # m/s (mesmo limiar do SUMO para "parado")
WAIT_SCALE = 60.0  # s: espera máxima comprimida por 1 - exp(-w/60)
PENDING_SCALE = 5.0  # veículos: aguardando inserção comprimido por 1 - exp(-n/5)
MIN_ORIGIN_LENGTH = 15.0  # m: origem em aresta menor que isso não comporta 2 carros

# --------------------------------------------------------------------------
# Episódios
# --------------------------------------------------------------------------
DEMAND_HORIZON = 3600  # s de demanda (partidas em U(0, 3600))
EVAL_CAP = 5400  # s: na avaliação a simulação segue até a rede esvaziar ou até este teto
GRIDLOCK_SECONDS = 300  # s sem nenhum movimento: trunca o episódio de treino (com bootstrap)
BASE_DEMAND = 2700  # veículos/h no arquivo do Eduardo
WAITING_TIME_MEMORY = 1000  # igual ao padrão do SUMO-RL (usado pela diff-waiting-time)

# --------------------------------------------------------------------------
# Sementes: faixas disjuntas de treino, validação e teste
# --------------------------------------------------------------------------
TRAIN_SEED_BASE = 1_000_000
VAL_SEED_BASE = 10_000
TEST_SEED_BASE = 20_000

# --------------------------------------------------------------------------
# Cenários de demanda
# --------------------------------------------------------------------------
TRAIN_SCALE_RANGE = (0.6, 1.3)
TRAIN_ROUTE_SIGMA = 0.25  # pesos por rota ~ LogNormal(0; 0,25)
VAL_SCALES = (0.8, 1.0, 1.2)
TEST_SCALES = (0.8, 1.0, 1.2)
STRESS_SCALE = 1.4
OD_SHIFT_SIGMA = 0.5

# --------------------------------------------------------------------------
# Paralelismo
# --------------------------------------------------------------------------
N_COPIES = 4  # cópias do SUMO por treino (8 linhas de agente). Fixo no ajuste e no treino final.

# --------------------------------------------------------------------------
# Opções de observação, recompensa e arquitetura (na ordem de simplicidade do protocolo)
# --------------------------------------------------------------------------
OBS_MODES = ("sumo_rl", "zones", "zones_coord")
OBS_LABELS = {
    "sumo_rl": "(a) SUMO-RL padrão: só as faixas controladas",
    "zones": "(b) zonas de 200 m com classificação por rota",
    "zones_coord": "(c) zonas + fase e tempo do outro semáforo",
}
REWARDS = ("queue", "delay", "wait_sqrt", "wait", "speed", "pressure", "diff-waiting-time")
REWARD_LABELS = {
    "queue": "fila (parados + aguardando inserção)",
    "delay": "atraso (1 - v/v_lim, + aguardando inserção)",
    "wait_sqrt": "espera^0,5 (Σ w^0,5)",
    "wait": "espera (Σ w)",
    "speed": "velocidade média normalizada",
    "pressure": "pressão (saída - entrada)",
    "diff-waiting-time": "diff-waiting-time (padrão do SUMO-RL)",
}
ARCHITECTURES = ("local", "global", "central")
ARCH_LABELS = {
    "local": "(A) descentralizado, observação local",
    "global": "(B) descentralizado, observação global",
    "central": "(C) agente central, ação conjunta",
}
# rótulos curtos (figuras e variantes)
OBS_SHORT = {"sumo_rl": "SUMO-RL", "zones": "zonas", "zones_coord": "zonas+coord."}
REWARD_SHORT = {
    "queue": "fila",
    "delay": "atraso",
    "wait_sqrt": "espera^0,5",
    "wait": "espera",
    "speed": "velocidade",
    "pressure": "pressão",
    "diff-waiting-time": "Δespera (SUMO-RL)",
}
ARCH_SHORT = {"local": "(A) local", "global": "(B) global", "central": "(C) central"}


def screen_label(obs: Optional[str], reward: Optional[str]) -> str:
    """Rótulo curto de uma configuração da triagem: "zonas / fila"."""
    return f"{OBS_SHORT.get(obs, obs)} / {REWARD_SHORT.get(reward, reward)}"


ALGORITHMS = ("maskable_ppo", "qrdqn")
ALGO_LABELS = {"maskable_ppo": "PPO com máscara", "qrdqn": "QR-DQN"}

# Agentes por cópia em cada arquitetura (linhas do VecEnv por cópia)
AGENTS_PER_COPY = {"local": 2, "global": 2, "central": 1}
DECISIONS_PER_HOUR = 3600 // DELTA_TIME


def steps_to_hours(steps: int, architecture: str = "local") -> float:
    """Converte passos do SB3 (linhas de agente) em horas simuladas somadas entre as cópias."""
    return steps / (AGENTS_PER_COPY[architecture] * DECISIONS_PER_HOUR)


def hours_to_steps(hours: float, architecture: str = "local") -> int:
    """Converte horas simuladas em passos do SB3 para a arquitetura dada."""
    return int(round(hours * AGENTS_PER_COPY[architecture] * DECISIONS_PER_HOUR))


# --------------------------------------------------------------------------
# Orçamentos (passos do SB3 na arquitetura local; as outras recebem as mesmas horas simuladas)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Budget:
    """Orçamento de cada etapa."""

    name: str
    baseline_trials: int  # trials do Optuna por baseline ajustável (prepare)
    capacity_scales: tuple  # varredura de capacidade (prepare)
    val_scales: tuple  # escalas da validação
    val_seeds: int  # sementes por escala na validação
    screen_seeds: int
    screen_steps: int
    screen_obs: tuple  # observações triadas
    screen_rewards: tuple  # recompensas triadas
    tune_trials: int  # por algoritmo
    tune_max_steps: int
    tune_top_k: int
    tune_reval_seeds: int
    ablate_seeds: int
    ablate_steps: int
    train_seeds: int
    train_steps: int
    test_episodes: int  # episódios por cenário de teste
    evals_per_run: int  # avaliações na validação ao longo de cada treino
    parallel_runs: int  # treinos (trials ou sementes) em paralelo

    def to_dict(self) -> dict:
        """Versão serializável."""
        return asdict(self)


BUDGETS = {
    "smoke": Budget(
        name="smoke",
        baseline_trials=2,
        capacity_scales=(1.0,),
        val_scales=(1.0,),
        val_seeds=1,
        screen_seeds=1,
        screen_steps=5_000,
        screen_obs=OBS_MODES,
        screen_rewards=("queue", "delay", "diff-waiting-time"),
        tune_trials=2,
        tune_max_steps=5_000,
        tune_top_k=1,
        tune_reval_seeds=1,
        ablate_seeds=1,
        ablate_steps=10_000,
        train_seeds=1,
        train_steps=10_000,
        test_episodes=1,
        evals_per_run=2,
        parallel_runs=1,
    ),
    "standard": Budget(
        name="standard",
        baseline_trials=60,
        capacity_scales=(0.6, 0.8, 1.0, 1.2, 1.4, 1.6),
        val_scales=VAL_SCALES,
        val_seeds=2,
        screen_seeds=2,
        screen_steps=300_000,
        screen_obs=OBS_MODES,
        screen_rewards=REWARDS,
        tune_trials=30,
        tune_max_steps=600_000,
        tune_top_k=2,
        tune_reval_seeds=2,
        ablate_seeds=3,
        ablate_steps=600_000,
        train_seeds=5,
        train_steps=1_000_000,
        test_episodes=10,
        evals_per_run=10,
        parallel_runs=2,
    ),
    "full": Budget(
        name="full",
        baseline_trials=150,
        capacity_scales=(0.6, 0.8, 1.0, 1.2, 1.4, 1.6),
        val_scales=VAL_SCALES,
        val_seeds=2,
        screen_seeds=3,
        screen_steps=500_000,
        screen_obs=OBS_MODES,
        screen_rewards=REWARDS,
        tune_trials=60,
        tune_max_steps=1_000_000,
        tune_top_k=3,
        tune_reval_seeds=3,
        ablate_seeds=5,
        ablate_steps=1_000_000,
        train_seeds=10,
        train_steps=2_000_000,
        test_episodes=20,
        evals_per_run=10,
        parallel_runs=2,
    ),
}

# Configuração da triagem: os hiperparâmetros do PPO do 4x4 do usuário
SCREEN_DEFAULT_REWARD = "queue"  # vencedora no 4x4; usada na triagem de observação
SCREEN_DEFAULT_OBS = "zones"  # usada se a triagem de observação for pulada (smoke)


# --------------------------------------------------------------------------
# Protocolo pré-registrado (gravado em protocol.json antes de qualquer resultado)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Protocol:
    """Regras de decisão fixadas antes dos resultados."""

    primary_metric: str = "mean_delay"
    primary_metric_definition: str = (
        "atraso médio por veículo = timeLoss + departDelay, sobre TODOS os veículos da demanda "
        "(inclusive não inseridos e não finalizados); demanda até 3600 s e simulação até esvaziar (teto 5400 s)"
    )
    tie_relative: float = 0.02
    tie_ci: float = 0.95
    tie_break_metric: str = "p95_wait"
    simplicity_orders: dict = field(
        default_factory=lambda: {
            "obs": list(OBS_MODES),
            "reward": list(REWARDS),
            "architecture": list(ARCHITECTURES),
            "algorithm": "menor dispersão entre sementes",
        }
    )
    selection_rule: str = (
        "1) vence o menor atraso médio na validação; 2) empate se a diferença relativa < 2% ou se o IC 95% "
        "(bootstrap pareado por episódio) da diferença contiver 0; 3) no empate vence o menor p95 da espera; "
        "4) persistindo o empate vence a opção mais simples (ordem da tabela); para algoritmos, a menor dispersão entre sementes"
    )
    test_usage: str = "o conjunto de teste só é usado na etapa evaluate, depois de todas as escolhas"
    rl_aggregate: str = "IQM das sementes com IC 95% por bootstrap estratificado (Agarwal et al. 2021)"
    baseline_aggregate: str = "média com IC 95% por bootstrap"
    paired_test: str = "Wilcoxon pareado (mesmos episódios) com correção de Holm; taxa de vitória; P(melhoria)"

    def to_dict(self) -> dict:
        """Versão serializável."""
        return asdict(self)


PROTOCOL = Protocol()


def default_workers() -> int:
    """Núcleos disponíveis (deixa 1 livre para o sistema)."""
    return max(1, (os.cpu_count() or 2) - 0)
