"""Ambiente da Av. Unisinos: subclasse do `SumoEnvironment` do SUMO-RL.

Pontos sobrescritos do SUMO-RL (e por quê):
- `_build_traffic_signals`: cria `UnisinosSignal` (transições, máscaras, sem trocar o programa "0").
- `_start_simulation`: monta o comando completo do SUMO. O original quebra caminhos
  com espaço (`additional_sumo_cmd.split()`) e junta `-b` num token só; aqui também
  entram as saídas de avaliação (tripinfo com não finalizados e não inseridos).
- `_sumo_step`: a cada segundo roda o sensor (subscriptions) e avança os sinais.
- `reset`/`step`: demanda nova por episódio (cenário), decisões síncronas a cada 5 s,
  recompensa integrada segundo a segundo, fim por tempo (treino) ou rede vazia (avaliação).

O módulo não importa torch (os workers de simulação ficam leves).
Defina LIBSUMO_AS_TRACI=1 antes de importar este módulo para usar o libsumo
(a entrada experiments/train_unisinos_rl.py já faz isso; o `render` usa TraCI por causa da GUI).
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import sumolib
import traci
from gymnasium import spaces

from sumo_rl.environment.env import LIBSUMO, SumoEnvironment
from sumo_rl.environment.observations import ObservationFunction

from . import config as C
from .demand import Demand, Scenario, build_demand, train_scenario
from .network import NetworkModel, load_network
from .sensing import REWARD_KEYS, Sensor
from .signals import UnisinosSignal


MAX_GROUPS = 4
MAX_EXITS = 3
MAX_LANES = 8
N_ACTIONS = 3  # leste tem 3 fases; o oeste (2) ganha 1 ação de preenchimento sempre mascarada
REWARD_SIGN = {"queue": -1.0, "delay": -1.0, "wait_sqrt": -1.0, "wait": -1.0, "speed": 1.0, "pressure": 1.0}


class UnisinosObservation(ObservationFunction):
    """Delegação ao ambiente (a observação depende do sensor e do outro semáforo)."""

    def __call__(self):
        """Observação local do semáforo."""
        return self.ts.env.local_features(self.ts.env.signal_index[self.ts.id])

    def observation_space(self):
        """Espaço da observação local."""
        n = self.ts.env.local_dim
        return spaces.Box(0.0, 1.5, shape=(n,), dtype=np.float32)


def local_dim(obs_mode: str) -> int:
    """Tamanho da observação local de um semáforo (sem o id do agente)."""
    phase = N_ACTIONS + 2 + 1  # one-hot, verde decorrido, pode trocar, verde máximo ativo
    if obs_mode == "sumo_rl":
        return N_ACTIONS + 1 + 2 * MAX_LANES
    if obs_mode == "zones":
        return MAX_GROUPS * 5 + MAX_EXITS + phase
    if obs_mode == "zones_coord":
        return MAX_GROUPS * 5 + MAX_EXITS + phase + N_ACTIONS + 1
    raise ValueError(obs_mode)


def agent_obs_dim(obs_mode: str, architecture: str) -> int:
    """Tamanho da observação de cada linha do VecEnv."""
    n_agents = 2
    d = local_dim(obs_mode)
    if architecture == "local":
        return d + n_agents
    if architecture == "global":
        return 2 * d + n_agents
    if architecture == "central":
        return 2 * d
    raise ValueError(architecture)


def agent_n_actions(architecture: str) -> int:
    """Ações por linha: 3 (com preenchimento) ou 3x3 = 9 no agente central (as 3 com o preenchimento do oeste
    ficam sempre mascaradas: 6 ações conjuntas válidas)."""
    return N_ACTIONS * N_ACTIONS if architecture == "central" else N_ACTIONS


class UnisinosEnv(SumoEnvironment):
    """Dois semáforos da Av. Unisinos com demanda estocástica, zonas e máscaras."""

    def __init__(
        self,
        obs_mode: str = "zones",
        reward: str = "queue",
        architecture: str = "local",
        mode: str = "train",
        run_seed: int = 0,
        copy_index: int = 0,
        stage: str = "train",
        workdir: Optional[str] = None,
        reward_scale: float = 1.0,
        gridlock_truncation: bool = True,
        use_gui: bool = False,
        horizon: int = C.DEMAND_HORIZON,
        eval_cap: int = C.EVAL_CAP,
    ):
        assert obs_mode in C.OBS_MODES and reward in C.REWARDS and architecture in C.ARCHITECTURES
        assert mode in ("train", "eval")
        self.model: NetworkModel = load_network()
        self.obs_mode = obs_mode
        self.reward_name = reward
        self.architecture = architecture
        self.mode = mode
        self.run_seed = int(run_seed)
        self.copy_index = int(copy_index)
        self.stage = stage
        self.reward_scale = float(reward_scale)
        self.gridlock_truncation = gridlock_truncation
        self.horizon = int(horizon)
        self.eval_cap = int(eval_cap)
        self.workdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="unisinos_rl_"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.signal_index = {s.id: i for i, s in enumerate(self.model.signals)}
        self.local_dim = local_dim(obs_mode)
        self.obs_dim = agent_obs_dim(obs_mode, architecture)
        self.n_actions = agent_n_actions(architecture)
        self.agent_observation_space = spaces.Box(0.0, 1.5, shape=(self.obs_dim,), dtype=np.float32)
        self.agent_action_space = spaces.Discrete(self.n_actions)
        self._native = False
        self._native_programs: Dict[str, str] = {}
        self._additional: List[str] = []
        self._outputs: Dict[str, str] = {}
        self._record = False
        self.train_episode = 0
        self.demand: Optional[Demand] = None
        self.sensor: Optional[Sensor] = None
        self.scenario: Optional[Scenario] = None
        super().__init__(
            net_file=str(C.NET_FILE),
            route_file=str(C.ROUTE_FILE),
            use_gui=use_gui,
            num_seconds=self.horizon,
            delta_time=C.DELTA_TIME,
            yellow_time=C.YELLOW_TIME,
            min_green=C.MIN_GREEN,
            max_green=C.MAX_GREEN,
            reward_fn=reward if reward == "diff-waiting-time" else (lambda ts: 0.0),
            observation_class=UnisinosObservation,
            add_system_info=False,
            add_per_agent_info=False,
            sumo_seed=0,
            sumo_warnings=False,
            time_to_teleport=-1,
            waiting_time_memory=C.WAITING_TIME_MEMORY,
            single_agent=False,
        )
        self.ts_ids = list(self.model.signal_ids)
        self.agents = ["central"] if architecture == "central" else list(self.ts_ids)

    # ------------------------------------------------------------------ SUMO-RL
    def _build_traffic_signals(self, conn):
        reward_fn = "diff-waiting-time" if self.reward_name == "diff-waiting-time" else (lambda ts: 0.0)
        self.traffic_signals = {
            s.id: UnisinosSignal(self, s, self.model, N_ACTIONS, self._native, reward_fn, conn) for s in self.model.signals
        }

    def _start_simulation(self):
        """Comando completo do SUMO (lista de argumentos: caminhos com espaço funcionam)."""
        cmd = [
            self._sumo_binary,
            "-n",
            self._net,
            "-r",
            str(self._route),
            "--begin",
            "0",
            "--seed",
            str(int(self.sumo_seed)),
            "--time-to-teleport",
            "-1",
            "--waiting-time-memory",
            str(C.WAITING_TIME_MEMORY),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
            "--duration-log.disable",
            "true",
        ]
        if self._additional:
            cmd += ["-a", ",".join(self._additional)]
        if self._outputs.get("tripinfo"):
            cmd += [
                "--tripinfo-output",
                self._outputs["tripinfo"],
                "--tripinfo-output.write-unfinished",
                "true",
                "--tripinfo-output.write-undeparted",
                "true",
            ]
        if self._outputs.get("statistics"):
            cmd += ["--statistic-output", self._outputs["statistics"]]
        if self._outputs.get("emissions"):
            cmd += ["--device.emissions.probability", "1"]
        if self.use_gui:
            cmd += ["--start", "--quit-on-end"]
        if LIBSUMO:
            traci.start(cmd)
            self.sumo = traci
        else:
            traci.start(cmd, label=self.label)
            self.sumo = traci.getConnection(self.label)

    def _sumo_step(self):
        self.sumo.simulationStep()
        self.sensor.update()
        now = self.sensor.time
        for ts in self.traffic_signals.values():
            ts.tick(now)
        if self._record:
            for i, ts in enumerate(self._signals):
                self.phase_series[i].append(ts.phase_of_state())

    # ------------------------------------------------------------------ episódios
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Novo episódio.

        options:
          scenario    Scenario (obrigatório em modo eval; no treino é sorteado)
          native      {id do semáforo: programID} para baselines nativos ("0" = atuado do Eduardo)
          additional  lista de arquivos adicionais (programas e detectores)
          outputs     {"tripinfo": caminho, "statistics": caminho, "emissions": bool}
          record      grava o estado das luzes a cada segundo
        """
        gym.Env.reset(self, seed=seed)
        options = options or {}
        if self.sumo is not None:
            self.close()
        scenario = options.get("scenario")
        if scenario is None:
            if self.mode == "eval":
                raise ValueError("modo eval exige options['scenario']")
            scenario = train_scenario(self.run_seed, self.copy_index, self.train_episode, self.stage)
            self.train_episode += 1
        self.scenario = scenario
        old_route = Path(self.demand.route_file) if self.demand is not None else None
        self.demand = build_demand(scenario, self.workdir)
        if self.mode == "train" and old_route is not None and old_route.parent == self.workdir and old_route != Path(self.demand.route_file):
            old_route.unlink(missing_ok=True)  # cada episódio de treino gera um .rou.xml novo; o anterior já foi lido
        self._route = str(self.demand.route_file)
        self.sumo_seed = scenario.sumo_seed
        self._native_programs = dict(options.get("native") or {})
        self._native = bool(self._native_programs)
        self._additional = [str(p) for p in options.get("additional", [])]
        self._outputs = {k: str(v) if not isinstance(v, bool) else v for k, v in (options.get("outputs") or {}).items()}
        self._record = bool(options.get("record", False))
        self.episode += 1
        self.metrics = []
        self._start_simulation()
        self.sensor = Sensor(self.model, self.sumo, self.demand.routes, self.demand.vehicle_route, self.demand.vehicle_depart)
        self._build_traffic_signals(self.sumo)
        self._signals = [self.traffic_signals[i] for i in self.model.signal_ids]
        self.vehicles = dict()
        if self._native:
            for tls_id, program in self._native_programs.items():
                if program != "0":
                    self.sumo.trafficlight.setProgram(tls_id, program)
                active = self.sumo.trafficlight.getProgram(tls_id)
                if active != program:
                    raise RuntimeError(f"programa ativo de {tls_id} é {active}, esperado {program}")
        now = self.sumo.simulation.getTime()
        for ts in self._signals:
            ts.initialize(now)
        self.phase_series = [[] for _ in self._signals]
        self.episode_costs = np.zeros((len(self._signals), len(REWARD_KEYS)))
        self.last_costs = np.zeros_like(self.episode_costs)
        self.episode_cost_steps = 0
        self.decisions = 0
        self.agent_returns = {a: 0.0 for a in self.agents}
        self.t_start = time.time()
        self.last_masks = self._compute_masks()
        return self._observations(), {"scenario": scenario.to_dict()}

    def step(self, actions: Optional[Dict[str, int]] = None):
        """Aplica as ações (se houver), avança 5 s e devolve (obs, recompensas, terminated, truncated, info)."""
        now = self.sumo.simulation.getTime()
        if not self._native and actions:
            self._apply(actions, now)
        for _ in range(self.delta_time):
            self._sumo_step()
        self.decisions += 1
        costs = self.sensor.pop_rewards()
        self.last_costs = costs
        self.episode_costs += costs
        self.episode_cost_steps += 1
        rewards = self._rewards(costs)
        for a, r in rewards.items():
            self.agent_returns[a] += r
        t = self.sensor.time
        terminated = truncated = False
        gridlock = self.sensor.no_move_seconds >= C.GRIDLOCK_SECONDS
        if self.mode == "train":
            truncated = t >= self.horizon or (self.gridlock_truncation and gridlock)
        else:
            if t >= self.horizon and self.sumo.simulation.getMinExpectedNumber() == 0:
                terminated = True
            elif t >= self.eval_cap:
                truncated = True
        self.last_masks = self._compute_masks()
        obs = self._observations()
        info = {"t": t}
        if terminated or truncated:
            info["episode_summary"] = self.episode_summary(gridlock_truncated=bool(self.mode == "train" and gridlock and t < self.horizon))
        return obs, rewards, terminated, truncated, info

    # ------------------------------------------------------------------ ações
    def phase_demand(self, tls_index: int) -> List[float]:
        """Demanda (veículos na zona + aguardando) servida por fase, sem contar o que a fase atual já serve."""
        ts = self._signals[tls_index]
        s = self.sensor
        out = []
        for k in range(ts.num_green_phases):
            d = 0.0
            for g, phases in zip(ts.group_ids, ts.group_phases):
                if k in phases and ts.green_phase not in phases:
                    d += s.n[g] + s.pend[g]
            out.append(d)
        return out

    def _compute_masks(self) -> Dict[str, np.ndarray]:
        calls = self.sensor.calls()
        per_tls = [ts.action_mask(calls) for ts in self._signals]
        if self.architecture == "central":
            return {"central": np.outer(per_tls[0], per_tls[1]).reshape(-1)}
        return {ts.id: m for ts, m in zip(self._signals, per_tls)}

    def action_masks(self) -> Dict[str, np.ndarray]:
        """Máscaras das ações válidas no instante atual, por agente."""
        return self.last_masks

    def tls_actions(self, actions: Dict[str, int]) -> Dict[str, int]:
        """Converte ações dos agentes em fases por semáforo (desfaz a ação conjunta do agente central)."""
        if self.architecture == "central":
            a = int(actions["central"])
            return {self.ts_ids[0]: a // N_ACTIONS, self.ts_ids[1]: a % N_ACTIONS}
        return {k: int(v) for k, v in actions.items()}

    def _apply(self, actions: Dict[str, int], now: float):
        calls = self.sensor.calls()
        for tls_id, a in self.tls_actions(actions).items():
            i = self.signal_index[tls_id]
            ts = self._signals[i]
            mask = ts.action_mask(calls)
            ts.apply(ts.resolve(a, mask, self.phase_demand(i)), now)

    # ------------------------------------------------------------------ observação e recompensa
    def local_features(self, i: int) -> np.ndarray:
        """Observação local do semáforo i (sem o id do agente)."""
        ts = self._signals[i]
        s = self.sensor
        calls = s.calls()
        feats: List[float] = []
        if self.obs_mode == "sumo_rl":
            onehot = [0.0] * N_ACTIONS
            onehot[ts.green_phase] = 1.0
            density, queue = s.lane_features(i)
            pad = MAX_LANES - len(density)
            feats = onehot + [1.0 if ts.can_switch() else 0.0] + density + [0.0] * pad + queue + [0.0] * pad
        else:
            for g in ts.group_ids:
                feats += s.group_features(g)
            feats += [0.0] * (5 * (MAX_GROUPS - len(ts.group_ids)))
            ex = s.exit_features(i)
            feats += ex + [0.0] * (MAX_EXITS - len(ex))
            feats += ts.phase_features() + [1.0 if ts.max_green_active(calls) else 0.0]
            if self.obs_mode == "zones_coord":
                other = self._signals[1 - i]
                onehot = [0.0] * N_ACTIONS
                onehot[other.green_phase] = 1.0
                feats += onehot + [min(1.0, other.green_elapsed / C.MAX_GREEN)]
        return np.asarray(feats, dtype=np.float32)

    def _observations(self) -> Dict[str, np.ndarray]:
        loc = [self.local_features(i) for i in range(len(self._signals))]
        if self.architecture == "central":
            return {"central": np.concatenate(loc)}
        out = {}
        for i, ts in enumerate(self._signals):
            agent_id = np.zeros(len(self._signals), dtype=np.float32)
            agent_id[i] = 1.0
            parts = [loc[i]]
            if self.architecture == "global":
                parts.append(loc[1 - i])
            parts.append(agent_id)
            out[ts.id] = np.concatenate(parts)
        return out

    def _rewards(self, costs: np.ndarray) -> Dict[str, float]:
        if self.reward_name == "diff-waiting-time":
            per_tls = [float(ts.compute_reward()) for ts in self._signals]
        else:
            k = REWARD_KEYS.index(self.reward_name)
            per_tls = [REWARD_SIGN[self.reward_name] * float(costs[i, k]) for i in range(len(self._signals))]
        per_tls = [r * self.reward_scale for r in per_tls]
        if self.architecture == "central":
            return {"central": float(sum(per_tls))}
        return {ts.id: r for ts, r in zip(self._signals, per_tls)}

    # ------------------------------------------------------------------ métricas
    def episode_summary(self, gridlock_truncated: bool = False) -> dict:
        """Resumo do episódio (sensor + custos por semáforo + estado das luzes)."""
        steps = max(1, self.episode_cost_steps)
        costs = self.episode_costs / steps
        out = {
            "scenario": self.scenario.name if self.scenario else "",
            "scale": self.scenario.scale if self.scenario else None,
            "t_end": float(self.sensor.time),
            "decisions": self.decisions,
            "gridlock_truncated": gridlock_truncated,
            "wall_s": time.time() - self.t_start,
            "switches": {ts.spec.label: ts.switches for ts in self._signals},
        }
        out.update(self.sensor.episode_metrics())
        for i, ts in enumerate(self._signals):
            for k, key in enumerate(REWARD_KEYS):
                out[f"cost_{key}_{ts.spec.label}"] = float(costs[i, k])
        return out

    def close(self):
        """Fecha a simulação (as saídas do SUMO são gravadas aqui)."""
        if self.sumo is None:
            return
        try:
            if not LIBSUMO:
                traci.switch(self.label)
            traci.close()
        finally:
            self.sumo = None
