"""Métodos comparados: baselines nativos do SUMO, baselines em Python e políticas de RL.

Nativos (programas em arquivo adicional com id próprio; o programa "0" do Eduardo nunca é alterado):
  fixed_nominal   cópia estática do plano do Eduardo
  fixed_opt       tempo fixo com ciclo comum, divisão dos verdes e defasagem otimizados na validação
  actuated        o atuado do Eduardo, como está (programa "0")
  actuated_opt    atuado do SUMO com detectores próprios a montante, parâmetros otimizados
  delay_based     controlador delay-based do SUMO (Oertel & Wagner 2011), parâmetros otimizados

Python (mesmas zonas, mesma temporização e mesmas máscaras do RL):
  max_pressure    Varaiya (2013): fase de maior Σ(fila na entrada - ocupação da saída)
  lqf             fila mais longa primeiro
  sotl            Gershenson (2005), SOTL-platoon: troca quando κ ≥ θ, sem cortar pelotões pequenos
  random          ação válida aleatória (piso)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import config as C
from .network import NetworkModel, actuated_program_xml, delay_based_program_xml, load_network, nominal_program_xml, static_program_xml


@dataclass
class MethodSpec:
    """Um método avaliável."""

    name: str
    label: str
    kind: str  # "native" | "python" | "policy"
    family: str = "baseline"  # "baseline" | "rl"
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Versão serializável."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Parâmetros padrão dos baselines ajustáveis (pontos de partida do Optuna)
# ---------------------------------------------------------------------------
def default_fixed_opt(model: NetworkModel) -> dict:
    """Ciclo comum de 90 s com verdes proporcionais aos do Eduardo, sem defasagem."""
    out = {"cycle": 90.0, "offset": 0.0, "splits": {}}
    for s in model.signals:
        greens = [p.duration for p in s.program if p.state in s.green_states]
        total = sum(greens)
        out["splits"][s.id] = [g / total for g in greens]
    return out


def fixed_opt_greens(model: NetworkModel, cycle: float, splits: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Verdes de cada semáforo para um ciclo comum (verde mínimo 10 s; transições de 4 s)."""
    greens = {}
    for s in model.signals:
        lost = s.n_phases * (C.YELLOW_TIME + C.CLEARANCE_TIME)
        avail = max(cycle - lost, s.n_phases * C.MIN_GREEN)
        frac = np.asarray(splits[s.id], dtype=float)
        frac = frac / frac.sum()
        g = C.MIN_GREEN + frac * (avail - s.n_phases * C.MIN_GREEN)
        greens[s.id] = [round(float(x), 1) for x in g]
    return greens


DEFAULT_ACTUATED_OPT = {"detector_distance": 40.0, "max_gap": 3.0, "passing_time": 1.9, "min_green": 10.0, "max_green": 50.0}
DEFAULT_DELAY_BASED = {"detector_range": 100.0, "min_timeloss": 1.0, "min_green": 10.0, "max_green": 60.0}
DEFAULT_SOTL = {"theta": 40.0, "mu": 3}


def native_spec(name: str, params: Optional[dict] = None, model: Optional[NetworkModel] = None) -> MethodSpec:
    """MethodSpec de um baseline nativo, com o XML do programa já gerado."""
    model = model or load_network()
    ids = model.signal_ids
    if name == "actuated":
        return MethodSpec("actuated", "Atuado original (Eduardo)", "native", params={"programs": {i: "0" for i in ids}, "xml": None})
    if name == "fixed_nominal":
        xml = nominal_program_xml(model, "fixed_nominal")
        return MethodSpec(
            "fixed_nominal", "Tempo fixo nominal", "native", params={"programs": {i: "fixed_nominal" for i in ids}, "xml": xml}
        )
    if name == "fixed_opt":
        p = params or default_fixed_opt(model)
        greens = fixed_opt_greens(model, p["cycle"], p["splits"])
        offsets = {ids[0]: 0.0, ids[1]: float(p["offset"]) % float(p["cycle"])}
        xml = static_program_xml(model, "fixed_opt", greens, offsets)
        return MethodSpec(
            "fixed_opt",
            "Tempo fixo otimizado",
            "native",
            params={"programs": {i: "fixed_opt" for i in ids}, "xml": xml, "tuned": p, "greens": greens},
        )
    if name == "actuated_opt":
        p = {**DEFAULT_ACTUATED_OPT, **(params or {})}
        mins = {s.id: [p["min_green"]] * s.n_phases for s in model.signals}
        maxs = {s.id: [p["max_green"]] * s.n_phases for s in model.signals}
        xml = actuated_program_xml(model, "actuated_opt", mins, maxs, p["detector_distance"], p["max_gap"], p["passing_time"])
        return MethodSpec(
            "actuated_opt",
            "Atuado otimizado (detectores a montante)",
            "native",
            params={"programs": {i: "actuated_opt" for i in ids}, "xml": xml, "tuned": p},
        )
    if name == "delay_based":
        p = {**DEFAULT_DELAY_BASED, **(params or {})}
        mins = {s.id: [p["min_green"]] * s.n_phases for s in model.signals}
        maxs = {s.id: [p["max_green"]] * s.n_phases for s in model.signals}
        xml = delay_based_program_xml(model, "delay_based", mins, maxs, p["detector_range"], p["min_timeloss"])
        return MethodSpec(
            "delay_based", "Delay-based (SUMO)", "native", params={"programs": {i: "delay_based" for i in ids}, "xml": xml, "tuned": p}
        )
    raise ValueError(name)


def python_spec(name: str, params: Optional[dict] = None) -> MethodSpec:
    """MethodSpec de um baseline em Python."""
    labels = {"max_pressure": "Max-Pressure", "lqf": "Fila mais longa primeiro (LQF)", "sotl": "SOTL", "random": "Aleatório"}
    p = dict(params or {})
    if name == "sotl":
        p = {**DEFAULT_SOTL, **p}
    return MethodSpec(name, labels[name], "python", params={"controller": name, **p})


def policy_spec(name: str, label: str, path: str, algo: str, obs_mode: str, architecture: str, reward: str) -> MethodSpec:
    """MethodSpec de uma política treinada."""
    return MethodSpec(
        name,
        label,
        "policy",
        family="rl",
        params={"path": str(path), "algo": algo, "obs_mode": obs_mode, "architecture": architecture, "reward": reward},
    )


# ---------------------------------------------------------------------------
# Controladores em Python
# ---------------------------------------------------------------------------
class PythonController:
    """Base: decide a cada 5 s olhando o sensor e as máscaras do ambiente."""

    def __init__(self, params: dict, seed: int = 0):
        self.params = params
        self.rng = np.random.default_rng(seed)

    def reset(self, env):
        """Início do episódio."""
        self.env = env

    def act(self, env) -> Dict[str, int]:
        """Fase escolhida por semáforo (ações sempre válidas pela máscara)."""
        actions = {}
        for i, ts in enumerate(env._signals):
            mask = env.last_masks[ts.id]
            valid = [k for k in range(ts.num_green_phases) if mask[k]]
            actions[ts.id] = self.choose(env, i, ts, valid)
        return actions

    def choose(self, env, i, ts, valid) -> int:
        """Implementado pelas subclasses."""
        raise NotImplementedError

    @staticmethod
    def argmax_keep(scores: Dict[int, float], current: int) -> int:
        """Maior pontuação; empate mantém a fase atual (senão a de menor índice)."""
        best = max(scores.values())
        if current in scores and scores[current] >= best - 1e-9:
            return current
        return min(k for k, v in scores.items() if v >= best - 1e-9)


class MaxPressure(PythonController):
    """Max-Pressure (Varaiya 2013) com as zonas: Σ(parados + aguardando) - ocupação da saída de cada movimento."""

    def reset(self, env):
        super().reset(env)
        s = env.sensor
        self.group_exits = {}
        for g, grp in enumerate(env.model.groups):
            t = env.signal_index[grp.tls]
            self.group_exits[g] = [x for x in s.tls_exits[t] if s.exits[x][1] in grp.to_edges]

    def choose(self, env, i, ts, valid):
        s = env.sensor
        scores = {}
        for k in valid:
            p = 0.0
            for g, phases in zip(ts.group_ids, ts.group_phases):
                if k in phases:
                    q_out = sum(s.exit_n[x] for x in self.group_exits[g]) / max(1, len(self.group_exits[g]))
                    p += s.halt[g] + s.pend[g] - q_out
            scores[k] = p
        return self.argmax_keep(scores, ts.green_phase)


class LongestQueueFirst(PythonController):
    """Fase com a maior fila (parados + aguardando inserção)."""

    def choose(self, env, i, ts, valid):
        s = env.sensor
        scores = {k: sum(s.halt[g] + s.pend[g] for g, ph in zip(ts.group_ids, ts.group_phases) if k in ph) for k in valid}
        return self.argmax_keep(scores, ts.green_phase)


class SOTL(PythonController):
    """SOTL-platoon (Gershenson 2005) com as chamadas e máscaras do ambiente.

    κ acumula veículo-segundos nos grupos em vermelho. Com o verde mínimo cumprido e
    κ ≥ θ, troca para a fase de maior demanda, exceto se houver um pelotão pequeno
    (0 < n < µ) a menos de 25 m da retenção no verde. O verde máximo força a troca.
    """

    def reset(self, env):
        super().reset(env)
        self.kappa = [0.0] * len(env._signals)
        self.theta = float(self.params.get("theta", DEFAULT_SOTL["theta"]))
        self.mu = int(self.params.get("mu", DEFAULT_SOTL["mu"]))

    def act(self, env) -> Dict[str, int]:
        self.counts = env.sensor.pop_group_counts()
        return super().act(env)

    def choose(self, env, i, ts, valid):
        s = env.sensor
        for g, phases in zip(ts.group_ids, ts.group_phases):
            if ts.green_phase not in phases:
                self.kappa[i] += self.counts[g]
        demand = env.phase_demand(i)
        others = [k for k in valid if k != ts.green_phase]
        if ts.green_phase not in valid:  # verde máximo com chamada: troca obrigatória
            self.kappa[i] = 0.0
            return max(others, key=lambda k: (demand[k], -k))
        if not others or self.kappa[i] < self.theta:
            return ts.green_phase
        near_green = sum(s.near[g] for g, ph in zip(ts.group_ids, ts.group_phases) if ts.green_phase in ph)
        if 0 < near_green < self.mu:
            return ts.green_phase
        self.kappa[i] = 0.0
        return max(others, key=lambda k: (demand[k], -k))


class RandomController(PythonController):
    """Ação válida uniforme (piso)."""

    def choose(self, env, i, ts, valid):
        return int(self.rng.choice(valid))


PYTHON_CONTROLLERS = {"max_pressure": MaxPressure, "lqf": LongestQueueFirst, "sotl": SOTL, "random": RandomController}


class PolicyController:
    """Política do SB3 (MaskablePPO ou QR-DQN), determinística, com máscaras no PPO."""

    _cache: Dict[str, object] = {}

    def __init__(self, params: dict):
        self.params = params
        path = params["path"]
        if path not in PolicyController._cache:
            from .algorithms import load_model  # importa torch só aqui

            PolicyController._cache.clear()
            PolicyController._cache[path] = load_model(params["algo"], path)
        self.model = PolicyController._cache[path]
        self.masked = params["algo"] == "maskable_ppo"

    def reset(self, env):
        """Início do episódio."""

    def act(self, env, obs: Dict[str, np.ndarray]) -> Dict[str, int]:
        """Ações determinísticas para todas as linhas do ambiente."""
        rows = np.stack([obs[a] for a in env.agents])
        if self.masked:
            masks = np.stack([env.last_masks[a] for a in env.agents])
            acts, _ = self.model.predict(rows, deterministic=True, action_masks=masks)
        else:
            acts, _ = self.model.predict(rows, deterministic=True)
        return {a: int(x) for a, x in zip(env.agents, np.asarray(acts).reshape(-1))}


def write_native_files(method: MethodSpec, workdir: Path) -> List[str]:
    """Grava o XML do programa nativo (se houver) e devolve a lista de adicionais."""
    xml = method.params.get("xml")
    if not xml:
        return []
    path = Path(workdir) / f"{method.name}.add.xml"
    if not path.exists() or path.read_text() != xml:
        path.write_text(xml)
    return [str(path)]
