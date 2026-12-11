"""Sinal do SUMO-RL com transições realistas, chamadas e máscaras de ação.

Subclasse de `sumo_rl.environment.traffic_signal.TrafficSignal`. Diferenças:

- Nunca substitui o programa "0" do Eduardo. O SUMO-RL troca o programa ativo no
  lugar (setProgramLogic); como o programa dele é `actuated`, as fases novas ficam
  com minDur/maxDur inválidos e o libsumo trava no 1º passo (medido). Aqui as luzes
  são comandadas por estado (setRedYellowGreenState), que usa um programa próprio
  do SUMO ("online"); nos baselines nativos o sinal só observa.
- Troca de fase: amarelo de 3 s, 1 s de vermelho de limpeza só para os movimentos
  que terminam (os que continuam seguem verdes), depois o verde novo.
- Verde mínimo de 10 s; verde máximo de 60 s só com chamada conflitante.
- Máscara de ações: toda linha tem ao menos uma ação válida (linha toda falsa daria
  NaN no MaskablePPO). A ação extra de preenchimento do oeste nunca é válida.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
from gymnasium import spaces

from sumo_rl.environment.traffic_signal import TrafficSignal

from . import config as C
from .network import NetworkModel, Signal, transition_states


class UnisinosSignal(TrafficSignal):
    """Um semáforo da Av. Unisinos controlado pelo agente (ou só observado, em modo nativo)."""

    def __init__(
        self,
        env,
        spec: Signal,
        model: NetworkModel,
        n_actions: int,
        native: bool,
        reward_fn: Union[str, Callable],
        sumo,
    ):
        # Atributos usados antes do fim do __init__ do SUMO-RL (observation_fn e _build_phases)
        self.spec = spec
        self.model = model
        self.native = native
        self.n_actions = n_actions
        self.green_elapsed = 0
        self.schedule: List[Tuple[float, str]] = []
        self.current_state = spec.green_states[0]
        self.switches = 0
        super().__init__(
            env,
            spec.id,
            C.DELTA_TIME,
            C.YELLOW_TIME,
            C.MIN_GREEN,
            C.MAX_GREEN,
            False,
            0,
            reward_fn,
            None,
            sumo,
        )
        self.action_space = spaces.Discrete(n_actions)
        # grupos deste semáforo: índices globais e fases que servem cada um
        self.group_ids = list(spec.groups)
        self.group_phases = [set(model.groups[g].phases) for g in self.group_ids]

    # ------------------------------------------------------------------ SUMO-RL
    def _build_phases(self):
        """Substitui o do SUMO-RL: guarda as fases verdes e as transições, sem tocar no programa ativo."""
        self.green_states = list(self.spec.green_states)
        self.num_green_phases = len(self.green_states)
        self.green_phase = 0
        self.is_yellow = False
        self.time_since_last_phase_change = 0
        self.transitions = {}
        for i, a in enumerate(self.green_states):
            for j, b in enumerate(self.green_states):
                if i != j:
                    self.transitions[(i, j)] = transition_states(a, b)

    @property
    def time_to_act(self):
        """Decisões síncronas a cada 5 s (as transições duram 4 s < 5 s)."""
        return True

    def update(self):
        """Compatibilidade com o SUMO-RL: o avanço por segundo é feito em tick()."""

    # ---------------------------------------------------------------- controle
    def initialize(self, now: float):
        """Início do episódio: fase 0 verde (modo RL) ou leitura do programa nativo."""
        self.green_phase = 0
        self.green_elapsed = 0
        self.time_since_last_phase_change = 0
        self.schedule = []
        self.switches = 0
        self.is_yellow = False
        if self.native:
            self.current_state = self.sumo.trafficlight.getRedYellowGreenState(self.id)
        else:
            self._set_state(self.green_states[0])

    def _set_state(self, state: str):
        if state != self.current_state or not self.native:
            self.sumo.trafficlight.setRedYellowGreenState(self.id, state)
        self.current_state = state

    def tick(self, now: float):
        """Avança um segundo (chamado depois de cada simulationStep)."""
        if self.native:
            self.current_state = self.sumo.trafficlight.getRedYellowGreenState(self.id)
            return
        if self.schedule and self.schedule[0][0] <= now:
            _, state = self.schedule.pop(0)
            self._set_state(state)
            if not self.schedule:  # verde novo começou
                self.is_yellow = False
                self.green_elapsed = 0
                self.time_since_last_phase_change = 0
                return
        if not self.schedule:
            self.green_elapsed += 1
        self.time_since_last_phase_change += 1

    def apply(self, phase: int, now: float):
        """Aplica uma ação já validada: manter a fase ou iniciar a transição para outra."""
        phase = int(phase)
        if phase == self.green_phase or self.schedule:
            return
        yellow, clear = self.transitions[(self.green_phase, phase)]
        self._set_state(yellow)
        self.is_yellow = True
        self.schedule = [
            (now + C.YELLOW_TIME, clear),
            (now + C.YELLOW_TIME + C.CLEARANCE_TIME, self.green_states[phase]),
        ]
        self.green_phase = phase
        self.switches += 1

    # ----------------------------------------------------------------- máscara
    def calls(self, call_flags: Sequence[bool]) -> List[bool]:
        """Chamadas dos grupos deste semáforo (call_flags é global)."""
        return [bool(call_flags[g]) for g in self.group_ids]

    def conflicting_call(self, call_flags: Sequence[bool]) -> bool:
        """Há veículo esperando num grupo que a fase atual não serve."""
        return any(c and self.green_phase not in ph for c, ph in zip(self.calls(call_flags), self.group_phases))

    def max_green_active(self, call_flags: Sequence[bool]) -> bool:
        """Verde máximo atingido com chamada conflitante."""
        return self.green_elapsed >= C.MAX_GREEN and self.conflicting_call(call_flags)

    def can_switch(self) -> bool:
        """Verde mínimo cumprido."""
        return self.green_elapsed >= C.MIN_GREEN and not self.schedule

    def action_mask(self, call_flags: Sequence[bool]) -> np.ndarray:
        """Ações válidas (tamanho n_actions; ações de preenchimento sempre inválidas)."""
        mask = np.zeros(self.n_actions, dtype=bool)
        if not self.can_switch():
            mask[self.green_phase] = True
            return mask
        mask[: self.num_green_phases] = True
        if self.max_green_active(call_flags):
            mask[self.green_phase] = False
        return mask

    def resolve(self, action: int, mask: np.ndarray, phase_demand: Sequence[float]) -> int:
        """Ação inválida vira 'manter' (efeito idêntico no ambiente); no verde máximo,
        troca para a fase conflitante de maior demanda."""
        action = int(action)
        if 0 <= action < len(mask) and mask[action]:
            return action
        if mask[self.green_phase]:
            return self.green_phase
        valid = [k for k in range(self.num_green_phases) if mask[k]]
        return max(valid, key=lambda k: (phase_demand[k], -k))

    def phase_features(self) -> List[float]:
        """Fase atual (one-hot até n_actions), verde decorrido/máximo, pode trocar."""
        onehot = [0.0] * self.n_actions
        onehot[self.green_phase] = 1.0
        return onehot + [min(1.0, self.green_elapsed / C.MAX_GREEN), 1.0 if self.can_switch() else 0.0]

    def phase_of_state(self, state: Optional[str] = None) -> int:
        """Índice da fase verde cujo estado é `state` (-1 para amarelo/vermelho/outros)."""
        state = self.current_state if state is None else state
        try:
            return self.green_states.index(state)
        except ValueError:
            return -1
