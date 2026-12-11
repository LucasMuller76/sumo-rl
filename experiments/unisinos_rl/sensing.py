"""Sensor por subscriptions do libsumo: fonte única da observação, das recompensas, dos baselines e das métricas por aproximação.

A cada segundo simulado:
- assina os veículos que acabaram de entrar (posição, faixa, velocidade, limite, índice da rota);
- classifica cada veículo no grupo do movimento que fará na próxima passagem por
  uma aproximação dentro da zona (cache por (rota, índice));
- conta os veículos aguardando inserção na zona de onde vão nascer;
- mede a espera DENTRO da zona (a espera acumulada do SUMO carrega a espera do
  semáforo anterior, por isso não serve);
- acumula, por semáforo, os custos candidatos a recompensa e, por grupo, o atraso
  e os veículos servidos (atraso por aproximação).
Medido no M5: 1,23 s por hora simulada (0,73 s sem rastreio).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from .network import NetworkModel


try:  # funciona com traci e com libsumo-como-traci
    from traci import constants as tc
except ImportError:  # pragma: no cover
    import libsumo.constants as tc  # type: ignore


VARS = (tc.VAR_LANE_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED, tc.VAR_ALLOWED_SPEED, tc.VAR_ROUTE_INDEX)
REWARD_KEYS = ("queue", "delay", "wait_sqrt", "wait", "speed", "pressure")
NEAR_DISTANCE = 25.0  # m: veículos "perto da retenção" (SOTL, Gershenson 2005)


class Sensor:
    """Estado das zonas, atualizado a cada segundo."""

    def __init__(self, model: NetworkModel, conn, routes: Sequence[Tuple[str, ...]], vehicle_route: Dict[str, int], vehicle_depart: Dict[str, float]):
        self.model = model
        self.conn = conn
        self.routes = list(routes)
        self.vehicle_route = dict(vehicle_route)
        self.vehicle_depart = dict(vehicle_depart)
        self.G = len(model.groups)
        self.signal_ids = model.signal_ids
        self.tls_groups = [list(s.groups) for s in model.signals]
        # saídas globais (semáforo, aresta)
        self.exits: List[Tuple[int, str]] = []
        for i, s in enumerate(model.signals):
            for ex in s.exits:
                self.exits.append((i, ex))
        self.tls_exits = [[x for x, (i, _) in enumerate(self.exits) if i == t] for t in range(len(model.signals))]
        self.exit_capacity = [model.signals[i].exit_capacity[model.signals[i].exits.index(ex)] for i, ex in self.exits]
        self.exit_index: Dict[str, List[Tuple[int, float, float]]] = {}
        for x, (_, ex) in enumerate(self.exits):
            for edge, (a, b) in model.exit_zones[ex].items():
                self.exit_index.setdefault(edge, []).append((x, a, b))
        # faixas controladas (observação no estilo do SUMO-RL)
        self.lanes: List[str] = []
        for s in model.signals:
            self.lanes.extend(s.controlled_lanes)
        self.lane_index = {ln: i for i, ln in enumerate(self.lanes)}
        self.tls_lanes = []
        k = 0
        for s in model.signals:
            self.tls_lanes.append(list(range(k, k + len(s.controlled_lanes))))
            k += len(s.controlled_lanes)
        self.lane_edge = model.lane_edge
        self.internal_node = model.internal_node
        self.tls_nodes = model.tls_nodes
        self.edge_length = model.edge_length
        self.cache: Dict[Tuple[int, int], Tuple[int, float, float]] = {}
        self.vstate: Dict[str, list] = {}  # veículo -> [grupo, espera na zona]
        self.time = 0.0
        self.reset_snapshot()
        n_tls = len(model.signals)
        self.acc = np.zeros((n_tls, len(REWARD_KEYS)))
        self.acc_steps = 0
        self.group_count_acc = np.zeros(self.G)  # veículo-segundos por grupo (SOTL)
        # métricas do episódio
        self.group_delay = np.zeros(self.G)  # veículo-segundos de atraso na zona
        self.group_wait = np.zeros(self.G)  # veículo-segundos parado na zona (inclui aguardando inserção)
        self.group_served = np.zeros(self.G)
        self.queue_series: List[float] = []
        self.network_series: List[int] = []
        self.pending_series: List[int] = []
        self.no_move_seconds = 0
        self.max_no_move = 0
        self.arrived_by_horizon = 0
        self.backlog_at_horizon: Optional[int] = None
        self.arrived = 0

    # ------------------------------------------------------------------
    def reset_snapshot(self):
        """Zera o retrato do segundo atual."""
        G, X, L = self.G, len(self.exits), len(self.lanes)
        self.n = [0] * G
        self.halt = [0] * G
        self.pend = [0] * G
        self.near = [0] * G
        self.wait_max = [0.0] * G
        self.speed_sum = [0.0] * G
        self.delay_sum = [0.0] * G
        self.wait_sum = [0.0] * G
        self.wait_sqrt_sum = [0.0] * G
        self.exit_n = [0] * X
        self.lane_n = [0] * L
        self.lane_halt = [0] * L
        self.n_network = 0
        self.n_pending = 0

    def _route_id(self, vid: str) -> int:
        rid = self.vehicle_route.get(vid)
        if rid is None:  # veículo fora da tabela (não deveria acontecer): registra a rota do SUMO
            edges = tuple(self.conn.vehicle.getRoute(vid))
            self.routes.append(edges)
            rid = len(self.routes) - 1
            self.vehicle_route[vid] = rid
            self.vehicle_depart.setdefault(vid, self.time)
        return rid

    def _classify(self, rid: int, ri: int) -> Tuple[int, float, float]:
        key = (rid, ri)
        hit = self.cache.get(key)
        if hit is None:
            route = self.routes[rid]
            g, start = self.model.classify(route, ri)
            dist_after = 0.0
            if g >= 0:
                approach = self.model.groups[g].approach
                k = ri
                while k < len(route) and route[k] != approach:
                    k += 1
                dist_after = sum(self.edge_length[route[j]] for j in range(ri + 1, k + 1))
            hit = (g, start, dist_after)
            self.cache[key] = hit
        return hit

    # ------------------------------------------------------------------
    def update(self):
        """Lê o estado após um simulationStep."""
        conn = self.conn
        sim = conn.simulation
        for vid in sim.getDepartedIDList():
            conn.vehicle.subscribe(vid, VARS)
        res = conn.vehicle.getAllSubscriptionResults()
        pending = sim.getPendingVehicles()
        self.arrived += sim.getArrivedNumber()
        t = sim.getTime()
        self.time = t
        self.reset_snapshot()
        n, halt, pend, near = self.n, self.halt, self.pend, self.near
        wait_max, speed_sum, delay_sum, wait_sum, wait_sqrt_sum = (
            self.wait_max,
            self.speed_sum,
            self.delay_sum,
            self.wait_sum,
            self.wait_sqrt_sum,
        )
        exit_n, lane_n, lane_halt = self.exit_n, self.lane_n, self.lane_halt
        lane_edge, internal_node, tls_nodes = self.lane_edge, self.internal_node, self.tls_nodes
        exit_index, lane_index, edge_length = self.exit_index, self.lane_index, self.edge_length
        vstate_old, vstate = self.vstate, {}
        served = self.group_served
        moved_in_zone = False
        any_in_zone = False
        HALT = C.HALT_SPEED
        for vid, r in res.items():
            lane = r[tc.VAR_LANE_ID]
            v = r[tc.VAR_SPEED]
            pos = r[tc.VAR_LANEPOSITION]
            edge = lane_edge.get(lane)
            if edge is None:
                continue
            g = -1
            if edge[0] == ":":
                # faixa interna: no nó de um semáforo o veículo já passou a retenção;
                # noutro nó ele está no fim da aresta route[índice] (o índice só avança na aresta seguinte)
                if internal_node.get(edge) not in tls_nodes:
                    rid = self._route_id(vid)
                    ri = r[tc.VAR_ROUTE_INDEX]
                    g, start, dist_after = self._classify(rid, ri)
                    if g >= 0:
                        pos = edge_length[self.routes[rid][ri]]
                        if pos < start:
                            g = -1
                        else:
                            dist = dist_after
            else:
                li = lane_index.get(lane)
                if li is not None:
                    lane_n[li] += 1
                    if v < HALT:
                        lane_halt[li] += 1
                hits = exit_index.get(edge)
                if hits is not None:
                    for x, a, b in hits:
                        if a <= pos <= b:
                            exit_n[x] += 1
                rid = self._route_id(vid)
                g, start, dist_after = self._classify(rid, r[tc.VAR_ROUTE_INDEX])
                if g >= 0 and pos < start:
                    g = -1
                if g >= 0:
                    dist = edge_length[edge] - pos + dist_after
            old = vstate_old.get(vid)
            if old is not None and old[0] != g and old[0] >= 0:
                served[old[0]] += 1
            if g < 0:
                continue
            any_in_zone = True
            st = old if (old is not None and old[0] == g) else [g, 0.0]
            halted = v < HALT
            if halted:
                st[1] += 1.0
            else:
                moved_in_zone = True
            vstate[vid] = st
            vmax = r[tc.VAR_ALLOWED_SPEED]
            ratio = v / vmax if vmax > 0 else 1.0
            if ratio > 1.0:
                ratio = 1.0
            w = st[1]
            n[g] += 1
            if halted:
                halt[g] += 1
            if dist <= NEAR_DISTANCE:
                near[g] += 1
            speed_sum[g] += ratio
            delay_sum[g] += 1.0 - ratio
            wait_sum[g] += w
            wait_sqrt_sum[g] += math.sqrt(w)
            if w > wait_max[g]:
                wait_max[g] = w
        # veículos que saíram da rede estando numa zona (não deveria ocorrer) contam como servidos
        for vid, old in vstate_old.items():
            if vid not in res and old[0] >= 0:
                served[old[0]] += 1
        self.vstate = vstate
        # aguardando inserção: contam na zona de onde vão nascer
        depart = self.vehicle_depart
        for vid in pending:
            rid = self._route_id(vid)
            g, _, _ = self._classify(rid, 0)
            if g < 0:
                continue
            any_in_zone = True
            w = max(0.0, t - depart.get(vid, t))
            pend[g] += 1
            delay_sum[g] += 1.0
            wait_sum[g] += w
            wait_sqrt_sum[g] += math.sqrt(w)
            if w > wait_max[g]:
                wait_max[g] = w
        self.n_network = len(res)
        self.n_pending = len(pending)
        # custos por semáforo (média no intervalo da decisão)
        for i, groups in enumerate(self.tls_groups):
            q = d = ws = w1 = sp = cnt = 0.0
            for g in groups:
                q += halt[g] + pend[g]
                d += delay_sum[g]
                ws += wait_sqrt_sum[g]
                w1 += wait_sum[g]
                sp += speed_sum[g]
                cnt += n[g] + pend[g]
            out = sum(exit_n[x] for x in self.tls_exits[i])
            row = self.acc[i]
            row[0] += q
            row[1] += d
            row[2] += ws
            row[3] += w1
            row[4] += sp / cnt if cnt > 0 else 1.0
            row[5] += out - cnt
        self.acc_steps += 1
        for g in range(self.G):
            self.group_count_acc[g] += n[g] + pend[g]
            self.group_delay[g] += delay_sum[g]
            self.group_wait[g] += halt[g] + pend[g]
        # séries e travamento
        self.queue_series.append(float(sum(halt) + sum(pend)))
        self.network_series.append(self.n_network)
        self.pending_series.append(self.n_pending)
        if any_in_zone and not moved_in_zone:
            self.no_move_seconds += 1
            self.max_no_move = max(self.max_no_move, self.no_move_seconds)
        else:
            self.no_move_seconds = 0
        if self.backlog_at_horizon is None and t >= C.DEMAND_HORIZON:
            self.backlog_at_horizon = self.n_network + self.n_pending
            self.arrived_by_horizon = self.arrived

    # ------------------------------------------------------------------
    def pop_rewards(self) -> np.ndarray:
        """Custos médios por semáforo desde a última decisão; zera os acumuladores.

        Colunas (REWARD_KEYS): fila, atraso, Σw^0,5, Σw, velocidade média, pressão.
        """
        steps = max(1, self.acc_steps)
        out = self.acc / steps
        self.acc[:] = 0.0
        self.acc_steps = 0
        return out

    def pop_group_counts(self) -> np.ndarray:
        """Veículo-segundos por grupo desde a última chamada (usado pelo SOTL)."""
        out = self.group_count_acc.copy()
        self.group_count_acc[:] = 0.0
        return out

    def calls(self) -> List[bool]:
        """Chamada = veículo na zona do grupo ou aguardando inserção nela."""
        return [(self.n[g] + self.pend[g]) > 0 for g in range(self.G)]

    def group_features(self, g: int) -> List[float]:
        """5 atributos por grupo, ~[0, 1]."""
        cap = self.model.groups[g].capacity
        n = self.n[g]
        mean_speed = self.speed_sum[g] / n if n > 0 else 1.0
        return [
            min(1.5, self.halt[g] / cap),
            min(1.5, n / cap),
            1.0 - math.exp(-self.pend[g] / C.PENDING_SCALE),
            1.0 - math.exp(-self.wait_max[g] / C.WAIT_SCALE),
            mean_speed,
        ]

    def exit_features(self, tls_index: int) -> List[float]:
        """Ocupação dos primeiros 50 m de cada saída do semáforo."""
        return [min(1.5, self.exit_n[x] / self.exit_capacity[x]) for x in self.tls_exits[tls_index]]

    def lane_features(self, tls_index: int) -> Tuple[List[float], List[float]]:
        """Densidade e fila por faixa controlada (como o SUMO-RL; satura com 1 carro em faixas curtas)."""
        caps = self.model.signals[tls_index].lane_capacity
        idx = self.tls_lanes[tls_index]
        density = [min(1.0, self.lane_n[i] / c) for i, c in zip(idx, caps)]
        queue = [min(1.0, self.lane_halt[i] / c) for i, c in zip(idx, caps)]
        return density, queue

    def episode_metrics(self) -> dict:
        """Métricas do sensor para o relatório (por aproximação e séries)."""
        q = np.array(self.queue_series) if self.queue_series else np.zeros(1)
        per_group = {}
        for g, grp in enumerate(self.model.groups):
            served = self.group_served[g]
            per_group[grp.label] = {
                "zone_delay_per_vehicle": float(self.group_delay[g] / served) if served > 0 else float("nan"),
                "zone_stopped_per_vehicle": float(self.group_wait[g] / served) if served > 0 else float("nan"),
                "served": int(served),
            }
        return {
            "queue_mean": float(q.mean()),
            "queue_max": float(q.max()),
            "max_no_move_s": int(self.max_no_move),
            "backlog_at_3600": int(self.backlog_at_horizon) if self.backlog_at_horizon is not None else None,
            "arrived_by_3600": int(self.arrived_by_horizon),
            "per_group": per_group,
        }
