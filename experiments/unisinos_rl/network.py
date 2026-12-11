"""Leitura da rede do Eduardo: semáforos, grupos de movimento, zonas de detecção, saídas e programas nativos.

Nada aqui altera os arquivos do Eduardo. Tudo é derivado do .net.xml, de modo que
uma atualização do repositório `networks` é absorvida rodando `prepare` de novo.

Conceitos
---------
- Grupo de movimento: conjunto de links controlados com a mesma aproximação e o
  mesmo conjunto de fases verdes (ex.: no leste, as faixas 0-1 da aproximação
  88576338#6.150 andam em P0 e P1; as faixas 2-3, conversão para o campus, só em P1).
- Zona de uma aproximação: até 200 m a montante da linha de retenção, seguindo
  todas as arestas que chegam nela e parando ao alcançar um semáforo.
- Classificação por rota: um veículo da zona pertence ao grupo do movimento que
  ele fará na PRÓXIMA passagem pela aproximação (rota a partir do índice atual).
  Quem sai da zona antes (ex.: faz retorno) não conta.
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
import sumolib  # noqa: E402

from . import config as C  # noqa: E402


# Rótulos legíveis para os grupos desta rede (o código funciona sem eles, com rótulo automático)
KNOWN_LABELS = {
    ("E3", "88573738#11"): "sentido oeste (avenida)",
    ("100530017#3", "E4"): "sentido leste (avenida)",
    ("82241270", "E4"): "saída do campus",
    ("82241270", "88573738#11"): "saída do campus",
    ("88576338#6.150", "E5"): "sentido oeste (avenida)",
    ("88576338#6.150", "82247288"): "conversão para o campus",
    ("82247400", "E5"): "saída do campus",
    ("100530077", "93253781"): "sentido leste (avenida)",
}
GREEN_CHARS = ("G", "g")


def file_sha256(path: Path) -> str:
    """Impressão digital de um arquivo (vai para o relatório)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_green_phase(state: str) -> bool:
    """Mesmo critério do SUMO-RL: sem amarelo e com algum verde."""
    return "y" not in state and any(c in GREEN_CHARS for c in state)


@dataclass(frozen=True)
class ProgramPhase:
    """Fase de um programa do SUMO."""

    state: str
    duration: float
    min_dur: float
    max_dur: float


@dataclass(frozen=True)
class Group:
    """Grupo de movimento de um semáforo."""

    index: int  # índice global (0..G-1)
    tls: str
    local: int  # índice dentro do semáforo
    label: str
    approach: str  # aresta de aproximação controlada
    to_edges: Tuple[str, ...]
    links: Tuple[int, ...]
    lanes: Tuple[str, ...]  # faixas da aproximação usadas pelo grupo
    phases: Tuple[int, ...]  # fases verdes (índices locais) em que o grupo anda
    capacity: float  # veículos parados que cabem na zona do grupo


@dataclass(frozen=True)
class Signal:
    """Um semáforo da rede."""

    id: str
    label: str  # "oeste" / "leste"
    node: str
    green_states: Tuple[str, ...]
    groups: Tuple[int, ...]  # índices globais
    exits: Tuple[str, ...]  # arestas de saída
    exit_capacity: Tuple[float, ...]
    controlled_lanes: Tuple[str, ...]
    lane_capacity: Tuple[float, ...]  # (comprimento da faixa / 7,5 m), para a observação do SUMO-RL
    program: Tuple[ProgramPhase, ...]  # programa "0" do Eduardo
    program_type: str

    @property
    def n_phases(self) -> int:
        """Número de fases verdes."""
        return len(self.green_states)


@dataclass
class NetworkModel:
    """Tudo o que o sensor, os sinais e os baselines precisam saber da rede."""

    net_file: str
    sha256: str
    signals: Tuple[Signal, ...]
    groups: Tuple[Group, ...]
    zones: Dict[str, Dict[str, float]]  # aproximação -> {aresta: posição inicial da zona}
    exit_zones: Dict[str, Dict[str, Tuple[float, float]]]  # saída -> {aresta: (início, fim)}
    movement: Dict[Tuple[str, str], int]  # (aproximação, próxima aresta) -> grupo
    edge_length: Dict[str, float]
    edge_lanes: Dict[str, int]
    lane_edge: Dict[str, str]  # inclusive faixas internas
    lane_length: Dict[str, float]
    internal_node: Dict[str, str]  # aresta interna -> nó
    tls_nodes: frozenset
    controlled_edges: frozenset  # arestas com links controlados (aproximações)
    tls_out_edges: frozenset  # arestas que saem de um semáforo
    edge_successors: Dict[str, Tuple[str, ...]]
    edge_predecessors: Dict[str, Tuple[str, ...]]
    connections_tls: Dict[Tuple[str, str], str]  # (de, para) -> id do semáforo, se controlado
    _cache: dict = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- consultas
    @property
    def signal_ids(self) -> Tuple[str, ...]:
        """Ids na ordem oeste, leste."""
        return tuple(s.id for s in self.signals)

    def signal(self, tls_id: str) -> Signal:
        """Sinal pelo id."""
        for s in self.signals:
            if s.id == tls_id:
                return s
        raise KeyError(tls_id)

    def classify(self, route: Sequence[str], index: int) -> Tuple[int, float]:
        """Grupo da próxima passagem por uma aproximação, partindo de route[index].

        Retorna (grupo, posição inicial da zona na aresta atual) ou (-1, inf) se o
        veículo não está a caminho de nenhuma aproximação dentro de uma zona.
        Exige que todas as arestas entre a atual e a aproximação estejam na zona.
        """
        if index >= len(route):
            return -1, float("inf")
        first = route[index]
        best: Tuple[int, float, int] = (-1, float("inf"), 1 << 30)
        for approach, zone in self.zones.items():
            if first not in zone:
                continue
            k = index
            while k < len(route) and route[k] in zone:
                if route[k] == approach:
                    if k + 1 < len(route):
                        g = self.movement.get((approach, route[k + 1]), -1)
                        if g >= 0 and k < best[2]:
                            best = (g, zone[first], k)
                    break
                k += 1
        return best[0], best[1]

    def tls_sequence(self, route: Sequence[str]) -> List[str]:
        """Semáforos atravessados por uma rota, em ordem."""
        seq = []
        for a, b in zip(route[:-1], route[1:]):
            tls = self.connections_tls.get((a, b))
            if tls is not None:
                seq.append(tls)
        return seq

    def is_connected(self, route: Sequence[str]) -> bool:
        """Toda aresta da rota leva à seguinte."""
        return all(b in self.edge_successors.get(a, ()) for a, b in zip(route[:-1], route[1:]))


# ---------------------------------------------------------------------------
# Construção
# ---------------------------------------------------------------------------
def _upstream_zone(net, approach, max_dist: float, stop_edges: frozenset) -> Dict[str, float]:
    """Arestas até max_dist a montante da linha de retenção de `approach` (inclusive ela).

    A caminhada para ao chegar numa aresta que sai de um semáforo (ela entra
    parcialmente, mas nada a montante dela).
    """
    zone: Dict[str, float] = {}
    stack = [(approach, max_dist)]
    while stack:
        edge, remaining = stack.pop()
        length = edge.getLength()
        start = max(0.0, length - remaining)
        eid = edge.getID()
        if eid in zone and zone[eid] <= start:
            continue
        zone[eid] = start
        rest = remaining - length
        if rest <= 0 or eid in stop_edges:
            continue
        for pred in edge.getIncoming():
            if pred.getID().startswith(":"):
                continue
            stack.append((pred, rest))
    return zone


def _downstream_zone(net, exit_edge, max_dist: float, tls_nodes: frozenset) -> Dict[str, Tuple[float, float]]:
    """Primeiros max_dist metros a jusante do início de `exit_edge`, sem passar de um semáforo."""
    zone: Dict[str, Tuple[float, float]] = {}
    stack = [(exit_edge, max_dist)]
    while stack:
        edge, remaining = stack.pop()
        length = edge.getLength()
        end = min(length, remaining)
        eid = edge.getID()
        if eid in zone and zone[eid][1] >= end:
            continue
        zone[eid] = (0.0, end)
        rest = remaining - length
        if rest <= 0 or edge.getToNode().getID() in tls_nodes:
            continue
        for succ in edge.getOutgoing():
            if succ.getID().startswith(":"):
                continue
            stack.append((succ, rest))
    return zone


@lru_cache(maxsize=4)
def load_network(net_file: str = str(C.NET_FILE)) -> NetworkModel:
    """Lê a rede e monta o modelo (com cache por processo)."""
    net = sumolib.net.readNet(net_file, withInternal=True, withPrograms=True)
    tls_list = list(net.getTrafficLights())
    # Ordem oeste -> leste pela coordenada x do nó controlado
    nodes_of = {}
    for tls in tls_list:
        nodes = {c[0].getEdge().getToNode() for c in tls.getConnections()}
        nodes_of[tls.getID()] = sorted(nodes, key=lambda n: n.getID())
    tls_list.sort(key=lambda t: min(n.getCoord()[0] for n in nodes_of[t.getID()]))
    labels = ["oeste", "leste"] if len(tls_list) == 2 else [f"tls{i}" for i in range(len(tls_list))]
    tls_nodes = frozenset(n.getID() for t in tls_list for n in nodes_of[t.getID()])

    edge_length, edge_lanes, lane_edge, lane_length, internal_node = {}, {}, {}, {}, {}
    successors, predecessors = {}, {}
    for edge in net.getEdges(withInternal=True):
        eid = edge.getID()
        edge_length[eid] = edge.getLength()
        edge_lanes[eid] = edge.getLaneNumber()
        for lane in edge.getLanes():
            lane_edge[lane.getID()] = eid
            lane_length[lane.getID()] = lane.getLength()
        if eid.startswith(":"):
            internal_node[eid] = eid[1:].rsplit("_", 1)[0]
        else:
            successors[eid] = tuple(e.getID() for e in edge.getOutgoing() if not e.getID().startswith(":"))
            predecessors[eid] = tuple(e.getID() for e in edge.getIncoming() if not e.getID().startswith(":"))

    connections_tls: Dict[Tuple[str, str], str] = {}
    controlled_edges, tls_out_edges = set(), set()
    for tls in tls_list:
        for inl, outl, _ in tls.getConnections():
            a, b = inl.getEdge().getID(), outl.getEdge().getID()
            connections_tls[(a, b)] = tls.getID()
            controlled_edges.add(a)
            tls_out_edges.add(b)
    stop_edges = frozenset(tls_out_edges)

    signals: List[Signal] = []
    groups: List[Group] = []
    zones: Dict[str, Dict[str, float]] = {}
    exit_zones: Dict[str, Dict[str, Tuple[float, float]]] = {}
    movement: Dict[Tuple[str, str], int] = {}
    for label, tls in zip(labels, tls_list):
        programs = tls.getPrograms()
        prog = programs.get("0") or next(iter(programs.values()))
        phases = tuple(
            ProgramPhase(p.state, float(p.duration), float(p.minDur), float(p.maxDur)) for p in prog.getPhases()
        )
        greens = tuple(p.state for p in phases if is_green_phase(p.state))
        conns = sorted(tls.getConnections(), key=lambda c: c[2])
        # agrupa links por (aproximação, fases verdes em que anda)
        by_key: Dict[Tuple[str, Tuple[int, ...]], List[Tuple]] = {}
        for inl, outl, idx in conns:
            served = tuple(k for k, s in enumerate(greens) if s[idx] in GREEN_CHARS)
            by_key.setdefault((inl.getEdge().getID(), served), []).append((inl, outl, idx))
        local_groups = []
        for (approach, served), links in sorted(by_key.items(), key=lambda kv: min(x[2] for x in kv[1])):
            app_edge = net.getEdge(approach)
            if approach not in zones:
                zones[approach] = _upstream_zone(net, app_edge, C.ZONE_LENGTH, stop_edges)
            lanes = tuple(dict.fromkeys(inl.getID() for inl, _, _ in links))
            to_edges = tuple(dict.fromkeys(outl.getEdge().getID() for _, outl, _ in links))
            share = len(lanes) / app_edge.getLaneNumber()
            lane_meters = sum(
                (edge_length[e] - start) * edge_lanes[e] for e, start in zones[approach].items() if e in edge_lanes
            )
            text = KNOWN_LABELS.get((approach, to_edges[0]), f"{approach} -> {'/'.join(to_edges)}")
            g = Group(
                index=len(groups),
                tls=tls.getID(),
                local=len(local_groups),
                label=f"{label}: {text}",
                approach=approach,
                to_edges=to_edges,
                links=tuple(x[2] for x in links),
                lanes=lanes,
                phases=served,
                capacity=max(1.0, share * lane_meters / C.VEHICLE_SPACE),
            )
            for to in to_edges:
                movement[(approach, to)] = g.index
            groups.append(g)
            local_groups.append(g.index)
        exits = tuple(dict.fromkeys(outl.getEdge().getID() for _, outl, _ in conns))
        exit_caps = []
        for ex in exits:
            ez = _downstream_zone(net, net.getEdge(ex), C.EXIT_LENGTH, tls_nodes)
            exit_zones[ex] = ez
            exit_caps.append(max(1.0, sum((end - start) * edge_lanes[e] for e, (start, end) in ez.items()) / C.VEHICLE_SPACE))
        controlled = tuple(dict.fromkeys(inl.getID() for inl, _, _ in conns))
        signals.append(
            Signal(
                id=tls.getID(),
                label=label,
                node=nodes_of[tls.getID()][0].getID(),
                green_states=greens,
                groups=tuple(local_groups),
                exits=exits,
                exit_capacity=tuple(exit_caps),
                controlled_lanes=controlled,
                lane_capacity=tuple(max(1.0, lane_length[ln] / C.VEHICLE_SPACE) for ln in controlled),
                program=phases,
                program_type=str(prog.getType()),
            )
        )
    return NetworkModel(
        net_file=str(net_file),
        sha256=file_sha256(Path(net_file)),
        signals=tuple(signals),
        groups=tuple(groups),
        zones=zones,
        exit_zones=exit_zones,
        movement=movement,
        edge_length=edge_length,
        edge_lanes=edge_lanes,
        lane_edge=lane_edge,
        lane_length=lane_length,
        internal_node=internal_node,
        tls_nodes=tls_nodes,
        controlled_edges=frozenset(controlled_edges),
        tls_out_edges=frozenset(tls_out_edges),
        edge_successors=successors,
        edge_predecessors=predecessors,
        connections_tls=connections_tls,
    )


def describe(model: NetworkModel) -> dict:
    """Resumo serializável (vai para prepare/network.json e para o relatório)."""
    return {
        "net_file": model.net_file,
        "sha256": model.sha256,
        "signals": [
            {
                "id": s.id,
                "label": s.label,
                "green_states": list(s.green_states),
                "groups": [model.groups[g].label for g in s.groups],
                "exits": list(s.exits),
                "program_type": s.program_type,
                "program": [p.__dict__ for p in s.program],
            }
            for s in model.signals
        ],
        "groups": [
            {
                "index": g.index,
                "label": g.label,
                "approach": g.approach,
                "to_edges": list(g.to_edges),
                "links": list(g.links),
                "lanes": list(g.lanes),
                "phases": list(g.phases),
                "capacity": round(g.capacity, 1),
                "zone": {e: round(s, 1) for e, s in model.zones[g.approach].items()},
            }
            for g in model.groups
        ],
        "exit_zones": {k: {e: [round(a, 1), round(b, 1)] for e, (a, b) in v.items()} for k, v in model.exit_zones.items()},
    }


# ---------------------------------------------------------------------------
# Transições (amarelo + vermelho de limpeza só para quem termina)
# ---------------------------------------------------------------------------
def transition_states(from_state: str, to_state: str) -> Tuple[str, str]:
    """Estados de amarelo e de limpeza entre duas fases verdes.

    Links verdes nas duas fases continuam verdes; os que terminam ficam amarelos
    e depois vermelhos; os que vão começar esperam em vermelho.
    """
    yellow, clear = [], []
    for a, b in zip(from_state, to_state):
        a_green, b_green = a in GREEN_CHARS, b in GREEN_CHARS
        if a_green and b_green:
            yellow.append(a)
            clear.append(a)
        elif a_green:
            yellow.append("y")
            clear.append("r")
        else:
            yellow.append("r")
            clear.append("r")
    return "".join(yellow), "".join(clear)


# ---------------------------------------------------------------------------
# Programas nativos em arquivo adicional (nunca mexem no programa "0" do Eduardo)
# ---------------------------------------------------------------------------
def _cycle_phases(signal: Signal, greens: Sequence[float]) -> List[Tuple[float, str, Optional[float], Optional[float]]]:
    """Fases verdes na ordem do Eduardo com as nossas transições entre elas."""
    phases = []
    n = signal.n_phases
    for k in range(n):
        nxt = (k + 1) % n
        y, c = transition_states(signal.green_states[k], signal.green_states[nxt])
        phases.append((float(greens[k]), signal.green_states[k], None, None))
        phases.append((float(C.YELLOW_TIME), y, None, None))
        phases.append((float(C.CLEARANCE_TIME), c, None, None))
    return phases


def static_program_xml(model: NetworkModel, program_id: str, greens: Dict[str, Sequence[float]], offsets: Dict[str, float]) -> str:
    """Tempo fixo com as nossas transições (tempo fixo otimizado)."""
    out = ["<additional>"]
    for s in model.signals:
        out.append(f'    <tlLogic id="{s.id}" type="static" programID="{program_id}" offset="{offsets.get(s.id, 0):.1f}">')
        for dur, state, _, _ in _cycle_phases(s, greens[s.id]):
            out.append(f'        <phase duration="{dur:.1f}" state="{state}"/>')
        out.append("    </tlLogic>")
    out.append("</additional>")
    return "\n".join(out) + "\n"


def nominal_program_xml(model: NetworkModel, program_id: str = "fixed_nominal") -> str:
    """Cópia estática do programa do Eduardo (durações padrão das fases): o tempo fixo nominal."""
    out = ["<additional>"]
    for s in model.signals:
        out.append(f'    <tlLogic id="{s.id}" type="static" programID="{program_id}" offset="0">')
        for p in s.program:
            out.append(f'        <phase duration="{p.duration:.1f}" state="{p.state}"/>')
        out.append("    </tlLogic>")
    out.append("</additional>")
    return "\n".join(out) + "\n"


def upstream_point(model: NetworkModel, lane_id: str, distance: float) -> Tuple[str, float]:
    """Faixa e posição a `distance` m a montante da linha de retenção de `lane_id`.

    Se a faixa é curta, sobe pela faixa predecessora principal (a de maior
    comprimento) até completar a distância ou até um semáforo.
    """
    net = _net_with_lanes(model.net_file)
    lane = net.getLane(lane_id)
    remaining = distance
    while True:
        length = lane.getLength()
        if length >= remaining:
            return lane.getID(), max(0.1, length - remaining)
        preds = [ln for ln in lane.getIncoming() if not ln.getID().startswith(":")]
        if not preds or lane.getEdge().getID() in model.tls_out_edges:
            return lane.getID(), 0.1
        remaining -= length
        lane = max(preds, key=lambda ln: (ln.getLength(), ln.getID()))


@lru_cache(maxsize=2)
def _net_with_lanes(net_file: str):
    return sumolib.net.readNet(net_file, withInternal=False)


def actuated_program_xml(
    model: NetworkModel,
    program_id: str,
    min_green: Dict[str, Sequence[float]],
    max_green: Dict[str, Sequence[float]],
    detector_distance: float,
    max_gap: float,
    passing_time: float,
) -> str:
    """Atuado do SUMO com detectores próprios a montante (os padrões caem em faixas de 0,1-22 m).

    Cada faixa controlada ganha um laço indutivo a `detector_distance` m da linha de
    retenção (subindo por faixas predecessoras quando a faixa é curta), ligado a ela
    pelo parâmetro <faixa> = <detector> do controlador atuado.
    """
    out = ["<additional>"]
    for s in model.signals:
        dets = []
        for lane in s.controlled_lanes:
            det_lane, pos = upstream_point(model, lane, detector_distance)
            det_id = f"act_{s.label}_{lane}"
            dets.append((lane, det_id, det_lane, pos))
            out.append(
                f'    <inductionLoop id="{det_id}" lane="{det_lane}" pos="{pos:.2f}" period="3600" file="NUL"/>'
            )
        out.append(f'    <tlLogic id="{s.id}" type="actuated" programID="{program_id}" offset="0">')
        out.append(f'        <param key="max-gap" value="{max_gap:.2f}"/>')
        out.append(f'        <param key="passing-time" value="{passing_time:.2f}"/>')
        for lane, det_id, _, _ in dets:
            out.append(f'        <param key="{lane}" value="{det_id}"/>')
        for k, (dur, state, _, _) in enumerate(_cycle_phases(s, min_green[s.id])):
            if k % 3 == 0:
                g = k // 3
                lo, hi = float(min_green[s.id][g]), float(max_green[s.id][g])
                out.append(f'        <phase duration="{lo:.1f}" minDur="{lo:.1f}" maxDur="{hi:.1f}" state="{state}"/>')
            else:
                out.append(f'        <phase duration="{dur:.1f}" state="{state}"/>')
        out.append("    </tlLogic>")
    out.append("</additional>")
    return "\n".join(out) + "\n"


def delay_based_program_xml(
    model: NetworkModel,
    program_id: str,
    min_green: Dict[str, Sequence[float]],
    max_green: Dict[str, Sequence[float]],
    detector_range: float,
    min_timeloss: float,
) -> str:
    """Controlador delay-based do SUMO (Oertel & Wagner 2011) com as nossas transições."""
    out = ["<additional>"]
    for s in model.signals:
        out.append(f'    <tlLogic id="{s.id}" type="delay_based" programID="{program_id}" offset="0">')
        out.append(f'        <param key="detectorRange" value="{detector_range:.1f}"/>')
        out.append(f'        <param key="minTimeloss" value="{min_timeloss:.2f}"/>')
        for k, (dur, state, _, _) in enumerate(_cycle_phases(s, min_green[s.id])):
            if k % 3 == 0:
                g = k // 3
                lo, hi = float(min_green[s.id][g]), float(max_green[s.id][g])
                out.append(f'        <phase duration="{lo:.1f}" minDur="{lo:.1f}" maxDur="{hi:.1f}" state="{state}"/>')
            else:
                out.append(f'        <phase duration="{dur:.1f}" state="{state}"/>')
        out.append("    </tlLogic>")
    out.append("</additional>")
    return "\n".join(out) + "\n"
