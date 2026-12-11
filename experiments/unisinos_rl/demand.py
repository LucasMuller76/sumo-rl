"""Demanda: leitura do arquivo do Eduardo, correção de origens curtas, gerador estocástico e bancos de cenários.

Gerador (ajuste 2 do METODOLOGIA.md)
-------------------------------------
O arquivo do Eduardo tem 2700 veículos com horários fixos: o tráfego seria
idêntico em todo episódio. A cada episódio reamostramos o que ele definiu:
- N ~ Poisson(2700 · s), com s a escala de demanda do cenário;
- rota r com probabilidade proporcional a n_r · LN_r, sendo n_r o número de
  veículos dele nessa rota e LN_r ~ LogNormal(0; σ) uma perturbação por episódio;
- tipo sorteado entre os tipos dos veículos dele nessa rota (mantém a mistura);
- partidas ~ U(0, 3600): o perfil dele é plano (200-247 veículos a cada 5 min).

Correção de origens (ajuste 10)
-------------------------------
21% dos veículos nascem em arestas onde não cabem 2 carros (< 15 m), inclusive
na retenção da saída leste do campus (0,1 m). A origem passa para a aresta
anterior, se ela não for controlada por semáforo (escolha determinística: a mais
longa); senão a rota começa na aresta seguinte, desde que essa passagem não seja
por um semáforo. A sequência de semáforos da rota nunca muda (testado).
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from .network import NetworkModel, load_network


@dataclass(frozen=True)
class Vehicle:
    """Um veículo do arquivo do Eduardo."""

    id: str
    type: str
    depart: float
    edges: Tuple[str, ...]


@dataclass
class BaseDemand:
    """Arquivo do Eduardo lido e organizado por rota."""

    vtypes_xml: str
    vehicles: List[Vehicle]
    routes: List[Tuple[str, ...]]  # rotas únicas (como estão)
    route_counts: np.ndarray
    route_types: List[List[str]]  # tipos dos veículos de cada rota
    vehicle_route: Dict[str, int]
    sha256: str


@lru_cache(maxsize=2)
def load_base_demand(route_file: str = str(C.ROUTE_FILE)) -> BaseDemand:
    """Lê o .rou.xml do Eduardo (vTypes + veículos com rota embutida)."""
    tree = ET.parse(route_file)
    root = tree.getroot()
    vtypes = [ET.tostring(el, encoding="unicode").strip() for el in root.findall("vType")]
    vehicles: List[Vehicle] = []
    for el in root.findall("vehicle"):
        route_el = el.find("route")
        edges = tuple(route_el.get("edges").split()) if route_el is not None else tuple(el.get("route", "").split())
        vehicles.append(Vehicle(el.get("id"), el.get("type", "DEFAULT_VEHTYPE"), float(el.get("depart")), edges))
    index: Dict[Tuple[str, ...], int] = {}
    routes: List[Tuple[str, ...]] = []
    types: List[List[str]] = []
    vehicle_route: Dict[str, int] = {}
    for v in vehicles:
        if v.edges not in index:
            index[v.edges] = len(routes)
            routes.append(v.edges)
            types.append([])
        r = index[v.edges]
        types[r].append(v.type)
        vehicle_route[v.id] = r
    counts = np.array([len(t) for t in types], dtype=float)
    h = hashlib.sha256(Path(route_file).read_bytes()).hexdigest()
    return BaseDemand("\n    ".join(vtypes), vehicles, routes, counts, types, vehicle_route, h)


# ---------------------------------------------------------------------------
# Correção de origens
# ---------------------------------------------------------------------------
def correct_origin(route: Sequence[str], model: NetworkModel, min_length: float = C.MIN_ORIGIN_LENGTH) -> Tuple[str, ...]:
    """Move a origem para fora de arestas curtas sem mudar a sequência de semáforos."""
    route = tuple(route)
    for _ in range(10):
        first = route[0]
        if model.edge_length.get(first, 1e9) >= min_length or len(route) == 1:
            return route
        preds = [
            p
            for p in model.edge_predecessors.get(first, ())
            if p not in model.controlled_edges and (p, first) not in model.connections_tls
        ]
        if preds:
            pred = max(preds, key=lambda e: (model.edge_length[e], e))
            route = (pred,) + route
            continue
        if (route[0], route[1]) not in model.connections_tls:
            route = route[1:]
            continue
        return route  # nada a fazer sem mudar os semáforos
    return route


@dataclass
class RouteTable:
    """Rotas corrigidas (ou não) com as quantidades de veículos do Eduardo."""

    routes: List[Tuple[str, ...]]
    counts: np.ndarray
    types: List[List[str]]
    corrected: bool
    changes: List[dict] = field(default_factory=list)


@lru_cache(maxsize=4)
def route_table(corrected: bool = True, route_file: str = str(C.ROUTE_FILE), net_file: str = str(C.NET_FILE)) -> RouteTable:
    """Tabela de rotas do Eduardo, com a correção de origens aplicada se `corrected`."""
    base = load_base_demand(route_file)
    if not corrected:
        return RouteTable(list(base.routes), base.route_counts.copy(), base.route_types, False)
    model = load_network(net_file)
    routes, changes = [], []
    for r, edges in enumerate(base.routes):
        new = correct_origin(edges, model)
        if new != edges:
            changes.append(
                {
                    "route": r,
                    "vehicles": int(base.route_counts[r]),
                    "old_origin": edges[0],
                    "old_length": round(model.edge_length[edges[0]], 2),
                    "new_origin": new[0],
                    "new_length": round(model.edge_length[new[0]], 2),
                }
            )
        routes.append(new)
    return RouteTable(routes, base.route_counts.copy(), base.route_types, True, changes)


# ---------------------------------------------------------------------------
# Cenários
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Scenario:
    """Um episódio de demanda reprodutível.

    kind:
      generated  gerador estocástico (escala, semente, σ dos pesos por rota)
      eduardo    arquivo do Eduardo com origens corrigidas (só muda a semente do SUMO)
      as_is      arquivo do Eduardo como está, sem correção
    """

    name: str
    kind: str = "generated"
    scale: float = 1.0
    seed: int = 0
    sigma: float = C.TRAIN_ROUTE_SIGMA
    group: str = ""  # rótulo do grupo de cenários no relatório (ex.: "1,0x")

    @property
    def sumo_seed(self) -> int:
        """Semente do SUMO derivada da semente do cenário."""
        return int(self.seed) & 0x7FFFFFFF

    def to_dict(self) -> dict:
        """Versão serializável."""
        return asdict(self)


@dataclass
class Demand:
    """Demanda materializada de um episódio."""

    scenario: Scenario
    route_file: Path
    routes: List[Tuple[str, ...]]
    vehicle_route: Dict[str, int]
    vehicle_depart: Dict[str, float]
    n_vehicles: int
    sha256: str


def sample_vehicles(scale: float, seed: int, sigma: float, table: RouteTable, horizon: float = C.DEMAND_HORIZON):
    """Sorteia (rota, tipo, partida) de um episódio. Determinístico dada a semente."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7]))
    n = int(rng.poisson(C.BASE_DEMAND * scale))
    weights = table.counts * (rng.lognormal(0.0, sigma, size=len(table.counts)) if sigma > 0 else 1.0)
    p = weights / weights.sum()
    route_ids = rng.choice(len(table.routes), size=n, p=p)
    departs = np.sort(rng.uniform(0.0, horizon, size=n))
    types = [table.types[r][rng.integers(len(table.types[r]))] for r in route_ids]
    return route_ids, types, np.round(departs, 2)


def _write_routes(path: Path, vtypes_xml: str, routes: Sequence[Tuple[str, ...]], vehicles: List[Tuple[str, str, int, float]]) -> str:
    """Escreve um .rou.xml com rotas nomeadas e veículos ordenados por partida."""
    used = sorted({r for _, _, r, _ in vehicles})
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<routes>", f"    {vtypes_xml}"]
    for r in used:
        lines.append(f'    <route id="r{r}" edges="{" ".join(routes[r])}"/>')
    for vid, vtype, r, dep in vehicles:
        lines.append(f'    <vehicle id="{vid}" type="{vtype}" route="r{r}" depart="{dep:.2f}" departLane="best"/>')
    lines.append("</routes>")
    text = "\n".join(lines) + "\n"
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def build_demand(scenario: Scenario, workdir: Path) -> Demand:
    """Materializa o cenário num .rou.xml dentro de `workdir`."""
    workdir.mkdir(parents=True, exist_ok=True)
    base = load_base_demand()
    if scenario.kind == "as_is":
        table = route_table(corrected=False)
        vr = {v.id: base.vehicle_route[v.id] for v in base.vehicles}
        vd = {v.id: v.depart for v in base.vehicles}
        return Demand(scenario, Path(C.ROUTE_FILE), table.routes, vr, vd, len(base.vehicles), base.sha256)
    table = route_table(corrected=True)
    if scenario.kind == "eduardo":
        vehicles = [(v.id, v.type, base.vehicle_route[v.id], v.depart) for v in sorted(base.vehicles, key=lambda v: v.depart)]
    elif scenario.kind == "generated":
        route_ids, types, departs = sample_vehicles(scenario.scale, scenario.seed, scenario.sigma, table)
        vehicles = [(f"v{i}", t, int(r), float(d)) for i, (r, t, d) in enumerate(zip(route_ids, types, departs))]
    else:
        raise ValueError(f"tipo de cenário desconhecido: {scenario.kind}")
    path = workdir / f"{scenario.name}.rou.xml"
    sha = _write_routes(path, base.vtypes_xml, table.routes, vehicles)
    vr = {vid: r for vid, _, r, _ in vehicles}
    vd = {vid: d for vid, _, _, d in vehicles}
    return Demand(scenario, path, table.routes, vr, vd, len(vehicles), sha)


def train_scenario(run_seed: int, copy: int, episode: int, stage: str = "train") -> Scenario:
    """Cenário de treino: escala ~ U(0,6; 1,3) e semente >= 1 000 000 derivada de (execução, cópia, etapa, episódio)."""
    ss = np.random.SeedSequence([int(run_seed), int(copy), int(episode), int.from_bytes(stage.encode()[:4].ljust(4), "little")])
    seed = C.TRAIN_SEED_BASE + int(ss.generate_state(1)[0] % (2**30))
    rng = np.random.default_rng(seed)
    scale = float(rng.uniform(*C.TRAIN_SCALE_RANGE))
    return Scenario(name=f"train_{seed}", kind="generated", scale=round(scale, 3), seed=seed, sigma=C.TRAIN_ROUTE_SIGMA)


def validation_bank(scales: Sequence[float] = C.VAL_SCALES, seeds_per_scale: int = 2) -> List[Scenario]:
    """Validação: escalas × sementes 10 000+i (as mesmas sementes em todas as escalas)."""
    return [
        Scenario(name=f"val_{s:.1f}x_{C.VAL_SEED_BASE + i}", scale=s, seed=C.VAL_SEED_BASE + i, group=f"{s:.1f}x")
        for s in scales
        for i in range(seeds_per_scale)
    ]


def final_test_bank(episodes: int) -> Dict[str, List[Scenario]]:
    """Teste (usado só no fim): principal, arquivo do Eduardo, como está e robustez."""
    seeds = [C.TEST_SEED_BASE + i for i in range(episodes)]
    bank: Dict[str, List[Scenario]] = {}
    for s in C.TEST_SCALES:
        bank[f"{s:.1f}x"] = [Scenario(name=f"test_{s:.1f}x_{sd}", scale=s, seed=sd, group=f"{s:.1f}x") for sd in seeds]
    bank["eduardo"] = [Scenario(name=f"test_eduardo_{sd}", kind="eduardo", seed=sd, group="eduardo") for sd in seeds]
    bank["como_esta"] = [Scenario(name=f"test_asis_{sd}", kind="as_is", seed=sd, group="como_esta") for sd in seeds]
    bank["estresse_1.4x"] = [
        Scenario(name=f"test_1.4x_{sd}", scale=C.STRESS_SCALE, seed=sd, group="estresse_1.4x") for sd in seeds
    ]
    bank["od_deslocada"] = [
        Scenario(name=f"test_od_{sd}", scale=1.0, seed=sd, sigma=C.OD_SHIFT_SIGMA, group="od_deslocada") for sd in seeds
    ]
    return bank


MAIN_TEST_GROUPS = tuple(f"{s:.1f}x" for s in C.TEST_SCALES) + ("eduardo", "como_esta")
STRESS_TEST_GROUPS = ("estresse_1.4x", "od_deslocada")


def origin_report(model: Optional[NetworkModel] = None) -> dict:
    """Resumo da correção de origens para o relatório."""
    model = model or load_network()
    base = load_base_demand()
    table = route_table(corrected=True)
    short = [r for r, e in enumerate(base.routes) if model.edge_length[e[0]] < C.MIN_ORIGIN_LENGTH]
    veh_short = int(sum(base.route_counts[r] for r in short))
    unchanged = [
        {"route": r, "origin": base.routes[r][0]}
        for r in short
        if model.edge_length[table.routes[r][0]] < C.MIN_ORIGIN_LENGTH
    ]
    by_origin: Dict[Tuple[str, str], int] = {}
    for ch in table.changes:
        key = (f"{ch['old_origin']} ({ch['old_length']} m)", f"{ch['new_origin']} ({ch['new_length']} m)")
        by_origin[key] = by_origin.get(key, 0) + ch["vehicles"]
    return {
        "threshold_m": C.MIN_ORIGIN_LENGTH,
        "routes_total": len(base.routes),
        "vehicles_total": len(base.vehicles),
        "routes_short_origin": len(short),
        "vehicles_short_origin": veh_short,
        "routes_left_short": unchanged,
        "moves": [{"de": k[0], "para": k[1], "veiculos": v} for k, v in sorted(by_origin.items(), key=lambda kv: -kv[1])],
    }
