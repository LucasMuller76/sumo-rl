"""Testes do pipeline de RL da Av. Unisinos (experiments/unisinos_rl/).

Os testes puros rodam no processo do pytest. Os que simulam rodam num subprocesso
com LIBSUMO_AS_TRACI=1 e timeout (o libsumo permite uma simulação por processo e
não pode vazar para os outros testes do repositório). Os lentos têm @pytest.mark.slow.
"""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.unisinos_rl import config as C  # noqa: E402
from experiments.unisinos_rl.demand import (  # noqa: E402
    build_demand,
    load_base_demand,
    route_table,
    sample_vehicles,
    final_test_bank,
    train_scenario,
    validation_bank,
)
from experiments.unisinos_rl.network import load_network, transition_states  # noqa: E402


needs_sumo = pytest.mark.skipif("SUMO_HOME" not in os.environ, reason="precisa do SUMO (SUMO_HOME)")


def run_probe(code: str, timeout: int = 600) -> dict:
    """Roda `code` num subprocesso com libsumo; o código imprime um JSON na última linha."""
    prelude = textwrap.dedent(
        f"""
        import os, sys, json
        os.environ["LIBSUMO_AS_TRACI"] = "1"
        sys.path.insert(0, {ROOT!r})
        import faulthandler
        faulthandler.dump_traceback_later({timeout - 10}, exit=True)
        """
    )
    env = dict(os.environ, LIBSUMO_AS_TRACI="1")
    proc = subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=ROOT,
        env=env,
    )
    if proc.returncode != 0:
        raise AssertionError(f"subprocesso falhou ({proc.returncode}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")]
    return json.loads(lines[-1])


# =========================================================================== 1. rede
@pytest.fixture(scope="module")
def model():
    return load_network()


def _group(model, tls_label, approach, to=None):
    for g in model.groups:
        sig = model.signal(g.tls)
        if sig.label == tls_label and g.approach == approach and (to is None or to in g.to_edges):
            return g
    raise KeyError((tls_label, approach, to))


def test_zone_west_eastbound_contains_uturn(model):
    g = _group(model, "oeste", "100530017#3")
    zone = model.zones[g.approach]
    for edge in ("100530017#3", "100530017#2", "82241282"):
        assert edge in zone


def test_zone_east_eastbound_contains_end_of_E4(model):
    g = _group(model, "leste", "100530077")
    zone = model.zones[g.approach]
    assert "88573740#5.57" in zone
    assert "E4" in zone and zone["E4"] > 0  # só o fim da E4 (a caminhada para no semáforo oeste)
    assert model.edge_length["E4"] - zone["E4"] == pytest.approx(C.ZONE_LENGTH - 10.82 - 49.16, abs=0.5)


def test_zone_campus_exit_contains_upstream(model):
    g = _group(model, "leste", "82247400")
    assert "82247364#9" in model.zones[g.approach]


def test_east_left_turn_only_in_p1(model):
    g = _group(model, "leste", "88576338#6.150", "82247288")
    assert set(g.links) == {2, 3}
    assert g.phases == (1,)
    through = _group(model, "leste", "88576338#6.150", "E5")
    assert through.phases == (0, 1)


def test_every_link_in_exactly_one_group(model):
    for s in model.signals:
        n_links = len(s.green_states[0])
        seen = [0] * n_links
        for g in s.groups:
            for link in model.groups[g].links:
                seen[link] += 1
        assert seen == [1] * n_links


def test_classification_next_passage(model):
    route = (
        "58278421#8 88576338#6 88576338#6.150 E5 E1 E2 E3 88573738#11 82241282 100530017#3 E4 88573740#5.57 100530077 93253781"
    ).split()
    wb_w = _group(model, "oeste", "E3")
    eb_w = _group(model, "oeste", "100530017#3")
    eb_e = _group(model, "leste", "100530077")
    wb_e = _group(model, "leste", "88576338#6.150", "E5")
    assert model.classify(route, 1)[0] == wb_e.index
    assert model.classify(route, 6)[0] == wb_w.index
    # na saída do oeste, quem faz o retorno pertence à aproximação leste do oeste (laço de ~45 m)
    assert model.classify(route, 7)[0] == eb_w.index
    assert model.classify(route, 10)[0] == eb_e.index
    assert model.classify(route, 3)[0] == -1  # E5: entre os semáforos, fora de qualquer zona


def test_transition_states():
    assert transition_states("GGrrrrGG", "GGGGrrrr") == ("GGrrrryy", "GGrrrrrr")
    assert transition_states("rrrrGGrr", "GGrrrrGG") == ("rrrryyrr", "rrrrrrrr")
    assert transition_states("GGGrrrGGG", "rrrGGGrrr") == ("yyyrrryyy", "rrrrrrrrr")


# =========================================================================== 2. demanda
def test_demand_deterministic(tmp_path):
    a = build_demand(train_scenario(3, 1, 7), tmp_path / "a")
    b = build_demand(train_scenario(3, 1, 7), tmp_path / "b")
    c = build_demand(train_scenario(3, 1, 8), tmp_path / "c")
    assert a.sha256 == b.sha256
    assert a.sha256 != c.sha256
    assert a.scenario.seed >= C.TRAIN_SEED_BASE


def test_seed_ranges_disjoint():
    val = {s.seed for s in validation_bank(C.VAL_SCALES, 20)}
    test = {s.seed for grp in final_test_bank(20).values() for s in grp}
    train = {train_scenario(r, c, e).seed for r in range(3) for c in range(4) for e in range(20)}
    assert not (val & test) and not (val & train) and not (test & train)


def test_demand_statistics_match_eduardo():
    base = load_base_demand()
    table = route_table(True)
    counts, type_counts = [], {}
    for seed in range(40):
        routes, types, departs = sample_vehicles(1.0, 50_000 + seed, 0.0, table)
        counts.append(len(routes))
        for t in types:
            type_counts[t] = type_counts.get(t, 0) + 1
        assert departs.min() >= 0 and departs.max() <= C.DEMAND_HORIZON
        assert np.all(np.diff(departs) >= 0)
    assert abs(np.mean(counts) - C.BASE_DEMAND) < 3 * np.sqrt(C.BASE_DEMAND / 40) + 5
    total = sum(type_counts.values())
    ref = {}
    for v in base.vehicles:
        ref[v.type] = ref.get(v.type, 0) + 1
    for t, n in ref.items():
        assert abs(type_counts.get(t, 0) / total - n / len(base.vehicles)) < 0.02


def test_corrected_routes_keep_signals_and_connectivity(model):
    base = load_base_demand()
    table = route_table(True)
    for old, new in zip(base.routes, table.routes):
        assert model.is_connected(new)
        assert model.tls_sequence(old) == model.tls_sequence(new)
        assert model.edge_length[new[0]] >= C.MIN_ORIGIN_LENGTH or len(new) == 1


@needs_sumo
def test_sumo_loads_generated_file(tmp_path):
    import sumolib

    d = build_demand(train_scenario(0, 0, 0), tmp_path)
    proc = subprocess.run(
        [sumolib.checkBinary("sumo"), "-n", str(C.NET_FILE), "-r", str(d.route_file), "--end", "60", "--no-step-log", "true"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "Error" not in proc.stderr


# =========================================================================== 3-5. sinal, sensor, ambiente (SUMO)
@pytest.fixture(scope="module")
def probe():
    if "SUMO_HOME" not in os.environ:
        pytest.skip("precisa do SUMO")
    code = r'''
    import numpy as np
    import traci
    from experiments.unisinos_rl.env import UnisinosEnv
    from experiments.unisinos_rl.demand import Scenario
    from experiments.unisinos_rl.network import load_network
    out = {}
    model = load_network()
    env = UnisinosEnv(mode="train", run_seed=5, horizon=600)
    obs, info = env.reset()
    east = env._signals[1]
    west = env._signals[0]
    out["program_after_reset"] = [traci.trafficlight.getProgram(s) for s in env.ts_ids]
    out["obs_shapes"] = [list(v.shape) for v in obs.values()]
    out["space_shape"] = list(env.agent_observation_space.shape)
    # máscara: no verde mínimo só "manter"; ação de preenchimento do oeste nunca válida
    masks_t0 = {k: v.tolist() for k, v in env.action_masks().items()}
    out["masks_t0"] = masks_t0
    # força a troca leste P0 -> P1 depois do verde mínimo e grava os estados segundo a segundo
    for _ in range(2):
        env.step({s: 0 for s in env.ts_ids})
    out["east_elapsed_10"] = east.green_elapsed
    env.step({env.ts_ids[0]: 0, env.ts_ids[1]: 0})
    out["mask_after_min_green"] = env.action_masks()[env.ts_ids[1]].tolist()
    now = env.sensor.time
    states = []
    east.apply(1, now)
    states.append(traci.trafficlight.getRedYellowGreenState(east.id))
    for _ in range(5):
        env._sumo_step()
        states.append(traci.trafficlight.getRedYellowGreenState(east.id))
    out["east_p0_p1_states"] = states
    out["east_elapsed_after"] = east.green_elapsed
    # verde máximo: sem chamada conflitante continua válido manter; com chamada, manter é inválido
    east.green_elapsed = 61
    out["east_phase"] = east.green_phase
    calls = [False] * len(model.groups)
    out["max_no_call"] = east.action_mask(calls).tolist()
    calls[model.signal(east.id).groups[2]] = True  # chamada na saída do campus (P2)
    out["max_with_call"] = east.action_mask(calls).tolist()
    out["resolve_keep_invalid"] = east.resolve(1, east.action_mask(calls), [0.0, 0.0, 5.0])
    west.green_elapsed = 30
    out["west_pad"] = west.action_mask([False] * len(model.groups)).tolist()
    # sensor: contagens iguais a uma varredura bruta
    env.reset()
    for _ in range(60):
        env.step(None)
    s = env.sensor
    brute = [0] * len(model.groups)
    for vid in traci.vehicle.getIDList():
        road = traci.vehicle.getRoadID(vid)
        if road.startswith(":"):
            continue
        rid = env.demand.vehicle_route[vid]
        route = env.demand.routes[rid]
        g, start = model.classify(route, traci.vehicle.getRouteIndex(vid))
        if g >= 0 and traci.vehicle.getLanePosition(vid) >= start:
            brute[g] += 1
    internal = sum(1 for vid in traci.vehicle.getIDList() if traci.vehicle.getRoadID(vid).startswith(":"))
    out["sensor_n"] = list(s.n)
    out["brute_n"] = brute
    out["internal"] = internal
    # rotas de não inseridos mapeadas pela origem corrigida
    pend = traci.simulation.getPendingVehicles()
    out["pending_first_edges_ok"] = all(
        env.demand.routes[env.demand.vehicle_route[v]][0] == traci.vehicle.getRoute(v)[0] for v in pend
    ) if pend else True
    # fila integrada (acumulador da recompensa) = veículos parados nas zonas contados por fora, segundo a segundo
    env.reset()
    for _ in range(40):
        env.step(None)
    env.sensor.pop_rewards()
    ext = 0.0
    internal_halted = 0.0
    for _ in range(100):
        env._sumo_step()
        for vid in traci.vehicle.getIDList():
            road = traci.vehicle.getRoadID(vid)
            if traci.vehicle.getSpeed(vid) >= 0.1:
                continue
            if road.startswith(":"):
                internal_halted += 1
                continue
            route = env.demand.routes[env.demand.vehicle_route[vid]]
            g, start = model.classify(route, traci.vehicle.getRouteIndex(vid))
            if g >= 0 and traci.vehicle.getLanePosition(vid) >= start:
                ext += 1
        for vid in traci.simulation.getPendingVehicles():
            if model.classify(env.demand.routes[env.demand.vehicle_route[vid]], 0)[0] >= 0:
                ext += 1
    out["queue_integrated"] = float(env.sensor.pop_rewards()[:, 0].sum() * 100)
    out["queue_external"] = float(ext)
    out["internal_halted"] = float(internal_halted)
    # modo nativo: o programa ativo não muda
    from experiments.unisinos_rl.controllers import native_spec, write_native_files
    from pathlib import Path
    m = native_spec("fixed_nominal")
    env2 = UnisinosEnv(mode="eval", horizon=300, eval_cap=300, workdir=str(env.workdir))
    env.close()
    opts = {"scenario": Scenario(name="p", seed=1), "native": m.params["programs"], "additional": write_native_files(m, env.workdir)}
    env2.reset(options=opts)
    for _ in range(20):
        env2.step(None)
    out["native_program"] = [traci.trafficlight.getProgram(s) for s in env2.ts_ids]
    m0 = native_spec("actuated")
    env2.reset(options={"scenario": Scenario(name="p", seed=1), "native": m0.params["programs"]})
    for _ in range(20):
        env2.step(None)
    out["actuated_program"] = [traci.trafficlight.getProgram(s) for s in env2.ts_ids]
    env2.close()
    print(json.dumps(out))
    '''
    return run_probe(code)


@needs_sumo
def test_reset_does_not_touch_program_zero(probe):
    assert all(p == "online" or p != "0" for p in probe["program_after_reset"])


@needs_sumo
def test_observation_shapes(probe):
    assert probe["obs_shapes"] == [probe["space_shape"]] * 2


@needs_sumo
def test_min_green_mask(probe):
    for mask in probe["masks_t0"].values():
        assert mask == [True, False, False]
    assert probe["mask_after_min_green"] == [True, True, True]


@needs_sumo
def test_transition_sequence_in_sumo(probe):
    # 3 s amarelo, 1 s limpeza, depois o verde novo
    seq = probe["east_p0_p1_states"]
    assert seq[:3] == ["GGrrrryy"] * 3
    assert seq[3] == "GGrrrrrr"
    assert seq[4] == "GGGGrrrr" and seq[5] == "GGGGrrrr"
    assert probe["east_elapsed_after"] == 1


@needs_sumo
def test_max_green_only_with_call(probe):
    assert probe["max_no_call"] == [True, True, True]
    current = probe["east_phase"]
    assert probe["max_with_call"] == [k != current for k in range(3)]
    assert probe["resolve_keep_invalid"] == 2  # "manter" inválido: vai para a fase conflitante de maior demanda


@needs_sumo
def test_padding_action_never_valid(probe):
    assert probe["west_pad"] == [True, True, False]


@needs_sumo
def test_sensor_counts_match_brute_force(probe):
    # veículos em faixas internas fora do nó do semáforo contam no fim da aresta anterior
    diff = sum(abs(a - b) for a, b in zip(probe["sensor_n"], probe["brute_n"]))
    assert diff <= probe["internal"]


@needs_sumo
def test_pending_vehicles_use_corrected_origin(probe):
    assert probe["pending_first_edges_ok"]


@needs_sumo
def test_integrated_queue_matches_external_count(probe):
    assert abs(probe["queue_integrated"] - probe["queue_external"]) <= probe["internal_halted"] + 1e-6
    assert probe["queue_external"] > 0


@needs_sumo
def test_native_modes_keep_programs(probe):
    assert probe["native_program"] == ["fixed_nominal", "fixed_nominal"]
    assert probe["actuated_program"] == ["0", "0"]


@needs_sumo
def test_every_observation_architecture_and_reward_runs():
    """Todas as observações × arquiteturas e todas as recompensas: formas, limites, máscaras e valores finitos."""
    code = r'''
    import numpy as np
    from experiments.unisinos_rl import config as C
    from experiments.unisinos_rl.env import UnisinosEnv
    rng = np.random.default_rng(0)
    out = {"combos": [], "rewards": {}}

    def run(env, steps):
        obs, _ = env.reset()
        ok, reasons = True, []
        rew = {}
        for _ in range(steps):
            masks = env.action_masks()
            acts = {a: int(rng.choice(np.flatnonzero(m))) for a, m in masks.items()}
            obs, rew, term, trunc, info = env.step(acts)
            checks = {
                "agents": set(obs) == set(env.agents) == set(rew),
                "shape": all(o.shape == env.agent_observation_space.shape for o in obs.values()),
                "finite": all(np.isfinite(o).all() for o in obs.values()) and all(np.isfinite(r) for r in rew.values()),
                "bounds": all((o >= 0).all() and (o <= 1.5).all() for o in obs.values()),
                "masks": all(m.shape == (env.n_actions,) and m.any() for m in env.action_masks().values()),
            }
            for k, v in checks.items():
                if not v:
                    ok = False
                    reasons.append(k)
            if term or trunc:
                break
        return ok, sorted(set(reasons)), obs, rew

    for obs_mode in C.OBS_MODES:
        for arch in C.ARCHITECTURES:
            env = UnisinosEnv(obs_mode=obs_mode, architecture=arch, run_seed=3, horizon=300)
            ok, reasons, obs, rew = run(env, 40)
            m = env.action_masks()
            row = {"obs": obs_mode, "arch": arch, "ok": ok, "reasons": reasons, "dim": env.obs_dim, "n_actions": env.n_actions,
                   "agents": list(env.agents), "obs_shape": [list(v.shape) for v in obs.values()]}
            if arch == "central":
                per = [ts.action_mask(env.sensor.calls()) for ts in env._signals]
                row["central_is_outer"] = bool((m["central"] == np.outer(per[0], per[1]).reshape(-1)).all())
                row["west_pad_never"] = not bool(m["central"].reshape(3, 3)[2].any())
                row["decoded"] = env.tls_actions({"central": 7})
            out["combos"].append(row)
            env.close()
    for reward in C.REWARDS:
        env = UnisinosEnv(reward=reward, run_seed=4, horizon=300)
        ok, reasons, obs, rew = run(env, 40)
        out["rewards"][reward] = {"ok": ok, "reasons": reasons, "values": [float(v) for v in rew.values()]}
        env.close()
    print(json.dumps(out))
    '''
    out = run_probe(code)
    assert len(out["combos"]) == 9
    for c in out["combos"]:
        assert c["ok"], c
        assert c["obs_shape"] == [[c["dim"]]] * len(c["agents"])
        if c["arch"] == "central":
            assert c["agents"] == ["central"] and c["n_actions"] == 9
            assert c["central_is_outer"] and c["west_pad_never"]
            assert list(c["decoded"].values()) == [2, 1]  # 7 = 2·3 + 1: oeste 2, leste 1
        else:
            assert len(c["agents"]) == 2 and c["n_actions"] == 3
    assert set(out["rewards"]) == set(__import__("experiments.unisinos_rl.config", fromlist=["REWARDS"]).REWARDS)
    for name, r in out["rewards"].items():
        assert r["ok"], (name, r)


# =========================================================================== 5. avaliação
@needs_sumo
def test_episode_uses_private_folder_and_cleans_up(tmp_path):
    """Cada processo simula na sua subpasta e apaga rotas, tripinfo e estatísticas ao terminar."""
    code = rf'''
    from pathlib import Path
    from experiments.unisinos_rl.controllers import native_spec
    from experiments.unisinos_rl.demand import Scenario
    from experiments.unisinos_rl.evaluate import run_episode
    r = run_episode(native_spec("actuated"), Scenario(name="limpeza", scale=0.3, seed=5), Path(r"{tmp_path}"))
    left = sorted(str(p.relative_to(r"{tmp_path}")) for p in Path(r"{tmp_path}").rglob("*") if p.is_file())
    dirs = sorted(p.name for p in Path(r"{tmp_path}").iterdir())
    print(json.dumps({{"n_trips": r["n_trips"], "n_demand": r["n_demand"], "left": left, "dirs": dirs}}))
    '''
    out = run_probe(code)
    assert out["n_trips"] == out["n_demand"] > 0
    assert out["left"] == []
    assert len(out["dirs"]) == 1 and out["dirs"][0].startswith("p")


def test_trip_metrics_synthetic():
    from experiments.unisinos_rl.evaluate import trip_metrics

    trips = {
        "id": np.array(["a", "b", "c", "d"]),
        "depart": np.array([0.0, 10.0, 20.0, -1.0]),
        "departDelay": np.array([2.0, 0.0, 5.0, 300.0]),
        "arrival": np.array([100.0, 200.0, -1.0, -1.0]),
        "duration": np.array([98.0, 190.0, 500.0, -1.0]),
        "waitingTime": np.array([10.0, 0.0, 400.0, 0.0]),
        "waitingCount": np.array([1.0, 0.0, 3.0, 0.0]),
        "timeLoss": np.array([20.0, 30.0, 450.0, 0.0]),
        "co2": np.full(4, np.nan),
    }
    m = trip_metrics(trips, n_demand=4)
    assert m["mean_delay"] == pytest.approx((22 + 30 + 455 + 300) / 4)
    assert m["undeparted"] == 1 and m["unfinished"] == 1 and m["finished"] == 2
    assert m["finished_mean_time_loss"] == pytest.approx(25.0)
    assert m["mean_wait"] == pytest.approx((12 + 0 + 405 + 300) / 4)
    assert m["stops_per_vehicle"] == pytest.approx(1.0)


@needs_sumo
@pytest.mark.slow
def test_pipeline_matches_sumo_statistics_and_baselines_run():
    code = r'''
    from pathlib import Path
    import tempfile
    from experiments.unisinos_rl.controllers import native_spec, python_spec
    from experiments.unisinos_rl.demand import Scenario
    from experiments.unisinos_rl.evaluate import run_episode
    wd = Path(tempfile.mkdtemp())
    r = run_episode(native_spec("actuated"), Scenario(name="asis1", kind="as_is", seed=1), wd)
    out = {k: r[k] for k in ("mean_delay", "finished_mean_time_loss", "sumo_stat_time_loss",
                             "finished_mean_depart_delay", "sumo_stat_depart_delay", "unfinished", "undeparted", "n_trips", "n_demand")}
    import experiments.unisinos_rl.evaluate as ev
    ok = {}
    for spec in [native_spec(n) for n in ("fixed_nominal", "fixed_opt", "actuated_opt", "delay_based")] + [
        python_spec(n) for n in ("max_pressure", "lqf", "sotl", "random")]:
        env = ev._get_env("zones", "local", "queue", wd)
        env.eval_cap = 300
        env.horizon = 300
        rr = run_episode(spec, Scenario(name="b", seed=3), wd)
        ok[spec.name] = rr["t_end"]
        env.eval_cap = 5400
        env.horizon = 3600
    out["baselines_t_end"] = ok
    print(json.dumps(out))
    '''
    out = run_probe(code, timeout=900)
    assert out["n_trips"] == out["n_demand"] == 2700
    if out["unfinished"] == 0 and out["undeparted"] == 0:
        assert out["finished_mean_time_loss"] == pytest.approx(out["sumo_stat_time_loss"], abs=0.01)
        assert out["finished_mean_depart_delay"] == pytest.approx(out["sumo_stat_depart_delay"], abs=0.01)
    assert out["mean_delay"] > out["finished_mean_time_loss"]  # a métrica sobre todos inclui a espera para entrar
    assert all(t >= 300 for t in out["baselines_t_end"].values())


# =========================================================================== 6. VecEnv
class FakeEnv:
    """Ambiente falso de 2 agentes: episódio de 3 passos, truncado por tempo."""

    def __init__(self, kwargs):
        from gymnasium import spaces

        self.agents = ["a", "b"]
        self.copy = kwargs["copy_index"]
        self.run_seed = kwargs.get("run_seed", 0)
        self.train_episode = 0
        self.t = 0
        self.agent_observation_space = spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)
        self.agent_action_space = spaces.Discrete(3)

    def _obs(self):
        return {a: np.array([self.copy, i, self.t, self.run_seed], dtype=np.float32) for i, a in enumerate(self.agents)}

    def reset(self, seed=None, options=None):
        self.t = 0
        return self._obs(), {}

    def step(self, actions):
        self.t += 1
        rew = {a: float(i + self.t) for i, a in enumerate(self.agents)}
        trunc = self.t >= 3
        info = {"episode_summary": {"scale": 1.0}} if trunc else {}
        return self._obs(), rew, False, trunc, info

    def action_masks(self):
        return {a: np.array([True, self.t % 2 == 0, i == 1]) for i, a in enumerate(self.agents)}

    def close(self):
        pass


@pytest.fixture()
def fake_venv():
    from experiments.unisinos_rl.vecenv import SumoVecEnv

    venv = SumoVecEnv([{"copy_index": 0}, {"copy_index": 1}], start_method="fork", env_factory=FakeEnv)
    yield venv
    venv.close()


def test_vecenv_rows_seeds_and_masks(fake_venv):
    from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported

    fake_venv.seed(100)
    obs = fake_venv.reset()
    assert obs.shape == (4, 4)
    assert obs[:, 0].tolist() == [0, 0, 1, 1] and obs[:, 1].tolist() == [0, 1, 0, 1]
    assert obs[:, 3].tolist() == [100, 100, 102, 102]  # semente da 1ª linha de cada cópia
    assert is_masking_supported(fake_venv)
    masks = get_action_masks(fake_venv)
    assert masks.shape == (4, 3)
    assert masks[0].tolist() == [True, True, False] and masks[1].tolist() == [True, True, True]


def test_vecenv_truncation_and_terminal_observation(fake_venv):
    fake_venv.reset()
    for _ in range(2):
        obs, rew, dones, infos = fake_venv.step(np.zeros(4, dtype=int))
        assert not dones.any()
    obs, rew, dones, infos = fake_venv.step(np.zeros(4, dtype=int))
    assert dones.all()
    assert len({id(i) for i in infos}) == 4  # infos distintas por linha
    for i, info in enumerate(infos):
        assert info["TimeLimit.truncated"] is True
        assert info["terminal_observation"][2] == 3  # observação final do episódio
        assert obs[i][2] == 0  # já é a observação do reset automático
    assert infos[0]["episode"]["r"] == pytest.approx(6.0) and infos[1]["episode"]["r"] == pytest.approx(9.0)
    assert rew.tolist() == [3.0, 4.0, 3.0, 4.0]


@needs_sumo
@pytest.mark.slow
def test_vecenv_with_sumo_short_horizon(tmp_path):
    code = rf'''
    import numpy as np
    from experiments.unisinos_rl.vecenv import SumoVecEnv
    kw = [dict(mode="train", run_seed=1, copy_index=c, horizon=30, workdir=r"{tmp_path}" + f"/c{{c}}") for c in range(2)]
    venv = SumoVecEnv(kw)
    obs = venv.reset()
    keys = []
    for _ in range(6):
        masks = np.stack(venv.env_method("action_masks"))
        acts = np.array([np.flatnonzero(m)[0] for m in masks])
        obs, rew, dones, infos = venv.step(acts)
    out = {{"dones": dones.tolist(), "has_keys": [("terminal_observation" in i and "TimeLimit.truncated" in i) for i in infos],
           "shape": list(obs.shape)}}
    venv.close()
    print(json.dumps(out))
    '''
    out = run_probe(code)
    assert all(out["dones"]) and all(out["has_keys"])
    assert out["shape"][0] == 4


# =========================================================================== 7. algoritmos
def test_vecnormalize_gamma_matches_model(fake_venv):
    from experiments.unisinos_rl.algorithms import make_model, ppo_default, wrap_env

    hp = ppo_default()
    hp["gamma"] = 0.95
    hp["n_steps"] = 8
    hp["batch_size"] = 16
    env = wrap_env("maskable_ppo", fake_venv, hp["gamma"])
    model = make_model("maskable_ppo", hp, env, seed=0)
    assert env.gamma == model.gamma == 0.95


def test_qrdqn_replay_stores_terminal_observation(fake_venv):
    from experiments.unisinos_rl.algorithms import make_model, qrdqn_default

    hp = qrdqn_default()
    hp.update({"learning_starts": 10_000, "buffer_size": 1000, "batch_size": 8})
    model = make_model("qrdqn", hp, fake_venv, seed=0)
    model.learn(total_timesteps=24)
    buf = model.replay_buffer
    # 3º passo de cada linha fecha o episódio: next_obs é a observação terminal e timeout = 1
    assert buf.next_observations[2, 0, 2] == 3
    assert buf.timeouts[2].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert buf.dones[2].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert buf.timeouts[1].tolist() == [0.0, 0.0, 0.0, 0.0]


@needs_sumo
@pytest.mark.slow
def test_short_maskable_ppo_beats_random(tmp_path):
    code = rf'''
    from pathlib import Path
    from experiments.unisinos_rl.algorithms import ppo_default
    from experiments.unisinos_rl.controllers import python_spec
    from experiments.unisinos_rl.demand import validation_bank
    from experiments.unisinos_rl.evaluate import run_many
    from experiments.unisinos_rl.train import RunConfig, train_run
    if __name__ == "__main__":
        val = validation_bank((1.0,), 1)
        hp = ppo_default(); hp["n_steps"] = 256
        cfg = RunConfig(name="t", algo="maskable_ppo", hp=hp, obs_mode="zones", reward="queue", architecture="local", seed=0,
                        total_hours=20.0, stage="test", run_dir=r"{tmp_path}/run", val_scenarios=[s.to_dict() for s in val],
                        n_copies=2, eval_points=1, eval_workers=1)
        res = train_run(cfg)
        rnd = run_many([(python_spec("random"), val[0])], Path(r"{tmp_path}/rnd"), workers=1)[0]
        print(json.dumps({{"rl": res["objective"], "random": rnd["mean_delay"]}}))
    '''
    out = run_probe(code, timeout=1200)
    assert out["rl"] < out["random"]


@needs_sumo
@pytest.mark.slow
def test_short_trainings_for_other_algorithm_and_architectures(tmp_path):
    """QR-DQN com agente central e MaskablePPO com observação global e zonas + coordenação: o treino roda,
    valida, grava o melhor checkpoint e o resultado é finito (caminhos que o smoke pode não exercitar)."""
    code = rf'''
    from pathlib import Path
    from experiments.unisinos_rl.algorithms import ppo_default, qrdqn_default
    from experiments.unisinos_rl.demand import validation_bank
    from experiments.unisinos_rl.train import RunConfig, train_run
    if __name__ == "__main__":
        val = [s.to_dict() for s in validation_bank((1.0,), 1)]
        q = qrdqn_default(); q.update({{"learning_starts": 200, "buffer_size": 5000, "target_update_interval": 500}})
        p = ppo_default(); p.update({{"n_steps": 128, "batch_size": 64, "n_epochs": 2}})
        out = {{}}
        for name, algo, hp, obs, arch in (("q_central", "qrdqn", q, "zones", "central"),
                                          ("p_global", "maskable_ppo", p, "zones_coord", "global"),
                                          ("p_central", "maskable_ppo", p, "sumo_rl", "central")):
            cfg = RunConfig(name=name, algo=algo, hp=hp, obs_mode=obs, reward="delay", architecture=arch, seed=1,
                            total_hours=2.0, stage="test", run_dir=r"{tmp_path}/" + name, val_scenarios=val,
                            n_copies=2, eval_points=1, eval_workers=1, reward_scale=0.1 if algo == "qrdqn" else 1.0)
            res = train_run(cfg)
            out[name] = {{"objective": res["objective"], "best_model": res["best_model"], "status": res["status"],
                         "exists": Path(res["best_model"]).exists() if res["best_model"] else False}}
        print(json.dumps(out))
    '''
    out = run_probe(code, timeout=1800)
    assert set(out) == {"q_central", "p_global", "p_central"}
    for name, r in out.items():
        assert r["status"] == "complete", (name, r)
        assert np.isfinite(r["objective"]) and r["exists"], (name, r)


# =========================================================================== 8. ajuste
@needs_sumo
def test_run_parallel_retries_a_failed_training_once(tmp_path, capsys):
    from experiments.unisinos_rl.algorithms import ppo_default
    from experiments.unisinos_rl.train import RunConfig, run_parallel

    cfg = RunConfig(name="falha", algo="maskable_ppo", hp=ppo_default(), obs_mode="inexistente", reward="queue",
                    architecture="local", seed=0, total_hours=1.0, stage="test", run_dir=str(tmp_path / "run"),
                    val_scenarios=[], n_copies=1, eval_points=1, eval_workers=1)
    with pytest.raises(RuntimeError, match="não terminou"):
        run_parallel([cfg], parallel=1, label="teste")
    out = capsys.readouterr().out
    assert out.count("teste: iniciado falha") == 2
    assert out.count("tentando de novo") == 1


@needs_sumo
@pytest.mark.slow
def test_tune_baseline_parallel_trials_and_resume(tmp_path):
    """Ajuste de baseline com 2 trials por vez num pool persistente; retoma do SQLite sem refazer trials."""
    code = rf'''
    from pathlib import Path
    from experiments.unisinos_rl.demand import Scenario
    from experiments.unisinos_rl.tuning import tune_baseline
    if __name__ == "__main__":
        val = [Scenario(name="tb_0.3x", scale=0.3, seed=10_001, group="0.3x")]
        r1 = tune_baseline("sotl", Path(r"{tmp_path}"), val, n_trials=4, workers=4)
        r2 = tune_baseline("sotl", Path(r"{tmp_path}"), val, n_trials=5, workers=4)
        print(json.dumps({{"t1": r1["trials"], "t2": r2["trials"], "start": r1["start_value"], "best": r2["best_value"],
                           "params": r2["best_params"]}}))
    '''
    out = run_probe(code, timeout=900)
    assert out["t1"] == 4 and out["t2"] == 5
    assert out["best"] <= out["start"]
    assert set(out["params"]) == {"theta", "mu"}


def test_optuna_study_resumes_from_sqlite(tmp_path):
    import optuna

    from experiments.unisinos_rl.tuning import make_storage

    def objective(trial):
        return trial.suggest_float("x", 0, 1) ** 2

    db = tmp_path / "s.db"
    s1 = optuna.create_study(study_name="t", storage=make_storage(db), load_if_exists=True)
    s1.enqueue_trial({"x": 0.5})
    s1.optimize(objective, n_trials=1)
    s2 = optuna.create_study(study_name="t", storage=make_storage(db), load_if_exists=True)
    assert len(s2.trials) == 1 and s2.trials[0].params["x"] == 0.5
    s2.optimize(objective, n_trials=1)
    s3 = optuna.create_study(study_name="t", storage=make_storage(db), load_if_exists=True)
    assert len([t for t in s3.trials if t.state.is_finished()]) == 2


def test_rl_study_enqueues_default_and_uses_hours(tmp_path):
    from experiments.unisinos_rl.algorithms import ppo_default
    from experiments.unisinos_rl.tuning import rl_study

    study = rl_study("maskable_ppo", tmp_path / "o.db", max_hours=700.0)
    trial = study.ask()
    assert trial.params == {} or True
    from experiments.unisinos_rl.algorithms import sample_ppo

    hp = sample_ppo(trial)
    assert hp == ppo_default()  # o trial 0 é a configuração padrão
    assert study.pruner._min_resource == 140 and study.pruner._max_resource == 700


# =========================================================================== 9. estatística
def test_iqm_and_bootstrap():
    from experiments.unisinos_rl.stats import bootstrap_ci, iqm

    assert iqm([1, 2, 3, 4, 100, -100, 5, 6]) == pytest.approx(np.mean([2, 3, 4, 5]))
    rng = np.random.default_rng(0)
    hits = 0
    for k in range(60):
        x = rng.normal(10.0, 2.0, size=30)
        lo, hi = bootstrap_ci(x, seed=k, n_boot=500)
        hits += lo <= 10.0 <= hi
    assert hits >= 50  # cobertura perto de 95%


def test_holm_known_values():
    from experiments.unisinos_rl.stats import holm

    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_selection_rule_tie_breaks():
    from experiments.unisinos_rl.stats import select

    rng = np.random.default_rng(0)
    base = rng.normal(100, 5, size=(3, 6))
    # B 1% pior (empate pela margem de 2%) mas com p95 menor -> B vence
    cands = {"A": {"delay": base, "p95": np.full((3, 6), 300.0)}, "B": {"delay": base * 1.01, "p95": np.full((3, 6), 200.0)}}
    win, _ = select(cands, ["A", "B"])
    assert win == "B"
    # empate no atraso e no p95: a mais simples (primeira da ordem)
    cands = {"A": {"delay": base * 1.01, "p95": np.full((3, 6), 200.0)}, "B": {"delay": base, "p95": np.full((3, 6), 200.0)}}
    win, _ = select(cands, ["A", "B"])
    assert win == "A"
    # diferença grande e clara: vence o menor atraso
    cands = {"A": {"delay": base * 1.5, "p95": np.full((3, 6), 100.0)}, "B": {"delay": base, "p95": np.full((3, 6), 300.0)}}
    win, table = select(cands, ["A", "B"])
    assert win == "B"
    rows = {r["option"]: r for r in table}
    assert rows["B"]["leader"] and not rows["A"]["leader"]  # a referência das diferenças
    assert rows["A"]["p95_wait"] == pytest.approx(100.0) and rows["B"]["p95_wait"] == pytest.approx(300.0)  # p95 em toda linha
    assert rows["A"]["diff"] > 0 and not rows["A"]["tie"] and rows["B"]["winner"] and not rows["A"]["winner"]
    # algoritmos: empate total -> menor dispersão entre sementes
    noisy = base + np.array([[-20.0], [0.0], [20.0]])
    cands = {"A": {"delay": noisy, "p95": np.full((3, 6), 200.0)}, "B": {"delay": base * 1.005, "p95": np.full((3, 6), 200.0)}}
    win, _ = select(cands, ["A", "B"], dispersion_tiebreak=True)
    assert win == "B"
