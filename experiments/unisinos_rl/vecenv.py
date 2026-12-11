"""VecEnv próprio (no lugar do SuperSuit) para os dois agentes da Av. Unisinos.

Por que não SuperSuit: ele descarta o truncamento (o SB3 nunca faria bootstrap do
valor no fim por tempo, Pardo et al. 2018) e compartilha o mesmo dicionário de info
entre agentes. Aqui:
- 1 processo (spawn) por cópia do SUMO: o libsumo permite uma simulação por processo;
- cada linha do VecEnv é um par (cópia, agente);
- infos distintas por linha; no fim do episódio cada linha recebe
  `terminal_observation`, `TimeLimit.truncated` e `episode` (como o Monitor);
- reset automático com um cenário de treino novo;
- `action_masks` via `env_method` (o MaskablePPO usa), servidas do cache do último passo;
- `seed()` com a semântica do SB3: as sementes valem no próximo reset.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices

from . import config as C


def _make_env(kwargs: dict):
    os.environ.setdefault("LIBSUMO_AS_TRACI", "1")
    from .env import UnisinosEnv

    return UnisinosEnv(**kwargs)


def _worker(remote, parent_remote, env_kwargs: dict, env_factory: Optional[Callable]):
    parent_remote.close()
    try:
        env = env_factory(env_kwargs) if env_factory is not None else _make_env(env_kwargs)
        agents = list(env.agents)
        returns = np.zeros(len(agents))
        length = 0
        t0 = time.time()

        def rows(obs):
            return np.stack([obs[a] for a in agents]).astype(np.float32)

        def masks():
            m = env.action_masks()
            return np.stack([m[a] for a in agents])

        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                actions = {a: int(x) for a, x in zip(agents, data)}
                obs, rew, terminated, truncated, info = env.step(actions)
                obs_rows = rows(obs)
                rew_rows = np.array([rew[a] for a in agents], dtype=np.float64)
                returns += rew_rows
                length += 1
                done = bool(terminated or truncated)
                infos = [{} for _ in agents]
                if done:
                    summary = info.get("episode_summary", {})
                    for i in range(len(agents)):
                        infos[i]["terminal_observation"] = obs_rows[i].copy()
                        infos[i]["TimeLimit.truncated"] = bool(truncated and not terminated)
                        infos[i]["episode"] = {"r": float(returns[i]), "l": length, "t": round(time.time() - t0, 3)}
                        infos[i]["unisinos"] = summary
                    obs, _ = env.reset()
                    obs_rows = rows(obs)
                    returns[:] = 0.0
                    length = 0
                    t0 = time.time()
                remote.send((obs_rows, rew_rows, done, infos, masks()))
            elif cmd == "reset":
                seed = data
                if seed is not None:
                    env.run_seed = int(seed)
                    env.train_episode = 0
                obs, _ = env.reset()
                returns[:] = 0.0
                length = 0
                t0 = time.time()
                remote.send((rows(obs), masks()))
            elif cmd == "spec":
                remote.send((env.agent_observation_space, env.agent_action_space, agents))
            elif cmd == "get_attr":
                remote.send(getattr(env, data))
            elif cmd == "set_attr":
                setattr(env, data[0], data[1])
                remote.send(None)
            elif cmd == "env_method":
                name, args, kwargs = data
                remote.send(getattr(env, name)(*args, **kwargs))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            else:
                raise NotImplementedError(cmd)
    except KeyboardInterrupt:
        pass
    except Exception:
        try:
            remote.send(("__error__", traceback.format_exc()))
        except Exception:
            pass
        raise


class SumoVecEnv(VecEnv):
    """Linhas = (cópia do SUMO, agente). Uma cópia por processo."""

    def __init__(self, env_kwargs: Sequence[dict], start_method: str = "spawn", env_factory: Optional[Callable] = None):
        self.n_copies = len(env_kwargs)
        ctx = mp.get_context(start_method)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(self.n_copies)])
        self.processes = []
        for work_remote, remote, kwargs in zip(work_remotes, self.remotes, env_kwargs):
            p = ctx.Process(target=_worker, args=(work_remote, remote, dict(kwargs), env_factory), daemon=True)
            p.start()
            self.processes.append(p)
            work_remote.close()
        self.remotes[0].send(("spec", None))
        obs_space, act_space, agents = self._recv(self.remotes[0])
        self.agents_per_copy = len(agents)
        self.agent_names = agents
        self.waiting = False
        self.closed = False
        self._masks = np.ones((self.n_copies * self.agents_per_copy, act_space.n), dtype=bool)
        super().__init__(self.n_copies * self.agents_per_copy, obs_space, act_space)

    @staticmethod
    def _recv(remote):
        msg = remote.recv()
        if isinstance(msg, tuple) and len(msg) == 2 and isinstance(msg[0], str) and msg[0] == "__error__":
            raise RuntimeError(f"erro no worker do SUMO:\n{msg[1]}")
        return msg

    def _rows(self, copy: int) -> slice:
        return slice(copy * self.agents_per_copy, (copy + 1) * self.agents_per_copy)

    # ------------------------------------------------------------------ API do SB3
    def reset(self):
        """Reinicia todas as cópias (as sementes de seed() valem aqui)."""
        for c, remote in enumerate(self.remotes):
            remote.send(("reset", self._seeds[c * self.agents_per_copy]))
        obs = []
        for c, remote in enumerate(self.remotes):
            o, m = self._recv(remote)
            obs.append(o)
            self._masks[self._rows(c)] = m
        self._reset_seeds()
        self._reset_options()
        return np.concatenate(obs)

    def step_async(self, actions: np.ndarray) -> None:
        """Envia as ações de cada cópia."""
        actions = np.asarray(actions).reshape(-1)
        for c, remote in enumerate(self.remotes):
            remote.send(("step", actions[self._rows(c)]))
        self.waiting = True

    def step_wait(self):
        """Recebe (obs, recompensas, fins, infos) e guarda as máscaras do próximo passo."""
        obs, rews, dones, infos = [], [], [], []
        for c, remote in enumerate(self.remotes):
            o, r, d, inf, m = self._recv(remote)
            obs.append(o)
            rews.append(r)
            dones.extend([d] * self.agents_per_copy)
            infos.extend(inf)
            self._masks[self._rows(c)] = m
        self.waiting = False
        return np.concatenate(obs), np.concatenate(rews).astype(np.float32), np.array(dones, dtype=bool), infos

    def action_masks(self) -> np.ndarray:
        """Máscaras de todas as linhas (as mesmas que env_method('action_masks') devolve)."""
        return self._masks.copy()

    def close(self) -> None:
        """Fecha as simulações e os processos."""
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                try:
                    remote.recv()
                except EOFError:
                    pass
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.processes:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        self.closed = True

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> List[Any]:
        """Atributo por linha (consultado na cópia correspondente)."""
        idx = list(self._get_indices(indices))
        if attr_name == "render_mode":
            return [None for _ in idx]
        if attr_name == "action_masks":
            return [self.action_masks for _ in idx]
        out = []
        cache: Dict[int, Any] = {}
        for i in idx:
            c = i // self.agents_per_copy
            if c not in cache:
                self.remotes[c].send(("get_attr", attr_name))
                cache[c] = self._recv(self.remotes[c])
            out.append(cache[c])
        return out

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        """Define um atributo nas cópias das linhas indicadas."""
        copies = sorted({i // self.agents_per_copy for i in self._get_indices(indices)})
        for c in copies:
            self.remotes[c].send(("set_attr", (attr_name, value)))
            self._recv(self.remotes[c])

    def env_method(self, method_name: str, *method_args, indices: VecEnvIndices = None, **method_kwargs) -> List[Any]:
        """Chama um método; `action_masks` sai do cache (uma máscara por linha)."""
        idx = list(self._get_indices(indices))
        if method_name == "action_masks":
            return [self._masks[i].copy() for i in idx]
        out = []
        cache: Dict[int, Any] = {}
        for i in idx:
            c = i // self.agents_per_copy
            if c not in cache:
                self.remotes[c].send(("env_method", (method_name, method_args, method_kwargs)))
                cache[c] = self._recv(self.remotes[c])
            out.append(cache[c])
        return out

    def env_is_wrapped(self, wrapper_class, indices: VecEnvIndices = None) -> List[bool]:
        """Nenhum wrapper do gymnasium é usado."""
        return [False for _ in self._get_indices(indices)]


def make_vec_env(
    n_copies: int,
    obs_mode: str,
    reward: str,
    architecture: str,
    run_seed: int,
    stage: str,
    workdir: str,
    reward_scale: float = 1.0,
) -> SumoVecEnv:
    """VecEnv de treino com `n_copies` cópias do SUMO."""
    kwargs = [
        dict(
            obs_mode=obs_mode,
            reward=reward,
            architecture=architecture,
            mode="train",
            run_seed=run_seed,
            copy_index=c,
            stage=stage,
            workdir=os.path.join(workdir, f"copy{c}"),
            reward_scale=reward_scale,
        )
        for c in range(n_copies)
    ]
    return SumoVecEnv(kwargs)
