"""Algoritmos finalistas (MaskablePPO e QR-DQN), configurações padrão e espaços de busca do Optuna.

Por que estes dois (METODOLOGIA.md, seção 4): no RESCO (Ault & Sharon 2021) o DQN
independente é o mais robusto e o PPO independente vence quando converge; no 4x4 do
usuário o PPO ficou muito à frente do QR-DQN/DQN sem ajuste. As duas famílias
recebem o mesmo orçamento de ajuste. A2C e DQN ficam de fora (o A2C travou no 4x4 e
o QR-DQN superou o DQN).

Espaços de busca baseados no RL Baselines3 Zoo (Raffin).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO, QRDQN
from stable_baselines3.common.vec_env import VecEnv, VecNormalize


NET_ARCHS = {"64x2": [64, 64], "128x2": [128, 128], "256x2": [256, 256], "256x3": [256, 256, 256]}
ACTIVATIONS = {"tanh": th.nn.Tanh, "relu": th.nn.ReLU}


def ppo_default() -> Dict[str, Any]:
    """PPO do 4x4 do usuário (lr 3e-4, batch 256, 10 épocas, γ 0,99, λ 0,95, rede 256²)."""
    return {
        "learning_rate": 3e-4,
        "lr_schedule": "constant",
        "n_steps": 1024,
        "batch_size": 256,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "net_arch": "256x2",
        "activation": "tanh",
        "ortho_init": True,
    }


def qrdqn_default() -> Dict[str, Any]:
    """QR-DQN de partida (valores do Zoo adaptados a 8 linhas por passo)."""
    return {
        "learning_rate": 1e-4,
        "buffer_size": 300_000,
        "learning_starts": 10_000,
        "batch_size": 128,
        "train_freq": 1,
        "gradient_steps": 1,
        "target_update_interval": 10_000,
        "exploration_fraction": 0.2,
        "exploration_final_eps": 0.05,
        "gamma": 0.99,
        "n_quantiles": 50,
        "net_arch": "256x2",
        "max_grad_norm": 10.0,
    }


DEFAULTS = {"maskable_ppo": ppo_default, "qrdqn": qrdqn_default}


def sample_ppo(trial) -> Dict[str, Any]:
    """Espaço do PPO (seção 5 do METODOLOGIA.md)."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        "lr_schedule": trial.suggest_categorical("lr_schedule", ["constant", "linear"]),
        "n_steps": trial.suggest_categorical("n_steps", [128, 256, 512, 1024]),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
        "n_epochs": trial.suggest_categorical("n_epochs", [3, 5, 10, 20]),
        "gamma": trial.suggest_categorical("gamma", [0.9, 0.95, 0.98, 0.99, 0.995]),
        "gae_lambda": trial.suggest_categorical("gae_lambda", [0.8, 0.9, 0.95, 0.98, 1.0]),
        "clip_range": trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3]),
        "ent_coef": trial.suggest_float("ent_coef", 1e-6, 0.03, log=True),
        "vf_coef": trial.suggest_float("vf_coef", 0.2, 1.0),
        "max_grad_norm": trial.suggest_categorical("max_grad_norm", [0.3, 0.5, 1.0, 2.0]),
        "net_arch": trial.suggest_categorical("net_arch", list(NET_ARCHS)),
        "activation": trial.suggest_categorical("activation", list(ACTIVATIONS)),
        "ortho_init": trial.suggest_categorical("ortho_init", [True, False]),
    }


def sample_qrdqn(trial) -> Dict[str, Any]:
    """Espaço do QR-DQN. Razão de replay explícita: gradient_steps / (train_freq × linhas)."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        "buffer_size": trial.suggest_categorical("buffer_size", [50_000, 100_000, 300_000, 1_000_000]),
        "learning_starts": trial.suggest_categorical("learning_starts", [1_000, 5_000, 10_000, 20_000]),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "train_freq": trial.suggest_categorical("train_freq", [1, 2, 4]),
        "gradient_steps": trial.suggest_categorical("gradient_steps", [1, 2, 4]),
        "target_update_interval": trial.suggest_categorical("target_update_interval", [1_000, 5_000, 10_000, 20_000]),
        "exploration_fraction": trial.suggest_float("exploration_fraction", 0.05, 0.5),
        "exploration_final_eps": trial.suggest_float("exploration_final_eps", 0.01, 0.1),
        "gamma": trial.suggest_categorical("gamma", [0.9, 0.95, 0.98, 0.99, 0.995]),
        "n_quantiles": trial.suggest_categorical("n_quantiles", [25, 50, 100, 200]),
        "net_arch": trial.suggest_categorical("net_arch", list(NET_ARCHS)),
        "max_grad_norm": trial.suggest_categorical("max_grad_norm", [1.0, 10.0]),
    }


SAMPLERS = {"maskable_ppo": sample_ppo, "qrdqn": sample_qrdqn}


def linear_schedule(initial: float) -> Callable[[float], float]:
    """Decaimento linear até 0 ao longo do orçamento passado ao learn()."""

    def schedule(progress_remaining: float) -> float:
        return progress_remaining * initial

    return schedule


def wrap_env(algo: str, venv: VecEnv, gamma: float) -> VecEnv:
    """PPO: VecNormalize só na recompensa, com o γ do modelo. QR-DQN: sem normalização móvel
    (ela deslocaria os alvos já guardados no replay); usa a escala fixa do prepare."""
    if algo == "maskable_ppo":
        return VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=gamma, clip_reward=10.0)
    return venv


def make_model(algo: str, hp: Dict[str, Any], env: VecEnv, seed: int, tensorboard_log: Optional[str] = None, verbose: int = 0):
    """Instancia o modelo do SB3 com os hiperparâmetros dados."""
    hp = dict(hp)
    net = NET_ARCHS[hp.pop("net_arch")]
    if algo == "maskable_ppo":
        lr = hp.pop("learning_rate")
        schedule = hp.pop("lr_schedule")
        activation = ACTIVATIONS[hp.pop("activation")]
        ortho = hp.pop("ortho_init")
        return MaskablePPO(
            "MlpPolicy",
            env,
            learning_rate=linear_schedule(lr) if schedule == "linear" else lr,
            policy_kwargs={"net_arch": net, "activation_fn": activation, "ortho_init": ortho},
            seed=seed,
            device="cpu",
            verbose=verbose,
            tensorboard_log=tensorboard_log,
            **hp,
        )
    if algo == "qrdqn":
        n_quantiles = hp.pop("n_quantiles")
        train_freq = hp.pop("train_freq")
        return QRDQN(
            "MlpPolicy",
            env,
            train_freq=(train_freq, "step"),
            policy_kwargs={"net_arch": net, "n_quantiles": n_quantiles},
            optimize_memory_usage=False,
            replay_buffer_kwargs={"handle_timeout_termination": True},
            seed=seed,
            device="cpu",
            verbose=verbose,
            tensorboard_log=tensorboard_log,
            **hp,
        )
    raise ValueError(algo)


def load_model(algo: str, path: str):
    """Carrega um modelo salvo (só para inferência)."""
    cls = {"maskable_ppo": MaskablePPO, "qrdqn": QRDQN}[algo]
    return cls.load(path, device="cpu")


def replay_ratio(hp: Dict[str, Any], rows: int) -> float:
    """Passos de gradiente por transição do QR-DQN."""
    return hp["gradient_steps"] / (hp["train_freq"] * rows)


def describe_hp(algo: str, hp: Dict[str, Any], rows: int = 8) -> Dict[str, Any]:
    """Hiperparâmetros com derivados úteis para o relatório."""
    out = dict(hp)
    if algo == "qrdqn":
        out["replay_ratio"] = round(replay_ratio(hp, rows), 4)
    if algo == "maskable_ppo":
        out["rollout_size"] = hp["n_steps"] * rows
    return out


def predict_rows(model, obs: np.ndarray, masks: Optional[np.ndarray]) -> np.ndarray:
    """Ações determinísticas por linha (máscara só no PPO)."""
    if isinstance(model, MaskablePPO):
        acts, _ = model.predict(obs, deterministic=True, action_masks=masks)
    else:
        acts, _ = model.predict(obs, deterministic=True)
    return np.asarray(acts).reshape(-1)


def hp_tuple(hp: Dict[str, Any]) -> Tuple:
    """Chave hashável de uma configuração (para deduplicar)."""
    return tuple(sorted(hp.items()))
