# Treino de RL da Av. Unisinos: como rodar

Pipeline completo para os dois semáforos da rede do repositório `networks` (`sumo_rl/nets/unisinos-networks/`). As escolhas e as referências estão em [METODOLOGIA.md](METODOLOGIA.md).

## Pré-requisitos

- SUMO 1.27.1 com `SUMO_HOME` definido.
- Dependências do extra `rl` (inclui optuna, scipy e libsumo 1.27.1):

```bash
cd ~/Documents/developer/projects/sumo-rl
uv sync --extra rl
```

## Comandos

```bash
# conferência rápida da instalação (~10 min no M5): todas as etapas e todos os caminhos do código, com orçamento mínimo
.venv/bin/python experiments/train_unisinos_rl.py smoke

# tudo, retomável; o caffeinate impede o Mac de dormir
caffeinate -i .venv/bin/python experiments/train_unisinos_rl.py all --budget full

# ou etapa por etapa
.venv/bin/python experiments/train_unisinos_rl.py prepare  --budget full
.venv/bin/python experiments/train_unisinos_rl.py screen   --budget full
.venv/bin/python experiments/train_unisinos_rl.py tune     --budget full
.venv/bin/python experiments/train_unisinos_rl.py ablate   --budget full
.venv/bin/python experiments/train_unisinos_rl.py train    --budget full
.venv/bin/python experiments/train_unisinos_rl.py evaluate --budget full
.venv/bin/python experiments/train_unisinos_rl.py report   --budget full

# assistir o melhor modelo no sumo-gui
.venv/bin/python experiments/train_unisinos_rl.py render --budget full [--scale 1.2]
```

Opções:

| Opção | O que faz |
|---|---|
| `--budget smoke\|standard\|full` | define o orçamento |
| `--workers N` | número de processos; o padrão são todos os núcleos |
| `--out DIR` | pasta de saída |
| `--force` | refaz uma etapa já concluída |

Se o processo for interrompido, rode o mesmo comando de novo:
- etapas concluídas são puladas (marcador `DONE.json`);
- os estudos do Optuna continuam do SQLite;
- treinos com `result.json` não são refeitos;
- na avaliação, só rodam os episódios que faltam.

## Orçamentos

| Etapa | smoke | standard | full |
|---|---|---|---|
| prepare | 2 trials por baseline | 60 trials por baseline | 150 trials por baseline |
| screen | 3 observações + 3 recompensas (5 configurações) × 1 semente × 5k passos | 9 × 2 × 300k | 9 × 3 × 500k |
| tune | 2 trials × 5k por algoritmo | 30 trials (≤600k) + top-2 × 2 sementes | 60 trials (≤1M) + top-3 × 3 sementes |
| ablate | 3 arquiteturas × 1 semente × 10k | 3 sementes × 600k | 5 sementes × 1M |
| train | 1 × 10k | 5 sementes × 1M | 10 sementes × 2M |
| evaluate | 1 episódio por cenário | 10 | 20 |

- 1M passos ≈ 700 horas simuladas (2 agentes × 720 decisões por hora).
- O `prepare` mede a velocidade da simulação na sua máquina e imprime o tempo estimado de cada orçamento (treino, ajuste dos baselines e avaliação). No M5: ~10 min no `smoke` (medido), ~5 h no `standard` e ~15 h no `full`.

## Saídas

```
outputs/unisinos-networks-rl/<orçamento>/
  protocol.json          regras pré-registradas, orçamento, sementes, versões dos pacotes
  prepare/               rede e zonas, correção de origens, capacidade, baselines ajustados, escalas, velocidade
  screen/                decisões de observação e recompensa, curvas
  tune/                  trials do Optuna (CSV), importância, revalidação, algoritmo escolhido
  ablate/                arquitetura escolhida
  train/summary.json     configuração final, sementes, melhores checkpoints e curvas
  evaluate/episodes.csv  uma linha por (método, episódio de teste) com todas as métricas
  report/relatorio.pdf   relatório; tables/ (CSV e .tex) e figures/ (PNG)
outputs/unisinos-networks-rl/_cache/   modelos, bancos do Optuna, tensorboard (fora do git)
```

## Testes

```bash
.venv/bin/python -m pytest tests/test_unisinos_rl.py -m "not slow"   # rápidos (~10 s)
.venv/bin/python -m pytest tests/test_unisinos_rl.py                  # inclui os lentos (~1,5 min)
```

## Arquivos

| Arquivo | Papel |
|---|---|
| `experiments/train_unisinos_rl.py` | entrada única (CLI) |
| `config.py` | caminhos, temporização, sementes, cenários, orçamentos, protocolo |
| `network.py` | grupos de movimento, zonas, saídas, transições, programas nativos |
| `demand.py` | demanda do Eduardo, correção de origens, gerador, bancos de validação e teste |
| `signals.py` | sinal (subclasse do `TrafficSignal` do SUMO-RL): transições, chamadas, máscaras |
| `sensing.py` | sensor por subscriptions: observação, recompensas, métricas por aproximação |
| `env.py` | ambiente (subclasse do `SumoEnvironment` do SUMO-RL) |
| `vecenv.py` | VecEnv próprio (truncamento, infos por linha, máscaras) |
| `controllers.py` | baselines nativos e em Python, política de RL |
| `evaluate.py` | episódio até esvaziar, tripinfo, métricas, execução em paralelo |
| `algorithms.py` | MaskablePPO, QR-DQN, configurações padrão, espaços de busca |
| `train.py` | treino com validação periódica e melhor checkpoint |
| `tuning.py` | Optuna (RL e baselines), revalidação, escalas de recompensa |
| `stats.py` | IQM, bootstrap, Wilcoxon + Holm, regra de seleção |
| `pipeline.py` | etapas e retomada |
| `report.py` | tabelas, figuras, LaTeX e PDF |
