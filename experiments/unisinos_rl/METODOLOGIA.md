# Metodologia: RL para os dois semáforos da Av. Unisinos

Este documento explica cada escolha do pipeline `experiments/train_unisinos_rl.py`: o que foi feito, por quê e com base em quê. Como rodar está no [README.md](README.md).

## 1. Objetivo e princípio

O objetivo é treinar o melhor controlador por aprendizado por reforço (RL) para os dois semáforos da rede da Av. Unisinos, do repositório `networks` (Eduardo). Esse controlador é comparado, de forma justa, com os controladores clássicos.

Toda escolha é feita por dados de **validação**, com regras gravadas **antes** de qualquer resultado: observação, recompensa, algoritmo, hiperparâmetros e arquitetura. As regras ficam em `protocol.json`. O conjunto de **teste** só é usado no fim, na etapa `evaluate`.

## 2. O que a literatura diz e o que tiramos dela

| Tema | Evidência | Decisão |
|---|---|---|
| Algoritmo | RESCO (Ault & Sharon, NeurIPS 2021; feito sobre o SUMO-RL): o DQN independente é o mais robusto (~100 episódios); o PPO independente vence quando converge, mas é instável (~1400 episódios); compartilhar parâmetros sem identificar o agente (MPLight) divergiu. CIKM 2022: aprendizes independentes superam QMIX e MAPPO. No 4x4 do usuário, sem ajuste, o PPO ficou à frente de QR-DQN e DQN. | As duas famílias líderes disputam com o **mesmo orçamento de ajuste**: MaskablePPO e QR-DQN. |
| Recompensa | Cabrejas-Egea et al. 2020 (30 recompensas): a velocidade média foi a melhor e a fila veio logo atrás; recompensas de diferença, como a padrão do SUMO-RL, ficaram entre as piores. No 4x4 do usuário, a fila venceu. Minimizar a fila equivale a minimizar o tempo total parado (Wei et al., survey). Yan et al. 2020: espera elevada a um expoente maior que 1 troca eficiência por equidade. | Triagem de 7 recompensas (seção 6), todas integradas segundo a segundo. |
| Hiperparâmetros | Eimer et al. (ICML 2023): otimizadores de hiperparâmetros são melhores que grade ou ajuste manual. Recomendam separar as sementes de ajuste das de teste e revalidar os melhores com sementes novas. Espaços de busca: RL Baselines3 Zoo (Raffin). | Optuna (TPE + Hyperband), revalidação do top-k com sementes novas. |
| Multiagente | Terry et al. 2020: preencher a observação até um tamanho comum e acrescentar o id do agente permite compartilhar parâmetros entre agentes heterogêneos. Huang & Ontañón 2022: mascarar ações inválidas melhora o gradiente de política. | Parâmetros compartilhados + id do agente + máscara de ações. |
| Robustez | Kwesiga et al. 2026: treinar com demanda diversa manteve o RL acima do atuado em cenários novos. | Demanda estocástica a cada episódio, com escala sorteada. |
| Avaliação | Agarwal et al. 2021: várias sementes, IQM, IC por bootstrap e probabilidade de melhoria. Pardo et al. 2018: um episódio que acaba por limite de tempo exige bootstrap do valor. | IQM + bootstrap estratificado; VecEnv que marca truncamento. |
| Temporização | FHWA, *Signal Timing Manual*, cap. 5; avenida a 50 km/h: verde mínimo de 7–15 s, verde máximo de 40–60 s, amarelo ≈ 3,3 s (fórmula do ITE), vermelho de limpeza de 0,5–2 s. | Amarelo 3 s, limpeza 1 s, verde mínimo 10 s, verde máximo 60 s. |
| Baselines | Max-Pressure (Varaiya 2013), competitivo no RESCO; SOTL (Gershenson 2005); delay-based do SUMO (Oertel & Wagner 2011); tempo fixo otimizado. | Todos implementados e ajustados na validação. |

## 3. A rede do Eduardo e os ajustes

Os arquivos do Eduardo (`sumo_rl/nets/unisinos-networks/`) **não são alterados**. Tudo é derivado deles por código. Por isso, uma atualização no repositório `networks` é absorvida rodando `prepare` de novo. A impressão digital (sha256) dos arquivos vai para `prepare/network.json` e para o relatório.

| # | Problema (medido) | Ajuste | Por quê |
|---|---|---|---|
| 1 | Os dois semáforos são `actuated`: o "Fixed-Time" do SUMO-RL era, na verdade, o atuado. | A cópia estática do plano dele vira o **tempo fixo nominal**. O atuado dele vira um baseline à parte. Acrescentamos um **tempo fixo otimizado**. | Sem tempo fixo de verdade, a comparação clássica fica errada. |
| 2 | 2700 veículos com horários fixos: o tráfego é idêntico em todo episódio. | Demanda nova a cada episódio: reamostramos as 547 rotas e os tipos dele, com N ~ Poisson(2700·s) e partidas ~ U(0, 3600). O perfil dele é plano (200–247 veículos a cada 5 min). | Evita decorar uma realização do tráfego e separa treino, validação e teste. |
| 3 | Faixas controladas curtíssimas (0,1 m na saída leste do campus; 10,8, 13,7 e 22 m). Só 356 dos 2700 veículos nascem nas bordas da rede. A observação do SUMO-RL satura com 1 carro. | **Zonas de detecção** de até 200 m a montante (como no RESCO), com classificação pela rota (seção 5). | O agente precisa ver as filas reais. |
| 4 | Temporização padrão do SUMO-RL: amarelo de 2 s, sem vermelho de limpeza, verde mínimo de 5 s, sem verde máximo. | Amarelo de 3 s, limpeza de 1 s, verde mínimo de 10 s, verde máximo de 60 s (só com demanda conflitante), decisão a cada 5 s, igual para todos os controladores adaptativos. | Realismo (FHWA) e comparação justa. |
| 5 | `--random` do SUMO usa o relógio em segundos: cópias paralelas recebem tráfego **idêntico**. | Semente explícita por episódio, derivada de (execução, cópia, etapa, episódio). As faixas de treino, validação e teste são disjuntas. | Diversidade real e reprodutibilidade. |
| 6 | O SuperSuit descarta o truncamento (o SB3 nunca faria bootstrap do valor em 3600 s) e compartilha o dicionário de info entre os agentes. | VecEnv próprio (`vecenv.py`). | Corrige um viés no valor perto do fim do episódio. |
| 7 | **Com libsumo, o SUMO-RL trava no 1º passo nesta rede** (medido). | O sinal comanda as luzes por estado (`setRedYellowGreenState`) e nunca toca no programa do Eduardo. Os baselines nativos têm programas próprios em arquivo adicional. | O SUMO-RL substitui o programa "0" no lugar: o tipo continua `actuated` e as fases novas ficam com minDur/maxDur inválidos. Sem libsumo tudo fica ~2× mais lento. |
| 8 | 503 retornos imediatos. Mais de mil veículos passam 2× pelo mesmo semáforo. No oeste há um laço de ~45 m (saída → retorno de 1,4 m → aproximação leste). | Mantidos, porque são o modelo de demanda dele. O laço entra na observação como ocupação de saída. | É a escolha dele; o laço é o principal risco de travamento e precisa estar visível. |
| 9 | Saturação: o atuado dele perde muito a partir de 1,2× e a rede supersatura a partir de 1,4×. | Escala de treino s ~ U(0,6; 1,3). Teste em 0,8, 1,0 e 1,2. Estresse (1,4× e OD deslocada) relatado à parte. | Treinar onde o controle adaptativo faz diferença, com margem sobre o teste. |
| 10 | **561 veículos/h (21%) nascem em arestas onde não cabem 2 carros (< 15 m)**, inclusive em cima da retenção da saída leste do campus (0,1 m). Com o atuado, os veículos dessa saída esperavam minutos para entrar na rede. | A origem passa para a aresta anterior, se ela não for controlada por semáforo (escolha determinística: a mais longa). Senão, passa para a aresta seguinte da rota. Um teste verifica que todas as 547 rotas continuam conexas e com a mesma sequência de semáforos. | A fila fica física e visível para todos os controladores. Sem isso, o RL ganharia por um artefato da geração aleatória de viagens. |
| 11 | A estatística do próprio SUMO ignora quem não entrou ou não terminou. | A métrica principal considera **todos** os veículos da demanda (seção 9). | Senão, um controlador que deixa carros presos fora da rede parece melhor do que é. |
| 12 | Inserção: o padrão do SUMO coloca todo veículo na faixa da direita (`departLane="first"`), o que força trocas de faixa em arestas curtas. | Nos cenários gerados, `departLane="best"` (a faixa que leva à rota com menos trocas). O cenário "como está" mantém o arquivo original. | Evita bloqueios artificiais na inserção. |

O relatório também traz o cenário **como está** (arquivo original, sem correção), para mostrar o tamanho do artefato.

## 4. Controle (MDP)

- **Agentes:** 2. O semáforo oeste tem 2 fases verdes e o leste tem 3. As fases são as do Eduardo, detectadas pelo mesmo critério do SUMO-RL.
- **Decisão:** a cada 5 s, o agente escolhe qual fase verde fica, em qualquer ordem.
- **Troca de fase:**
  - amarelo de 3 s;
  - 1 s de vermelho de limpeza, só para os movimentos que terminam (os que continuam seguem verdes);
  - verde novo.
  - Exemplo no leste, P0→P1: `GGrrrryy` → `GGrrrrrr` → `GGGGrrrr`.
- **Verde mínimo:** 10 s.
- **Verde máximo:** 60 s, que só vale com **chamada** numa fase conflitante. Sem demanda, a fase pode descansar no verde, como num atuado real.
- **Chamada:** veículo na zona do grupo ou aguardando inserção nela. A mesma definição vale para as máscaras, o verde máximo, o Max-Pressure, a LQF e o SOTL.
- **Granularidade:** a transição dura 4 s e a decisão é a cada 5 s. Por isso o verde mínimo efetivo é 11 s e o verde máximo termina entre 61 e 66 s.
- **Máscara de ações:**
  - durante o verde mínimo, só "manter" é válido;
  - no verde máximo com chamada conflitante, valem todas as ações menos "manter";
  - a 3ª ação do oeste existe só para igualar os espaços e nunca é válida;
  - toda linha da máscara tem ao menos uma ação válida (uma linha toda falsa daria NaN no MaskablePPO).
- **Como cada algoritmo trata a máscara:**
  - o PPO a usa diretamente (MaskablePPO);
  - no QR-DQN, uma ação inválida vira "manter", o que tem efeito idêntico no ambiente. No verde máximo, a troca vai para a fase conflitante de maior demanda.
- **Travamento:** o teleporte está desligado, como na rede do Eduardo.
  - O episódio nunca *termina* por travamento: o agente aprenderia que travar encerra a punição.
  - No treino, após 300 s sem nenhum movimento nas zonas, o episódio é *truncado* com bootstrap do valor, para não desperdiçar amostras.
  - Na avaliação, o episódio vai até o teto (5400 s) e fica marcado.

## 5. Observação

Cada veículo dentro de uma zona é atribuído ao grupo do movimento que fará na **próxima** passagem pela aproximação, lida na rota a partir do índice atual. Quem sai da zona antes (por exemplo, quem faz o retorno) não conta.

Os veículos aguardando inserção contam na zona de onde vão nascer. A espera é medida **dentro da zona**: a espera acumulada do SUMO carrega a espera do semáforo anterior.

| Bloco | Conteúdo |
|---|---|
| Por grupo (5 atributos) | parados/capacidade, veículos/capacidade, aguardando inserção (1 − e^(−n/5)), maior espera na zona (1 − e^(−w/60)), velocidade média/limite |
| Saídas | ocupação dos primeiros 50 m de cada saída (inclui o laço do retorno no oeste) |
| Fase | fase atual (one-hot), verde decorrido/máximo, "pode trocar", "verde máximo ativo" |
| Agente | id do agente (one-hot) e preenchimento até o tamanho comum (31) |

Na triagem são comparadas três observações:
- (a) SUMO-RL padrão: densidade e fila só nas faixas controladas;
- (b) zonas;
- (c) zonas mais a fase e o tempo do outro semáforo.

## 6. Recompensa

Todas as candidatas medem um custo **a cada segundo simulado**, nas zonas do semáforo e incluindo os seus veículos aguardando inserção. A recompensa é a média nos 5 s da decisão. O SUMO-RL, em vez disso, tira uma foto no instante da decisão.

| Candidata | Custo por segundo | Somado no tempo, minimiza |
|---|---|---|
| fila | parados + aguardando inserção | tempo total parado (Σ W_i) |
| atraso | Σ(1 − v/v_lim) + aguardando inserção | atraso total (time loss), a métrica principal |
| espera^0,5 | Σ w_i^0,5 | Σ W_i^1,5: meio-termo entre eficiência e equidade |
| espera | Σ w_i | Σ W_i²/2: pune mais as esperas longas |
| velocidade | média de v/v_lim (parado ou não inserido = 0) | a melhor em Cabrejas-Egea |
| pressão | saída − entrada nas zonas | inspirada no Max-Pressure |
| diff-waiting-time | a padrão do SUMO-RL, como está | referência; entre as piores na literatura |

**Escala:**
- PPO: `VecNormalize` só na recompensa, recriado em cada treino com o γ do treino. O corte em ±10 satura os custos de travamento, o que é aceitável e fica registrado.
- QR-DQN: escala fixa (1/desvio-padrão sob o Max-Pressure, medida no `prepare`). Uma normalização móvel deslocaria os alvos já guardados no replay buffer.

## 7. Seleção pré-registrada

A mesma regra vale para observação, recompensa, algoritmo e arquitetura:

1. vence o menor atraso médio na validação;
2. é empate se a diferença for menor que 2% ou se o IC 95% da diferença pareada contiver 0 (bootstrap hierárquico: episódios pareados, sementes reamostradas dos dois lados);
3. no empate, vence o menor p95 da espera;
4. persistindo o empate, vence a opção mais simples (ordem das tabelas acima). Para algoritmos, vence o de menor dispersão entre sementes.

A **validação** usa as escalas 0,8, 1,0 e 1,2 × 2 sementes (10 000+i). O valor de cada treino é a média das 2 últimas avaliações determinísticas.

## 8. Algoritmos, ajuste e arquitetura

- **Finalistas:** MaskablePPO e QR-DQN (sb3-contrib), com parâmetros compartilhados e o id do agente. A2C e DQN ficam de fora: o A2C travou no 4x4 e o QR-DQN superou o DQN.
- **Triagem:** usa o PPO do 4x4 do usuário (lr 3e-4, n_steps 1024, batch 256, 10 épocas, γ 0,99, λ 0,95, clip 0,2, entropia 0,01, rede 256²).
- **Optuna:** um estudo por algoritmo, com a configuração padrão como trial 0.
  - Busca: TPE multivariado (10 trials iniciais aleatórios, `constant_liar` para trials em paralelo).
  - Poda: Hyperband com degraus em **horas simuladas**. O degrau mínimo é 20% do máximo, para reduzir o viés de horizonte curto.
  - Armazenamento: SQLite com heartbeat e repetição de trials que morrerem.
- **Espaço do PPO:**
  - lr log[1e-5, 1e-3], constante ou linear;
  - n_steps {128…1024}, batch {64…512}, épocas {3, 5, 10, 20};
  - γ {0,9…0,995}, λ {0,8…1};
  - clip {0,1; 0,2; 0,3}, entropia log[1e-6; 0,03], vf [0,2; 1], grad {0,3…2};
  - rede {64², 128², 256², 256³}, tanh/relu, ortho_init.
- **Espaço do QR-DQN:**
  - lr; buffer {50k…1M}; início {1k…20k}; batch {32…256};
  - razão de replay explícita (train_freq × gradient_steps); alvo a cada {1k…20k} transições;
  - exploração [0,05; 0,5] e ε final [0,01; 0,1]; γ;
  - quantis {25, 50, 100, 200}; rede; grad {1, 10};
  - `optimize_memory_usage` desligado (é incompatível com o tratamento de truncamento).
- **Revalidação:** o top-k de cada algoritmo é retreinado com sementes novas, e só então os algoritmos são comparados.
- **Paralelismo:** 4 cópias do SUMO (8 linhas de agente) fixas no ajuste e no treino final, para que o tamanho de rollout ajustado seja o usado depois.
- **Ablação de arquitetura** (com o vencedor e seus hiperparâmetros):
  - (A) descentralizado com observação local;
  - (B) descentralizado com observação global, que cobre a informação de um crítico centralizado tipo MAPPO;
  - (C) agente central com ação conjunta `Discrete(9)` = 3 × 3 (a máscara é o produto externo das máscaras dos dois
    semáforos; as 3 combinações com a ação de preenchimento do oeste nunca são válidas, então sobram 6) e recompensa somada.
  - O orçamento é em horas simuladas: o agente central tem 1 linha por cópia e recebe as mesmas horas com metade dos passos.
- **Final:** a configuração vencedora × N sementes, guardando o melhor checkpoint pela validação.

## 9. Avaliação

**Métrica principal:** atraso médio por veículo = timeLoss + atraso de inserção, sobre **todos** os veículos da demanda, inclusive os que não entraram e os que não terminaram (tripinfo com `write-unfinished` e `write-undeparted`). A demanda vai até 3600 s e a simulação continua, com o controlador ativo, até a rede esvaziar (teto de 5400 s): a fila deixada no fim é cobrada por inteiro.

**Demais métricas:**
- tempos: tempo de viagem e de espera, p95 e máximo da espera, paradas por veículo;
- fluxo: vazão até 3600 s, backlog em 3600 s, fila média e máxima;
- emissões e segurança: CO₂ por veículo (só no teste), teleportes, colisões e frenagens de emergência;
- sinal: trocas de fase por hora e fração de verde por fase, a partir do estado das luzes gravado a cada segundo para todos os controladores;
- atraso por aproximação (saídas do campus × avenida), medido pelo sensor: o tripinfo não separa veículos que cruzam 2×;
- episódios que travaram ou bateram no teto.

**Teste** (sementes 20 000+i, nos mesmos episódios para todos os métodos):
- escalas 0,8, 1,0 e 1,2;
- o arquivo do Eduardo com as origens corrigidas;
- o arquivo do Eduardo como está;
- robustez: 1,4× e OD deslocada (pesos por rota LogNormal(0; 0,5)).

**Estatística:**
- RL: IQM das sementes com IC 95% por bootstrap estratificado;
- baselines: média com IC 95% por bootstrap;
- RL × cada baseline nos mesmos episódios: Wilcoxon pareado com correção de Holm, taxa de vitória, probabilidade de melhoria e % de ganho.

**Métodos comparados:**

| Método | Detalhe |
|---|---|
| Tempo fixo nominal | plano do Eduardo como programa estático |
| Tempo fixo otimizado | ciclo comum, divisão dos verdes e defasagem otimizados na validação, com a nossa transição e verde ≥ 10 s |
| Atuado original | programa "0" do Eduardo, como está |
| Atuado otimizado | atuado do SUMO com **laços próprios a montante** (os detectores padrão cairiam em faixas de 0,1–22 m), com parâmetros otimizados |
| Delay-based | controlador do SUMO, com parâmetros otimizados |
| Max-Pressure | usa as zonas |
| LQF | fila mais longa primeiro, usa as zonas |
| SOTL | em Python, com as mesmas chamadas e máscaras; θ e µ otimizados |
| Aleatório | piso |
| RL final | N sementes (e as variantes da triagem e da ablação, à parte) |

**Relatório** (`report/relatorio.pdf`, gerado pela etapa `report`; tabelas em CSV e .tex, figuras em PNG):
- resumo: resultado na demanda nominal, comparação pareada com o atuado e com o melhor baseline, configuração escolhida e orçamento;
- rede e ajustes: mapa das zonas, correção de origens, varredura de capacidade, baselines ajustados e referências na validação;
- decisões: triagem de observação e de recompensa, algoritmo após a revalidação, ablação de arquitetura, hiperparâmetros finais, histórico e importância do Optuna, curvas de aprendizado (com os baselines da validação como referência). Cada tabela de decisão traz o atraso, o p95 da espera, a diferença pareada para a opção de menor atraso com IC 95% e o empate; a escolhida vem em negrito, com o critério que a decidiu;
- teste: atraso com IC 95% por cenário, comparações (Wilcoxon + Holm, vitórias, P(melhoria), ganho), variantes, boxplots, fila ao longo do tempo, linha do tempo das fases e atraso por aproximação;
- todas as métricas: uma tabela por cenário com todas as métricas acima, mais as que só contam os veículos que terminaram (como a estatística do SUMO), a fração de verde e de transição por fase e a média por segundo de cada recompensa candidata.

## 10. Engenharia

- **Continua sendo SUMO-RL:** `UnisinosEnv` é subclasse de `SumoEnvironment` e `UnisinosSignal` é subclasse de `TrafficSignal`. Os pontos sobrescritos estão documentados no topo de `env.py` e `signals.py`.
- **Sensor:** um sensor por subscriptions do libsumo é a fonte única da observação, das recompensas, dos baselines e das métricas por aproximação.
- **Medições do sensor:**
  - 0,5–2 s por hora simulada com controladores adaptativos;
  - 3,5 s por hora com a política aleatória, que gera filas enormes.
- **Retomada:** cada etapa grava `DONE.json`. O Optuna fica em SQLite e os treinos com `result.json` são pulados.
- **Arquivos pesados:** ficam em `outputs/unisinos-networks-rl/_cache/`, com `.gitignore` próprio.

## 11. Observações medidas e riscos que continuam abertos

- **Travamento do anel oeste–leste:**
  - Na validação 1,0×, com parâmetros padrão, travaram o tempo fixo (nominal e otimizado), o SOTL com θ = 40 e o aleatório.
  - A rede tem um anel: os dois semáforos, o retorno do oeste e o laço pelo leste. Com o teleporte desligado, um anel saturado pode travar de vez.
  - O atuado do Eduardo, a LQF, o Max-Pressure e o delay-based não travaram nesse episódio.
  - Os episódios travados ficam marcados e pesam no atraso médio, porque vão até o teto.
- **Justiça dos baselines atuado e delay-based:** depende de onde ficam os detectores. Os laços próprios a montante atenuam isso, e o cenário "como está" fica no relatório.
- **Viés do Hyperband:** ainda favorece um pouco quem aprende rápido. A revalidação com sementes novas atenua, mas não elimina.
- **Correção de origens:** muda a demanda do Eduardo; por isso o cenário "como está" é relatado junto.

## Referências

- Agarwal, R. et al. (2021). Deep RL at the Edge of the Statistical Precipice. NeurIPS.
- Ault, J.; Sharon, G. (2021). Reinforcement Learning Benchmarks for Traffic Signal Control (RESCO). NeurIPS Datasets and Benchmarks.
- Cabrejas-Egea, A. et al. (2020). Assessment of Reward Functions for Reinforcement Learning Traffic Signal Control under Real-World Limitations. IEEE SMC.
- Eimer, T.; Lindauer, M.; Raileanu, R. (2023). Hyperparameters in Reinforcement Learning and How To Tune Them. ICML.
- FHWA (2015). Signal Timing Manual, 2ª ed., cap. 5.
- Gershenson, C. (2005). Self-Organizing Traffic Lights. Complex Systems.
- Huang, S.; Ontañón, S. (2022). A Closer Look at Invalid Action Masking in Policy Gradient Algorithms. FLAIRS.
- Kwesiga, D. et al. (2026). Robustez de controladores de RL a cenários de demanda (citado no plano).
- Oertel, R.; Wagner, P. (2011). Delay-time actuated traffic signal control for an isolated intersection. TRB.
- Pardo, F. et al. (2018). Time Limits in Reinforcement Learning. ICML.
- Raffin, A. RL Baselines3 Zoo.
- Terry, J. K. et al. (2020). Revisiting Parameter Sharing in Multi-Agent Deep RL.
- Varaiya, P. (2013). Max pressure control of a network of signalized intersections. Transportation Research Part C.
- Wei, H. et al. (2019). A Survey on Traffic Signal Control Methods.
- Yan, ... (2020). Recompensas de espera com expoente (equidade × eficiência; citado no plano).
