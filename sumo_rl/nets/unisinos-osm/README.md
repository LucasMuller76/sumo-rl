# Av. Unisinos (São Leopoldo/RS) — rede OSM

Trecho de ~1,4 km da Av. Unisinos com os **dois cruzamentos semaforizados de acesso
ao campus**. Cada cruzamento tem dois semáforos, um em cada pista da avenida, que
o SUMO-RL controla como um agente só:

| Agente (SUMO-RL)              | Cruzamento | Semáforos OSM          |
|-------------------------------|------------|------------------------|
| `joinedS_456990814_456990816` | oeste      | 456990814 + 456990816  |
| `joinedS_456990819_456990820` | leste      | 456990819 + 456990820  |

Cada agente tem 2 ações: **avenida** (as duas pistas seguem) e **travessia**
(saída do campus, canteiro e entrada do campus pela pista norte).

## Arquivos

- `unisinos.net.xml`, `unisinos.rou.xml`: **gerados**, não edite à mão.
- `unisinos.sumocfg`: abre a rede no sumo-gui (`sumo-gui -c unisinos.sumocfg`).
- `build/build.py`: gera os dois arquivos acima a partir de `build/osm_bbox.osm.xml.gz`,
  o extrato OSM do repositório `networks`. Todas as escolhas estão em tabelas no topo
  do script, cada uma com o motivo.

```bash
cd sumo_rl/nets/unisinos-osm/build
python build.py --check            # gera rede + demanda e roda 1 h de SUMO (3 sementes)
python build.py --check --scale 1.3   # demanda 30% maior
```

## Como a rede reproduz os cruzamentos reais

**Geometria.**
- As duas pistas da avenida são separadas, com 3 faixas cada, como no OSM.
- Cada cruzamento mantém os **dois nós reais** com o trecho de canteiro entre eles,
  que funciona como área de espera.
- A rede anterior fundia os dois nós num só e tinha vias desenhadas à mão (E0–E14)
  no lugar dos acessos.

**Cruzamento leste** (o da imagem de referência):
- travessia do canteiro em mão dupla;
- entrada do campus em 2 faixas para o sul e saída em 2 faixas para o norte;
- alça livre de direita para entrar no campus e outra para sair dele;
- retorno pelo canteiro a oeste, ligado à R. Pe. Dr. Aloysio Sehnem.

**Cruzamento oeste:**
- travessia do canteiro só no sentido norte;
- alça livre de entrada no campus;
- saída do campus pelo semáforo;
- retorno a oeste.

**Conversões proibidas.**
- As que constam no OSM, todas no cruzamento leste:
  - a saída do campus não vira à direita no semáforo (usa a alça);
  - a pista sentido leste não vira à direita no semáforo (usa a alça);
  - quem sai do campus não pode retornar ao campus.
- Três extras, explicadas em `EXTRA_RESTRICTIONS` no `build.py`.

**Aberturas de canteiro** ao longo do trecho: 2 retornos de mão única, a abertura
38580066 e a travessia da R. Pe. Theobaldo.

**Tipos de via.**
- No typemap padrão do SUMO, vias `service` não aceitam carro. Era por isso que os
  acessos do campus tinham sido redesenhados à mão. Aqui eles são liberados
  (`build/unisinos.typ.xml`).
- Ruas locais sem placa ficam a 30 km/h (CTB, art. 61).

**Semáforos.**
- Tempo fixo **de verdade** (`static`), com ciclo de 90 s:
  - oeste: avenida 57 s, travessia 27 s;
  - leste: avenida 52 s, travessia 32 s;
  - amarelo de 3 s.
- A rede anterior usava `actuated`, então o baseline "Fixed-Time" do SUMO-RL na
  verdade era atuado.
- Os planos são definidos por movimento (via de origem → via de destino), não por
  índice de conexão.

**Demanda.**
- Viagens origem-destino entre as bordas da rede: extremos da avenida, entradas e
  saídas do campus, ruas R01–R07.
- Cada par tem rota fixa e chegadas de Poisson sorteadas pela semente do SUMO, então
  **cada episódio tem um tráfego diferente**.
- A rede anterior tinha horários fixos e rotas sorteadas dentro de cada rua, com
  voltas sem sentido.

**Estabilidade.**
- O SUMO-RL roda sem teleporte, então qualquer travamento duraria o episódio todo.
- Escala 1.0, tempo fixo, 3 sementes:
  - todos os veículos entram;
  - zero colisões;
  - ~21 s de espera média;
  - ~33 km/h de velocidade média.

## O que ainda é estimativa (calibrar com dados reais)

- **Volumes da avenida e do campus** (`ZONES` no `build.py`): 1300 veíc./h entrando por
  cada extremo, 200 e 300 saindo de cada acesso do campus.
- Os volumes das ruas R01–R07 são os do `traffic_config.py` original. A distribuição
  entre destinos usa pesos de atratividade, também em `ZONES`.
- **Tempos dos semáforos**: o ciclo de 90 s e a divisão entre as fases são uma
  estimativa razoável, não os tempos medidos na rua.
- Faixas sem tag no OSM:
  - travessia do canteiro oeste e aproximação da saída do campus oeste: 2 faixas
    (`WAY_FIXES`);
  - travessia do cruzamento leste: 1 faixa por sentido.
- Raio de esquina de 1,5 m, menor que o padrão do SUMO. Assim o canteiro dos
  cruzamentos tem ~6–7 m de área de espera (na rua, ~9 m); com o padrão sobrava
  menos de um carro e o cruzamento travava.

## Nota para os baselines do SUMO-RL

O Max-Pressure do SUMO-RL não tem verde máximo. Neste cruzamento ele quase nunca
dá a fase de travessia (~8% do tempo no leste). A fila de conversão para o campus
cresce na faixa da esquerda e volta pela avenida. Compare o RL principalmente com
o tempo fixo.
