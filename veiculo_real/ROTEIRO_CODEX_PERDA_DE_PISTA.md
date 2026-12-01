# Roteiro: perda de pista sem desacelerar e velocidade máxima

> **Status (01/12):** executado.
> - **Feito:** passos 1–3; do passo 4, os itens 2 (benchmark), 4 (relatório) e o registro da configuração efetiva.
> - **Validado:** veja a seção "01/12" do `README_cones.md`.
> - **Decisão pelos números:** a perda pela distância virou o padrão (empata com o antigo na pista virtual). A troca dos tetos (passo 2) ficou como opção (`--politica-velocidade distancia`): +7–10% de velocidade, mas 1–2 voltas a menos em 100 com rajadas.
> - **Pendente:** item 3 do passo 4 (replay do seguidor nos logs reais). As versões de código dos logs de 26/11 (`ce537e53`, `fe2d3282`) não correspondem a nenhum commit, então não dá para reproduzir exatamente.

Para o Codex executar no repositório `veiculo_real/`. Leia este arquivo inteiro antes de mudar código.

## Regras do projeto (obrigatórias)

- **Código:**
  - Python 3.11 no Raspberry Pi. Nenhuma f-string pode ter aspas do mesmo tipo aninhadas.
  - Comentários e mensagens em português, sem acento no código (como o resto do repositório).
  - **Não fazer commit nem push.** A equipe revisa e commita.
- **Testes:** os dois comandos têm de passar ao final:
  ```bash
  cd veiculo_real/tests && ../../venv/bin/python -m unittest discover -p 'test_*.py'
  ```
  ```bash
  cd veiculo_real/tools/tests && ../../../venv/bin/python -m unittest discover -p 'test_*.py'
  ```
- **Validação:** toda mudança de controle é validada na pista virtual (`tools/pista_virtual.py`).
  - Ela já tem o atraso real da direção (`STEER_DELAY_S`, ~0,18 s do comando à guinada, medido no carro).
  - Use latência de imagem de 0,2–0,3 s (a do carro).
  - Use a calibração do repositório. A de `tests/dados/` é a câmera antiga de 19/11, girada ~11°.

## O que os logs de 26/11 à noite mostram (`~/fva_experimentos/archive_0112`)

6 voltas, 119 s com o controle ativo, referência pedida de 1 e 3 m/s:
- **O carro nunca chegou à velocidade de referência:** 0% do tempo.
- **Velocidade média:** 0,54 a 0,96 m/s.

O que limitou a referência de velocidade, em fração do tempo ativo:

| limitador | tempo | onde está |
|---|---|---|
| fator do estado `SO_EXTERNA` (×0,8) | 38% | `fva_car/corridor.py` `SPEED_FACTOR` |
| curvatura (aceleração lateral) | 22% | `curve_speed` em `fva_car/lateral.py` |
| subindo em rampa / outro | 12% | `speed_rise_m_s2` |
| aproximação da placa | 6% | `fva_car/aruco.py` |
| teto "uma borda" 0,9 m/s | 5,5% | `CorridorSettings.one_border_speed` |
| fator `UMA_BORDA_RETA` (×0,85) | 5% | `SPEED_FACTOR` |
| "recuperação" 0,35 m/s (vários estados) | 9% | `CONE_RECOVERY_SPEED` em `fva_car/cones.py` |
| fator `MEMORIA` (**×0**) | 2% | `SPEED_FACTOR['MEMORIA'] = 0.` → vai à velocidade mínima |

**Falha principal (exemplo: `20261126_204157`, t = 31,8–32,2 s):**
1. A estimativa ficou "incerta" por 3 quadros (`line_valid` 0, estado `UMA_BORDA_RETA`), com o estimador **ainda tendo o traçado**.
2. O seguidor tratou isso como perda de pista.
3. Ao 3º quadro (`lost_frames > loss_frames`), **desligou o controle por 0,25 s**: acelerador 0 e **direção 0** no meio da curva.
4. Depois religou.

Aconteceu em 3 das 5 perdas das 6 voltas. Isso é o "engasgo" e o "desacelera porque perdeu".

## Objetivo

> Se o carro já traçou o caminho à frente, a perda de alguns quadros (ou uma estimativa incerta) **não** reduz a velocidade nem desliga o controle. Ele segue o caminho já calculado, levado pela odometria.
>
> **A velocidade é limitada pela distância conhecida do caminho, não pelo número de quadros perdidos.** O carro sempre consegue rolar até parar antes do fim do trecho que já viu.

Critério físico do limite: `v_max = sqrt(2 * a_coast * max(0, s_conhecido - v*t_reacao - margem))`.
- `s_conhecido`: quanto do caminho já visto ainda está à frente do eixo dianteiro (m).
- `a_coast`: desaceleração rolando. Use 0,8 m/s²; nos logs foi 0,9–2 m/s².

## Passo 1: caminho comprometido (núcleo da mudança)

**Arquivos:** `fva_car/lateral.py` (`RealStanleyFollower`) e `fva_car/corridor.py` (`move_states`, `sample_centerline`).

1. **Guardar o último caminho bom.** Crie `self.committed_path`: o estado da clotoide `[e, psi, kappa, dkappa, W]`, o instante da foto e o comprimento conhecido.
   - O comprimento conhecido é até onde havia cones usados. Pegue `max(along)` dos cones aceitos; se não houver, use 2,5 m.
   - **Como obter o comprimento:** se a observação não trouxer isso, acrescente o campo `path_known_m` em `ConeObservation` (`fva_car/cones.py`), preenchido em `CorridorEstimator.step`. O estimador já calcula `along` em `_measure`.
2. **Levar o caminho até "agora" pela odometria.** Em cada passo sem quadro válido, use `move_states(estado, dx, dy, dth)` com o `PoseHistory` (`self.odometry.delta`), como `_propagate` já faz.
   - Hoje o hold usa `_predict_line` (curvatura constante, guinada de agora). É impreciso em curva e realimentava oscilação (ver a seção do README de 26/11).
   - A cada metro andado, desconte do comprimento conhecido.
3. **Trocar o critério de fim da perda.**
   - Sai: `lost_frames <= loss_frames and lost_for <= loss_tolerance`.
   - Entra: `s_conhecido_restante > margem` e `lost_for <= loss_tolerance_max`. Use teto de segurança 1,5 s e margem 0,3 m.
   - **Nunca desligar o controle no meio da perda enquanto houver caminho.**
   - Ao esgotar, em vez de zerar a direção: mantenha o último esterço, corte o acelerador e só neutralize parado.
4. **Estimativa "incerta" (`valid=False` com `state_vector` presente).** Hoje vira `errors=None` e conta como perda.
   - Passe o `state_vector` e a incerteza (`sigma`) na observação mesmo quando inválida.
   - O seguidor a usa para atualizar o caminho comprometido se `sigma[E] < 0,3` e o caminho for coerente com o comprometido (salto < `max_lateral_jump`).
   - Caso contrário, segue o comprometido.
5. **Velocidade durante a perda:** use `min(referência_normal, v_max pelo s_conhecido)`.
   - **Remova** a rampa por quadros perdidos (`loss_speed_ramp`, `hold_speed_factor`). Mantenha a chave de configuração só para A/B (padrão desligado).
   - `curve_speed` e a prévia de curva continuam valendo, calculadas **sobre o caminho comprometido**.

**Testes novos** (em `tests/test_cones.py` ou um novo `tests/test_caminho_comprometido.py`):
- Perda de 0,4 s numa curva a 1,5 m/s com 2,5 m de caminho conhecido: o controle não desliga, a referência não cai, o esterço segue a curva e o erro lateral fica < 5 cm.
- Perda maior que o caminho conhecido: a referência segue `v_max(s)` até parar antes do fim, **sem** zerar a direção.
- Estimativa incerta coerente: atualiza o caminho. Incoerente (salto): é ignorada.

## Passo 2: tetos e fatores de velocidade

1. **`SPEED_FACTOR`** (`corridor.py`):
   - `SO_EXTERNA`, `SO_INTERNA` e `UMA_BORDA_RETA` passam a 1,0. A segurança vem do `v_max` pelo caminho conhecido e da incerteza.
   - `MEMORIA` deixa de ser 0. Use o caminho comprometido (Passo 1).
2. **`one_border_speed` 0,9 e `CONE_RECOVERY_SPEED` 0,35:** troque os tetos fixos por um limite pela incerteza lateral a 1 m, `lateral_sigma(1.0)`:
   - `v_max = v_ref * clip((0,25 - sigma)/(0,25 - 0,08), 0,4, 1)`;
   - teto mínimo de 0,5 m/s (abaixo disso o motor trava e destrava; README de 26/11, "Engasgo").
3. **Registrar no `car.csv` qual limitador está ativo em cada passo:** coluna `speed_limit_reason`, com valores como `referencia`, `curva`, `previa`, `caminho_conhecido`, `incerteza`, `placa`, `latencia`, `ultrassom`.
   - Crie uma função única `speed_governor(...)` em `fva_car/lateral.py` que devolve `(v, motivo)` e substitui a cadeia de `min(...)` espalhada em `apply()`.
   - **Sem isso não dá para saber o que segura o carro.** Hoje é preciso reconstruir pelos logs.

## Passo 3: validação na pista virtual (critérios de aceite)

1. **Perda em rajada na `SimCamera`** (`tools/pista_virtual.py`, parâmetro `blackout=(periodo_s, duracao_s)`): sem nenhum cone por `duracao_s` a cada `periodo_s`. Hoje só há `miss`/`far_miss` independentes por cone.
2. **Rodar a bateria antes e depois**, com 5 pistas × 5 sementes e `steering_law=stanley`:
   ```bash
   cd veiculo_real && ../venv/bin/python tools/pista_virtual.py --law stanley --seeds 5 --latency 0.2 0.3 --set velocity_reference=2.0 --set sim_gyro=True
   ```
   Repita com rajadas de 0,3 s a cada 3 s, e com velocidade de referência 1,5 e 3,0.
3. **Aceite:**
   - 100% das voltas e 0 toques de carroceria nas duas baterias;
   - pedaladas ≤ antes + 2;
   - erro RMS ≤ antes + 1 cm;
   - **velocidade média ≥ 1,15 × antes**.
   Antes (26/11, 2 m/s): 100% das voltas, 4,6 cm RMS, 0,85 m/s de média.
4. Com rajadas: nenhum passo com controle desligado durante a perda, e nenhuma queda de referência maior que o perfil `v_max(s)`.
5. **Pare se piorar.** Se algum critério falhar, reporte os números e não ajuste parâmetros às cegas.

## Passo 4: profissionalização (depois dos passos 1–3)

1. **Uma fonte de configuração.** Hoje há ajustes espalhados entre `main.parameters`, `CorridorSettings`, constantes de módulo (`CONE_RECOVERY_SPEED`, `KP_VEL`...) e a GUI.
   - Mova as constantes de controle para dataclasses validadas (como `CorridorSettings`).
   - Grave no `cones_summary.json` a configuração efetiva completa da volta. Hoje só vão algumas opções.
2. **Benchmark de regressão versionado:** `tools/benchmark_controle.py` roda a bateria do Passo 3 com sementes fixas e grava `logs/benchmark_<versao>.json`.
   - Com `--comparar ARQ`, falha se algum critério piorar.
   - Rodar antes de cada ensaio na pista.
3. **Replay dos logs reais no seguidor** (`tools/replay_corredor.py` já reproduz o estimador): reexecutar o `RealStanleyFollower` sobre o `car.csv` + `cones_debug.jsonl` e comparar a referência e o esterço. Assim, mudanças de velocidade e de perda são testadas com os dados reais da equipe.
4. **Relatório automático da volta** (`tools/relatorio_volta.py`), gerado ao baixar os logs:
   - tempo em cada limitador;
   - perdas e o que o controle fez;
   - engasgos (acelerador oscilando > 0,25 a ~3 Hz);
   - pedaladas;
   - buscas do ArUco com a placa à vista.
5. **ArUco:** gravar uma volta com a placa à vista em resolução cheia (`--record-frames 10`) e ajustar os `DetectorParameters` com esses quadros.
   - Os quadros de evento são 320×240 e não servem.
   - Nos ensaios, só 22–65% das buscas acharam a placa à vista.
6. **Testes:** manter cada correção de campo com um teste de regressão que reproduz o log, como os já existentes `SteeringDelayTests` e `EndToEndStopTests`.

## Referências no código

- **Hold atual** (`fva_car/lateral.py`, `RealStanleyFollower.apply`): bloco `elif (self.line_memory is not None ...)`, `lost_for <= self.loss_tolerance and lost_frames <= self.loss_frames`.
- **Rampa de perda:** `if holding and self.loss_speed_ramp:` (`hold_speed_factor`).
- **Desligamento:** `if not active:` → `car.set_steer(0.)` e `self.reset(...)`.
- **Compensação exata pela odometria:** `RealStanleyFollower._propagate` (modelo a seguir no hold).
- **Memória do traçado:** `_remember_path`, `path_memory_s` 0,25.
- **Estados e fatores:** `fva_car/corridor.py`, `STATES`, `SPEED_FACTOR`, `memory_m` 0,8, `memory_s` 2,5.
- **Tetos da visão:** `fva_car/cones.py` `observe_frame` (`speed_cap`, `CONE_RECOVERY_SPEED`, `one_border_speed`).
- **Configuração da perda:** `main.py` `cone_loss_frames` 6, `cone_loss_tolerance` 0,6, `follower_config`.
- **Histórico de poses do seguidor:** `follower.odometry = poses` (`main.py`).
