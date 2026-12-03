# Copa FVA 2026/2: provas 1 e 2

Este guia cobre o que foi implementado para o caderno de regras (versão 0.1) e como usar na prova.
O código está em `fva_car/competition.py`. A GUI tem a aba **🏁 Competição**, e o simulador das
duas pistas é `tools/pista_competicao.py`.

## A aba 🏁 Competição

Tudo o que se usa no dia está nesta aba; não é preciso trocar de aba.

- **Esquerda**: os botões **① Bifurcação** e **② Rotatória**, e os cartões de ajuste:
  - Largada e tempo;
  - a prova escolhida;
  - **Carro e visão**: as mesmas opções da aba Comandos (classificador, lado do ArUco, ganho do
    Stanley, esterço, acelerador, vídeo). Mudar de um lado muda do outro;
  - Simular no notebook;
  - o comando que vai rodar no carro.
- **Direita**:
  - a **fase em letra grande**, as etapas da prova e a decisão tomada (placa lida ou padrão);
  - os botões **▶ INICIAR PROVA** e **⏹ PARAR**, e mais **Enviar código**, **Ver câmera**,
    **Liberar parada** e **Coletar dados**;
  - o **terminal do carro**, com as linhas da prova em amarelo e os erros em vermelho.
- **Enviar código**: sem nada selecionado na aba Enviar Arquivos, envia a pasta `veiculo_real`.

## Roteiro no dia

1. **📤 Enviar código** (na própria aba Competição).
2. **Medir na pista** (trena):
   - **lado do quadrado preto do ArUco**: vai no campo "Lado do quadrado preto do ArUco" do
     cartão Carro e visão. Ele dá a distância da placa e, portanto, a parada da prova 1;
   - prova 2: **largura da faixa da rotatória**, **frente do carro até a borda** (na largada, até
     a linha dos cones de fora) e **raio da ilha** (do centro até os cones verdes). Os três vão na
     seção "Pista" do cartão da rotatória. As duas primeiras vão também para o carro.
3. Prova 2: clicar em **🎯 Otimizar para esta pista** (~20 s). O simulador, com as medidas da
   pista, testa a entrada (reta e ângulo) e a antecipação da saída nas 4 saídas e oferece aplicar
   os melhores valores nos campos.
4. Clicar em **🧪 Simular agora** (marque "Testar as 4 saídas") para conferir. O resumo aparece no
   painel.
5. Posicionar o carro, clicar em **▶ INICIAR PROVA** e esperar a fase **Aguardando a largada**.
   O carro fica parado até o obstáculo sair.
6. A organização retira o obstáculo e o carro sai sozinho. A fase, as etapas e a decisão aparecem
   no painel.
7. Depois: **📥 Coletar dados**. Cada volta grava `competicao.json`, com a fase final, a decisão e
   o círculo ajustado.

> A prova 3 (surpresa) usa a aba **Comandos** normal.

## Faixa amarela: em que prova fica ligada

| Detector | Prova 1 | Prova 2 | Fora da competição |
|---|---|---|---|
| Faixas amarelas das saídas (`YellowStripDetector`) | **desligado** | ligado | desligado |
| Fita amarela no centro da pista (`--fita-amarela`) | desligado | desligado | só com a opção |

O detector das faixas custa cerca de 0,13 ms por quadro no notebook. Ele trabalha numa vista de
cima de 120 × 100 px, contra cerca de 19 ms dos cones. Mesmo no Pi o custo deve ficar abaixo de
1 ms.

## Largada (provas 1 e 2)

A regra é que o carro só pode sair quando o ultrassom detectar a retirada do obstáculo.
`UltrasonicStart` funciona em três estados:

| Estado | Condição |
|---|---|
| ARMANDO | ainda não viu obstáculo: **nunca larga** (evita queimar a largada sem obstáculo) |
| PRONTO | obstáculo a até 0,6 m por 0,5 s seguidos |
| LARGOU | leitura acima de max(0,45 m; obstáculo + 25 cm), ou sem eco, por **0,25 s seguidos** |

- Uma leitura isolada (o sensor às vezes dá 0,00 m ou pula para 4 m) não larga o carro.
- O tempo de missão (`--tempo`) só começa a contar na largada.
- Durante a volta, o ultrassom **não para** o carro (a ilha e os cones das curvas travavam e
  invalidavam a tentativa). A caixa "Parar por obstáculo" religa essa parada.
- **Obstáculo muito encostado** no sensor (menos de 3 cm) é lido como falha e o carro não arma.
  Se a linha ficar em "esperando o obstáculo aparecer", afaste o obstáculo.

## Prova 1: bifurcação

1. Na largada e no trecho reto, a placa **ID 1 (esquerda) ou ID 2 (direita)** é decidida com
   2 leituras. Sem placa vista, vale o "Ramo se a placa não for lida".
2. **A escolha do ramo é feita pelos cones** (`select_branch`, no processo da visão). Para o ramo
   da esquerda, o carro fica no corredor mais à esquerda que a câmera vê:
   - descarta todo cone verde que tem um vermelho à sua esquerda (é o divisor do Y);
   - descarta todo vermelho que tem outro vermelho bem à sua esquerda (é a borda de fora do outro
     ramo).

   O resto do controle (estimador, Stanley ou pure pursuit) é o mesmo de sempre. Na bifurcação a
   câmera vê quase só o divisor, porque as bordas de fora saem do campo de visão, e essa regra
   resolve exatamente esse caso.
3. Quando o carro vira 25 graus para o lado escolhido, o ramo é travado e a **placa de PARE (ID 0)
   é armada**. Antes disso, um ID 0 visto (inclusive o do outro ramo) não faz nada, e mesmo depois
   só vale a placa à frente (|y| ≤ 0,7 m).
4. A parada final usa a lógica de PARE que já existia: aproximação suave e frente do carro a
   "Parar antes da placa PARE" (15 cm) da placa. O carro fica parado 3,5 s e a missão termina sozinha
   (a regra pede 3 s imóvel).
5. **Cones acabam antes da placa** (área de parada depois do último cone): com o PARE já localizado,
   o carro segue reto a 0,3 m/s até a placa pará-lo, por no máximo 2 m (`final_blind_m`). Antes, o
   seguidor parava 0,8 m depois do último cone, fim da memória do corredor, antes da placa. No
   CoppeliaSim isso deixou o carro 0,76 m antes do ponto de parada e sem a fase de parada final.

Leituras do PARE: uma leitura bem mais de perto (cerca de 0,6× a distância) que discorda mais de 1 m
da estimativa agora substitui a estimativa. Antes, a primeira leitura, de longe (12 px a ~7 m),
travava a posição da placa e as leituras de perto eram descartadas como "outra placa".

Simulador: 29 de 30 tentativas certas (ramo e parada na área) e nenhum toque, em larguras de 0,8 a
1,2 m e a 2 m/s.

## Prova 2: rotatória

Com a calibração real da câmera, **a ilha não aparece em nenhum quadro** enquanto o carro
circula: ela fica à esquerda, perto demais e fora do campo de visão. No simulador, a ilha foi
vista em 0% dos quadros em todas as tentativas. À frente aparecem só a borda vermelha de fora e os
cones dos acessos. Seguir cones como no resto da pista não funciona (no simulador, 0 de 8). Por
isso a prova 2 usa um **modelo geométrico da rotatória**, feito para enxergar só a borda de fora.

1. **Placa ID 1-4**: decidida com 2 leituras, de preferência ainda parado na largada. Sem placa,
   vale a "Saída se a placa não for lida".
2. **Entrada** (manobra fixa): anda reto "Andar reto antes de virar" m e vira à direita com o
   "Raio da curva de entrada" até girar "Quanto virar para entrar" graus. A reta é automática:
   a "Frente do carro até a borda" − 0,15 m.

   Sem essa compensação, a manobra só servia para a largada a 0,25 m da borda. Com a largada a
   0,6 m, o carro encostava na entrada em todas as 8 tentativas (11 toques); compensando, foram
   4 toques em 24.
3. **Círculo** (`RoundaboutModel`): os cones vistos vão para o referencial da odometria.
   - Um RANSAC ajusta o círculo da borda de fora. A nota de cada círculo é a cobertura angular, e
     não o número de cones, para que as fileiras dos acessos (retas radiais) não ganhem da borda.
   - O centro fica na reta da largada (o acesso é radial) e na reta de cada faixa amarela (também
     radiais).
   - A ilha, quando aparece, dá o raio de dentro.
4. **Circulando**: o carro segue por pure pursuit o círculo do meio da faixa, em sentido
   anti-horário, com velocidade limitada pela velocidade "Na rotatória" e por aceleração lateral
   de 0,8 m/s².
5. **Saídas** (`StripCounter`):
   - cada faixa amarela vista (`YellowStripDetector`, vista de cima) é localizada pelo ângulo em
     torno do centro, e a saída k fica a k × 90 graus da entrada;
   - quando a faixa da saída pedida é vista, ela dá o ângulo exato da saída;
   - a faixa do acesso de entrada não conta na entrada, porque fica ao longo do caminho, e volta a
     contar como saída 4 (regra 4.5);
   - a contagem de faixas cruzadas aparece no status, para conferir.
6. **Manobra de saída**: começa asin(r/(ρ + r)) antes do ângulo da saída, mais a "antecipação". É o
   ponto em que um arco de raio r à direita termina tangente ao eixo do acesso. O carro vira até
   apontar para fora no acesso e segue a reta dele **até os cones do acesso acabarem**, mais 1,0 m
   (`past_cones_m`; o fim dos cones é percebido ~0,6 m antes do último cone), para cruzar inteiro a linha de chegada. A regra 4.6 diz que o tempo só para
   quando o carro cruza completamente a linha de chegada da saída. "Andar depois de sair" passou a
   ser o máximo (5 m). Depois o carro para e a missão termina. Antes, ele parava 1 m depois da
   manobra, no meio do acesso de 3 m da cena do CoppeliaSim.

Simulador:

| Rotatória (4 sementes × 4 saídas) | Tentativas certas | Toques |
|---|---|---|
| ilha 0,85 m, faixa 0,9 m | 16 de 16 | 0 |
| a mesma, com a câmera **sem nunca ver a ilha** (`--sem-ilha`) | 16 de 16 | 1 |
| ilha 1,2 m, faixa 1,0 m | 16 de 16 | 0 |
| ilha 0,7 m, faixa 0,8 m (muito apertada para o raio mínimo do carro, ~1,1 m) | 16 de 16 | 35 |

A antecipação da saída passou de 0,20 para 0,10 m depois de uma varredura. Com 0,20 m a saída 1
encostava no cone da boca do acesso: eram 4 toques na pista padrão e 5 sem a ilha.

### Ajustes da prova 2 (aba Competição)

| Campo | Padrão | Quando mexer |
|---|---|---|
| Largura da faixa da rotatória | 0 (auto) | **Meça.** Como a câmera quase nunca vê a ilha, é ela que dá o meio da faixa. Auto = 0,9 m |
| Frente do carro até a borda | 0,25 m | **Meça** na largada. Dá a reta da entrada |
| Andar reto antes de virar | auto | auto = frente até a borda − 0,15 m. O 🎯 Otimizar ajusta |
| Quanto virar para entrar | 60° | Bate na borda de fora logo depois de entrar → aumente; na ilha → diminua |
| Antecipar a saída | 0,10 m | Bate no cone **antes** da boca do acesso → diminua; passa do acesso → aumente |
| Raio da curva de saída | 1,15 m | Raio mínimo real do carro (~1,1 m a 20° de esterço) |
| Saturação mínima da faixa amarela | 45 | A faixa não aparece (linha azul no vídeo) → diminua; aparecem faixas falsas → aumente |
| Como achar a saída | Círculo + faixa | "Só a faixa" ignora o ângulo da odometria; "Só odometria" ignora as faixas |
| Seguir o círculo ajustado | ligado | Desligado volta ao seguidor de cones (falhou no simulador) |

No vídeo (Ver câmera), as faixas amarelas detectadas aparecem como **linhas azuis** e o ramo
pedido aparece como `RAMO: esquerda/direita` no canto.

## Linha de comando

```bash
python3 -u main.py --navigation cones --speed 1.0 --tempo 120 --stream 8080 --classifier modelos/cones.onnx --prova 1 --ramo-padrao esquerda --parar-antes 0.15
```

```bash
python3 -u main.py --navigation cones --speed 1.0 --tempo 120 --stream 8080 --classifier modelos/cones.onnx --prova 2 --saida-padrao 1 --largura-faixa 0.9
```

`python3 main.py --help` lista todo o grupo "Copa FVA 2026/2".

## Simulador

```bash
python3 tools/pista_competicao.py --prova 1 --sementes 5
```

```bash
python3 tools/pista_competicao.py --prova 2 --largura 0.9 --raio-ilha 0.85 --largada-borda 0.25 --plot rotatoria.png
```

```bash
python3 tools/pista_competicao.py --prova 2 --saida 3 --set exit_lead_m=0.2 --set entry_turn_deg=65 --verbose
```

```bash
python3 tools/pista_competicao.py --prova 2 --sem-ilha --sementes 4
```

```bash
python3 tools/pista_competicao.py --prova 2 --largura 0.8 --raio-ilha 0.7 --largada-borda 0.4 --otimizar
```

`--otimizar` (o botão 🎯 da aba) faz duas etapas com as medidas da pista:

1. testa a reta da entrada (auto ± 10 cm) e o ângulo da entrada (50, 60 e 70 graus) nas saídas 1 e
   3;
2. com a melhor entrada, testa a antecipação da saída de 0 a 0,3 m nas 4 saídas.

A ordem de preferência é: mais saídas certas, depois menos toques, depois mais folga dos cones. Na
rotatória apertada (ilha 0,7 m, faixa 0,8 m) os toques caíram de 35 em 16 tentativas para 7 em 24.

`--sem-ilha` esconde os cones da ilha da câmera, o pior caso. Na prova 2 cada linha mostra também
`ilha vista=N%`, a fração dos quadros, enquanto o carro circula, em que algum cone da ilha cai na
imagem.

O simulador usa o mesmo código do carro (controlador, filtro de ramo, estimador, seguidor, placas)
com o carro cinemático de `tools/pista_virtual.py`: atraso de direção de 0,16 s, resposta de 0,89,
câmera a 15 q/s e cones com ruído e falhas.

## CoppeliaSim (cenas da competição)

`tools/coppelia_competicao.py` roda as cenas `simulador_prova1.ttt` e `simulador_prova2.ttt` com o
código do carro: visão real na imagem renderizada (cones, ArUco, faixa amarela), estimador,
seguidor, placas e `CompetitionController`. A física é a do CoppeliaSim e a odometria é a pose da
cena. Mede toques (folga da carroceria até cada cone), cones deslocados, a área de parada (prova 1)
e a saída tomada (prova 2).

```bash
sleep infinity | QT_QPA_PLATFORM=xcb /opt/CoppeliaSim/coppeliaSim.sh -h ~/Downloads/simulador_prova2.ttt
```

```bash
python3 tools/coppelia_competicao.py --prova 2 --set competition.start_gap_m=1.17 --video p2.mp4 --plot p2.png
```

A câmera é calibrada com o carro andando reto (`--calibracao andando`, o padrão). O carro da cena
"agacha" na suspensão em movimento: a câmera fica cerca de 1,6 grau menos inclinada que parada, e
com a calibração parada os cones a 3 m saíam até 1 m perto demais. Na prova 2, o círculo saiu com
R 2,45 m e centro 1,8 m fora (o real é 3,79 m). Com a calibração andando, saiu com R 3,76 m e
centro a 3 cm do real.

**No carro real vale o mesmo: calibre a câmera com o carro na postura em que ele anda.** Se o
chassi abaixa ou levanta a frente andando, a calibração parada erra a distância dos cones longe.

## O que NÃO foi testado no carro

- Nada disso rodou no carro ainda: só no simulador e nos testes automáticos
  (`tests/test_competicao.py` e `tools/tests/test_gui_competicao.py`).
- A cor e a saturação reais da faixa amarela da pista: confira no vídeo se a linha azul aparece.
- O tamanho real dos ArUcos da competição (meça; o padrão é 10 cm).
- A geometria real da rotatória: simule com as medidas antes da primeira tentativa.
