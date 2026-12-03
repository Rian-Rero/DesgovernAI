# Copa FVA 2026/2: provas 1 e 2

Este guia cobre o que foi implementado para o caderno de regras (versão 0.1) e como usar na prova.
O código está em `fva_car/competition.py`. A GUI tem a aba **🏁 Competição**, e o simulador das
duas pistas é `tools/pista_competicao.py`.

## Roteiro no dia

1. **Enviar Arquivos** para o carro, como sempre.
2. **Medir na pista** (trena):
   - **lado do quadrado preto do ArUco**: vai no campo "ArUco: lado (cm)" da aba Comandos. Ele dá a
     distância da placa e, portanto, a parada da prova 1;
   - prova 2: **largura da faixa da rotatória**, **raio da ilha** (do centro até os cones verdes) e a
     **distância da frente do carro até a borda da rotatória** na largada.
3. Aba **🏁 Competição**: escolher a prova, conferir os campos e clicar em **🧪 Simular no
   notebook** com as medidas da pista. O simulador mostra se a saída é a certa, se há toques e o
   tempo. Ajuste e simule de novo até não haver toques.
4. Posicionar o carro, clicar em **▶ Iniciar prova** e esperar a linha
   `PROVA N | LARGADA | Largada: obstaculo a frente, carro parado`. O carro fica parado até o
   obstáculo sair.
5. A organização retira o obstáculo e o carro sai sozinho. A fase atual aparece em letras grandes
   na aba.
6. Depois: **Coletar Dados**. Cada volta grava `competicao.json`, com a fase final, a decisão e o
   círculo ajustado.

> A prova 3 (surpresa) usa a aba **Comandos** normal. As opções de lá (classificador, ganho do
> Stanley, câmera, lado do ArUco) também valem na aba Competição.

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
   2 leituras. Sem placa vista, vale o "ramo padrão".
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
   "Parar antes da placa" (15 cm) da placa. O carro fica parado 3,5 s e a missão termina sozinha
   (a regra pede 3 s imóvel).

Simulador: 29 de 30 tentativas certas (ramo e parada na área) e nenhum toque, em larguras de 0,8 a
1,2 m e a 2 m/s.

## Prova 2: rotatória

Numa rotatória apertada **a câmera quase nunca vê a ilha**: ela fica à esquerda, perto demais e
fora do campo de visão. À frente aparecem a borda vermelha de fora e os cones dos acessos. Seguir
cones como no resto da pista não funciona (no simulador, 0 de 8). Por isso a prova 2 usa um
**modelo geométrico da rotatória**.

1. **Placa ID 1-4**: decidida com 2 leituras, de preferência ainda parado na largada. Sem placa,
   vale a "saída padrão".
2. **Entrada** (manobra fixa): anda reto "Entrada: reto" m e vira à direita com raio "Entrada:
   raio" até girar "Entrada: virar" graus.
3. **Círculo** (`RoundaboutModel`): os cones vistos vão para o referencial da odometria.
   - Um RANSAC ajusta o círculo da borda de fora. A nota de cada círculo é a cobertura angular, e
     não o número de cones, para que as fileiras dos acessos (retas radiais) não ganhem da borda.
   - O centro fica na reta da largada (o acesso é radial) e na reta de cada faixa amarela (também
     radiais).
   - A ilha, quando aparece, dá o raio de dentro.
4. **Circulando**: o carro segue por pure pursuit o círculo do meio da faixa, em sentido
   anti-horário, com velocidade limitada por "Vel. na rotatória" e por aceleração lateral de
   0,8 m/s².
5. **Saídas** (`StripCounter`):
   - cada faixa amarela vista (`YellowStripDetector`, vista de cima) é localizada pelo ângulo em
     torno do centro, e a saída k fica a k × 90 graus da entrada;
   - quando a faixa da saída pedida é vista, ela dá o ângulo exato da saída;
   - a faixa do acesso de entrada não conta na entrada, porque fica ao longo do caminho, e volta a
     contar como saída 4 (regra 4.5);
   - a contagem de faixas cruzadas aparece no status, para conferir.
6. **Manobra de saída**: começa asin(r/(ρ + r)) antes do ângulo da saída, mais a "antecipação". É o
   ponto em que um arco de raio r à direita termina tangente ao eixo do acesso. O carro vira até
   apontar para fora no acesso e segue a reta dele por "Andar após a saída" m. Depois para e a
   missão termina.

Simulador:

| Rotatória | Tentativas certas | Toques |
|---|---|---|
| ilha 0,85 m, faixa 0,9 m | 16 de 16 | 4 |
| ilha de 1,2 m ou 1,5 m | 24 de 24 | 0 |
| ilha 0,7 m, faixa 0,8 m (muito apertada para o raio mínimo do carro, ~1,1 m) | todas | muitos encostos |

### Ajustes da prova 2 (aba Competição)

| Campo | Padrão | Quando mexer |
|---|---|---|
| Largura da faixa | 0 (auto) | **Meça.** Só é usada se a ilha não for vista. Auto = 0,9 m |
| Entrada: reto | 0,10 m | Simulado com a frente do carro a 0,25 m da borda; mais longe da borda → aumente |
| Entrada: virar | 60° | Bate na borda de fora logo depois de entrar → aumente; na ilha → diminua |
| Saída: antecipação | 0,20 m | Bate no cone **antes** da boca do acesso → diminua; passa do acesso → aumente |
| Saída: raio | 1,15 m | Raio mínimo real do carro (~1,1 m a 20° de esterço) |
| Saturação da faixa | 45 | A faixa não aparece (linha azul no vídeo) → diminua; aparecem faixas falsas → aumente |
| Contagem | ambos | "faixa" ignora o ângulo da odometria; "odometria" ignora as faixas |
| Seguir o círculo | ligado | Desligado volta ao seguidor de cones (falhou no simulador) |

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
python3 tools/pista_competicao.py --prova 2 --saida 3 --set exit_lead_m=0.3 --set entry_turn_deg=65 --verbose
```

O simulador usa o mesmo código do carro (controlador, filtro de ramo, estimador, seguidor, placas)
com o carro cinemático de `tools/pista_virtual.py`: atraso de direção de 0,16 s, resposta de 0,89,
câmera a 15 q/s e cones com ruído e falhas.

## O que NÃO foi testado no carro

- Nada disso rodou no carro ainda: só no simulador e nos testes automáticos
  (`tests/test_competicao.py` e `tools/tests/test_gui_competicao.py`).
- A cor e a saturação reais da faixa amarela da pista: confira no vídeo se a linha azul aparece.
- O tamanho real dos ArUcos da competição (meça; o padrão é 10 cm).
- A geometria real da rotatória: simule com as medidas antes da primeira tentativa.
