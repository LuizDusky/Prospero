# Gran Turismo 7 no Prospero — desempenho do World Map no M4

**13 de dezembro de 2026 · Diagnóstico e plano de trabalho · GI79 a MP83**

O World Map entregou **8,08 fps** em um minuto de jogo no M4. A meta de 20 fps exige reduzir o intervalo médio de **123,76 para 50 ms**, uma diferença de 73,76 ms por quadro. Isso requer 2,48 vezes a vazão atual. A primeira medição de aceitação falhou tanto na média quanto na regularidade.

**Recomendação principal** — manter o visual da GI79 e investigar duas frentes. A primeira é o tempo entre os lotes enviados ao Metal, especialmente os que contêm um único desenho. A segunda é o trabalho da própria GPU, começando pelo lote de 274 desenhos. Em paralelo, rastrear por que duas entregas às vezes chegam quase juntas depois de uma pausa longa. Nenhuma das três variantes de desempenho testadas justificou mudar o padrão.

## 1. O que foi medido

Gran Turismo 7 1.71, World Map diurno, Mac mini M4 com 16 GB, macOS 27.2.1 (26B131), Prospero com Metal nativo. Saída de 1920 × 1080 a 60 Hz virtuais, tesselação ativa, ray tracing desligado, limite de quatro buffers em voo e watchdog de 4 s. A resolução de saída não determina o tamanho de todos os alvos internos. Mantivemos iluminação global, sombras, água, nuvens, cubemaps e o cache persistente.

A sessão MP83 começou no pôster de World Map e Music Rally. A medição começou depois da entrada no mapa, do aquecimento e da captura de tela. O cursor partiu do Café. Dois movimentos manuais, esquerda e direita, evitaram a demonstração automática. As capturas inicial e final mostram o mapa com o Café selecionado, céu, montanhas, água, praia e textos visíveis. Elas documentam a cena usada, sem estabelecer equivalência visual integral com o PS5.

| MP83, conclusões 1450 a 1935 | Resultado |
|---|---:|
| Duração e quantidade de intervalos | 60,02 s · 485 |
| Taxa média | 8,080 fps |
| Média por quadro | 123,76 ms |
| Mediana | 120,35 ms |
| Percentil 95 | 165,32 ms |
| Percentil 99 | 270,86 ms |
| Pior intervalo | 367,29 ms |
| Intervalos acima de 200 ms | 20 |
| Intervalos abaixo de 5 ms | 19 |
| Cobertura temporal da GPU nos relatórios periódicos | 43% a 53% |

A taxa resulta da quantidade de intervalos dividida pelo tempo total. O p95 de 165,32 ms indica que cerca de 5% dos intervalos foram ainda mais lentos. A mediana de 120,35 ms mostra que corrigir apenas as travadas deixaria a maior parte dos quadros acima do orçamento.

Os tempos vêm de `VideoOutDriver::CompleteFlip`, que registra a conclusão do pedido do jogo. A apresentação física na tela acontece depois. Não houve medição do instante em que o monitor exibiu cada imagem. Os números excluem pôster, carregamento, transições, demonstração, World Circuits, garagem e corrida.

**Controle da carga.** O trecho inicial parado no Café, 1450–1650, rendeu 7,826 fps em 25,56 s. O trecho 1825–1950, depois da volta, rendeu 8,104 fps em 15,43 s. São janelas auxiliares da mesma sessão. A seleção mudou brevemente durante o minuto. Comparações futuras devem repetir a navegação. No trecho estável do Café, a carga típica era de cerca de 43,7 mil desenhos submetidos e 11,1 mil executados por 25 conclusões.

Nos 20 relatórios de desenhos em torno da janela, os contadores de descarte por shader de vértices, shader de pixel e pipeline ficaram zerados. Os 31 relatórios de taxa desse trecho indicaram zero pedidos de compilação em primeiro plano, zero compilação ativa e espera de apresentação registrada como 0,0 ms. Não apareceu falha PM4, erro de GPU ou disparo do watchdog nesse trecho. Esses dados valem para a amostra do menu.

## 2. Onde o tempo é gasto

### Separar atividade da GPU e espera do processador de comandos

A captura correlaciona envios, início e fim de execução Metal, publicação dos valores de conclusão e retomada do processador de comandos. Cada coluna representa uma sessão com diagnóstico. A MP83 teve a coleta detalhada desligada, portanto não se deve atribuir a ela os tempos internos de outra sessão.

| Tempo médio por quadro rastreado | MP80 · tradução original | MP82 · páginas compartilhadas |
|---|---:|---:|
| Quadros internos analisados | 79 | 118 |
| Duração média na linha do tempo | 131,72 ms | 127,98 ms |
| GPU em execução, intervalos unidos | 58,90 ms | 63,42 ms |
| Esperas PM4 correlacionadas, intervalos unidos | 105,95 ms | 102,07 ms |
| Parte comum à GPU e às esperas | 58,06 ms | 62,63 ms |
| Espera sem GPU rastreada em execução | 47,89 ms | 39,44 ms |
| Tempo fora de ambas as categorias | 24,93 ms | 25,13 ms |

Na MP80, a união de GPU e esperas foi de 106,79 ms. O cálculo é 58,90 + 105,95 − 58,06. Somar as duas primeiras medidas sem descontar a interseção contaria a mesma duração duas vezes. Os 24,93 ms restantes podem incluir preparação, execução do jogo, agendamento e trabalho sem cobertura. A espera é tempo decorrido e não mede consumo exclusivo de CPU. A cobertura da GPU também não mede ocupação de suas unidades de execução.

**Implicação para a meta.** Mantidos os custos da MP80, mesmo eliminando todos os intervalos sem atividade rastreada da GPU, sobrariam 58,90 ms, equivalentes a cerca de 17 fps. Seria preciso cortar pelo menos 8,90 ms adicionais de GPU nesse cenário idealizado. Esse cálculo orienta prioridades. O custo do diagnóstico e a possibilidade de reorganizar trabalho impedem tratá-lo como limite físico do M4.

### Fila Metal e sincronização

No levantamento inicial com GI79, a média foi de 305,7 envios lógicos por quadro. Cerca de 294,7 foram associados a `WAIT_REG_MEM`, comando que aguarda uma comparação de memória. O censo físico registrou 224,9 envios do renderizador e 1 auxiliar por quadro, dos quais 90,4% levavam valores de conclusão. Cerca de 94,2 anexações vazias por quadro já evitavam novos envios. Esses contadores cobrem caminhos e janelas diferentes.

- Em 37.926 de 39.197 primeiras esperas com envio, 96,76%, o valor pendente atenderia ao predicado. A escrita ainda precisava se tornar visível. A previsão sozinha nunca autoriza a execução seguinte.
- A fila ficou sem trabalho pronto por cerca de 50,0 ms por quadro. O mecanismo de consulta das conclusões curtas, `TailPoll`, registrou 31,2 ms. Ambos podem conter trabalho da GPU. Tampouco devem ser somados à tabela acima.
- A pressão pelo limite de quatro buffers foi pequena, com 155 bloqueios em 33.493 aquisições. Na amostra de 150 quadros, houve só quatro ocorrências de compute pronto ao selecionar a fila gráfica. Aprofundar a fila ou ampliar o número de threads tem prioridade baixa.
- A preparação antecipada admitiu 1.510 de 19.453 tentativas. Algumas podem já estar cobertas por um plano existente. Separar motivo de recusa e duração antes de tentar aumentar essa proporção. O histograma antigo de caminhos perdeu 1.797 registros por colisões.
- O padrão mais frequente no histograma retido, cerca de 123 vezes por quadro, foi `7901 → WAIT → 7901 → 7600`. O código AGC usa marcadores no registro `0x342`. Para identificar cada sequência, validar tamanho, dados e tags de início de 32 ou 64 bits e de fim. Os opcodes isolados não comprovam a origem.

Na MP80 houve cerca de **144 lotes com um único desenho por quadro**. Somaram 8,10 ms de execução na GPU. Entre envio e início desses lotes, 19,37 ms por quadro ficaram fora da união dos intervalos de GPU rastreados. Na MP82, os valores foram 142,8 lotes, 7,22 ms e 14,66 ms. A classificação usa os eventos entre envios físicos e pode ser afetada por envios auxiliares. O intervalo sem GPU rastreada é uma oportunidade de investigação, sem garantia de recuperação integral.

Nos 16.314 envios correlacionados da MP80, a mediana entre envio e início foi 91,46 µs, a execução mediana na GPU foi 14,75 µs e a mediana do fim até a retomada foi 16,79 µs. As medianas pertencem ao conjunto correlacionado inteiro. Não são tempos exclusivos dos lotes unitários.

### Renderização e compute

| Alvo ou identificador nativo | Evidência | Próxima medição |
|---|---|---|
| `0x920ec00000` | O lote de 274 desenhos apareceu aproximadamente uma vez por quadro. Contribuiu com 18,64 ms de GPU na MP80 e 19,95 ms na MP82. | Isolar custo de fragmentos, profundidade, amostras de textura, sobreposição de pixels e pressão de registradores. |
| `0x92209d0000` | Alvo recorrente nos lotes unitários. | Relacionar cada espera ao produtor e consumidor, incluindo escritas visíveis à CPU. |
| `e8e6209f4fd95c5f` | Classe de lotes de compute identificada pelo primeiro despacho. Cerca de nove lotes por quadro, 4,47 ms na MP80 e 5,69 ms na MP82. | Confirmar quais despachos compõem cada lote antes de atribuir o tempo a um shader. |
| `e546d264c9790ede` | Perfil detalhado anterior, 58 passagens, média de 5,23 ms, recursos 1920 × 1080. | Verificar custo unitário e frequência no mapa atual. |
| `c959b9c9bb66c77a` | Perfil anterior, 420 passagens, média de 0,72 ms, seis faces em 256 e 512. | Inspecionar amostragem, níveis de detalhe e dependências entre faces. |
| `167527d1feadb77c` | Perfil anterior, 1.101 passagens, média de 0,16 ms, texturas em camadas de 32 e 64. | Quantificar preparação repetida e trocas de encoder. |

No lote de 274 desenhos, três shaders de pixel frequentes na MP80 foram `80548f9b4c05a595`, `819248cef2d97d69` e `ae74cd89b6455394`. A frequência orienta a investigação, mas o custo por desenho ainda precisa ser medido. A chave do primeiro mudou para `55bee93a8019e85e` na MP82, confirmando que a variante alcançou o alvo.

O perfil anterior com temporização por passagem reduziu o ritmo para 6–6,5 fps e alterou a publicação rápida de conclusões. Nesse perfil, renderização representou 62,9% da soma dos intervalos de encoders. O pico de 281 itens durou 31,2–34,2 ms. Não foi demonstrado que esse pico e o grupo de 274 desenhos sejam a mesma passagem. Evitar somar ou comparar diretamente esses dois levantamentos.

## 3. Por que o mapa parece travar

Na MP83, **18 dos 20 intervalos acima de 200 ms foram seguidos imediatamente por um intervalo abaixo de 5 ms**. Os 18 pares consumiram em média 128,45 ms por quadro. Por exemplo, a conclusão 1575 levou 266,83 ms desde a anterior e a seguinte chegou 0,94 ms depois. O contador pode avançar rapidamente sem que o jogador perceba fluidez.

Em outras duas sessões, a concentração já aparece entre chamadas de `PrepareFrame`. Na MP82, os índices 1589, 1593, 1602 e 1616 reuniram de 3.490 a 3.502 eventos de desenho em 251–280 ms. Cada intervalo seguinte registrou zero desenhos e apenas eventos de envio e conclusão. Um intervalo comum registrou aproximadamente 1.745 eventos. A MP80 também mostrou esse padrão. Os eventos de gravação `D` e os contadores `DrawStats` observam pontos distintos do renderizador.

A hipótese a testar é que pedidos de apresentação ficam agrupados em alguma etapa entre produção e entrega. Ainda não há evidência suficiente para afirmar que o jogo desenhou duas vezes a mesma imagem, que o Metal descartou um quadro ou que a TV causou o atraso. Os índices de preparação e de conclusão vêm de contadores diferentes. É preciso cruzá-los pelo identificador do pedido.

## 4. Mudanças avaliadas e decisões

| Checkpoint | Experimento e resultado | Decisão |
|---|---|---|
| GI77–79 | A mediana caiu de 8,5 para 3,5 fps na GI78. Desligar as nuvens manteve os 3,5 fps. A amostra de CPU apontou consultas repetidas a `getenv` durante o vínculo de recursos. Guardar a opção de cubemap uma vez por processo e restringir as verificações aos shaders e slots elegíveis recuperou a mediana de 8,5 fps. A referência GI79 com contadores leves deu 8,25 fps em 20 s. | Preservar a correção de CPU, as nuvens e as vistas de cubemap. |
| MP80 | Instrumentação correlacionada sem dividir encoders. Antes da captura, 7,967 fps. Durante a captura, 7,486 fps. O limite inicial de 262.144 eventos deixou 126.630 de fora. Só 79 quadros internos completos foram usados no diagnóstico. | Manter a ferramenta opcional. Dobrar a capacidade e excluir a gravação do arquivo da medição. |
| MP81 | Teste A/B/A de notificação por evento independente, consultado pelo processador que fez o envio. Modos 1/5/1, com 8,380 / 7,930 / 7,675 fps e p95 de 133,75 / 138,45 / 164,44 ms. Cada janela teve 60 intervalos. | Sem ganho repetível. Modo 5 removido. Preservar o modo 1 e o teste de conclusão quando a consulta expira. |
| MP82 | Uma tradução de endereço por página de 16 KiB para grupos de 8 a 32 leituras escalares esparsas. A captura registrou 388.768 eventos sem perdas. Antes da coleta, 8,085 fps. Durante a coleta, 7,749 fps. O lote principal permaneceu caro e a primeira compilação levou vários minutos. | Manter `KYTY_MSL_SCALAR_PAGE_RUNS` desligado por padrão. O tempo de GPU observado aumentou, mas as janelas curtas não permitem atribuir toda a diferença à variante. |
| MP83 | Tradução original, coleta detalhada desligada e `KYTY_GPU_THREAD_QOS=1`. O macOS confirmou prioridade interativa. A média do minuto foi 8,080 fps. | Sem evidência de ganho sustentado. Não promover a prioridade maior a padrão. |

A queda aparente de vazão durante a coleta foi de cerca de 6,0% na MP80 e 4,2% na MP82. As janelas foram consecutivas, sem um A/B/A longo que isolasse o custo. Ainda falta demonstrar o limite desejado de 3%. Os registros detalhados servem para diagnóstico. A aprovação depende de medições leves com todos os intervalos da janela, inclusive os lentos.

## 5. Plano recomendado por prioridade

### P0 — Localizar a origem das entregas agrupadas

1. Registrar em memória o identificador do pedido, índice do buffer, origem pela CPU ou pelo fim do trabalho da GPU (EOP), número de envio, tick e instante de cada etapa. Começar em [videoOut.cpp](../../src/graphics/presentation/videoOut.cpp), passar por [graphicsRun.cpp](../../src/graphics/guest_gpu/graphicsRun.cpp), [sync.cpp](../../src/graphics/host_gpu/renderer/sync.cpp) e [swapchain.cpp](../../src/graphics/presentation/window/swapchain.cpp), terminar em [metalPresenter.mm](../../src/graphics/host_gpu/metal/metalPresenter.mm).
2. Correlacionar reserva, entrada na fila gráfica, preparação, conclusão, pedido de apresentação e instante efetivo de apresentação do drawable. Separar espera por uma imagem disponível de espera por um produtor. Gravar os dados em disco fora do trecho cronometrado.
3. Comparar os pares longos/curtos com quadros regulares. Se os pedidos já chegarem juntos, examinar a produção e o envio pelo jogo. Se chegarem espaçados e forem preparados juntos, examinar a fila gráfica e o agendamento. Se a preparação for regular e a apresentação física divergir, examinar o apresentador e a disponibilidade de drawables.
4. Medir a frequência dos pares, o p95 e o p99 depois da correção. Confirmar a ordem de apresentação e a integridade da imagem. Preservar todos os pedidos válidos.

### P1 — Reduzir as lacunas entre envios pequenos

- Em [graphicsRun.cpp](../../src/graphics/guest_gpu/graphicsRun.cpp), classificar os retornos de `PrepareWaitContinuation` por motivo e duração. Distinguir raiz ou janela já coberta, pacote curto, leitura recusada, fila ocupada e trabalho ainda sem plano. Mapear o custo até a retomada, além da quantidade de tentativas.
- Em [commandScheduler.cpp](../../src/graphics/host_gpu/renderer/commandScheduler.cpp) e [metalContext.mm](../../src/graphics/host_gpu/metal/metalContext.mm), identificar produtor, consumidor, endereço, largura, máscara, dono, callbacks e dependências de cada espera relevante. Associar cada lote unitário ao alvo e ao valor realmente publicado.
- Preparar apenas dados imutáveis do trabalho seguinte enquanto o produtor executa. Antes de usar o resultado, revalidar palavras do buffer indireto, versões, limites, mapeamentos e descritores. Em caso de mudança, usar o caminho original. Agrupar apenas comandos cuja independência e visibilidade estejam demonstradas.
- Validar escritas de 32 e 64 bits, leitura pela CPU, aliases, mudança de mapeamento, falha de GPU, reciclagem de eventos e callbacks fora de ordem. Exigir conclusão real, publicação ordenada de todos os antecessores e releitura do predicado `WAIT_REG_MEM`. Medir lacunas sem GPU, quantidade de envios físicos, p95 e tempo total por quadro.

### P1 — Reduzir o custo do lote de 274 desenhos

- Em [metalRenderer.mm](../../src/graphics/host_gpu/metal/metalRenderer.mm), confirmar por sessão o alvo, dimensões, formatos, profundidade, stencil, níveis de detalhe, shaders do jogo e chaves nativas. Os endereços e hashes podem mudar com a especialização.
- Isolar os shaders líderes com `KYTY_GPU_PASS_TARGET` e `KYTY_GPU_PASS_TARGET_SHADERS`. Comparar com o encoder intacto, pois dividir a passagem pode acrescentar gravações e recargas. Determinar se predominam fragmentos sobrepostos, largura de banda, acessos a texturas, aritmética ou pressão de registradores.
- Só então testar uma mudança em [MslEmitter.cpp](../../src/graphics/shader/recompiler/backend/msl/MslEmitter.cpp) ou no vínculo de recursos. Preservar precisão, canais, profundidade, sombras, níveis de detalhe, faces e ordem de leitura e escrita. Repetir a análise nos grupos de compute da seção 2.
- Medir o grupo isolado e o quadro completo. Só aceitar uma redução local se ela sobreviver à medição normal do mapa e às verificações visuais.

### P2 — Evitar repetir testes inconclusivos

Deixar em segundo plano novos ajustes de polling, profundidade de fila, quantidade de threads, prioridade, deduplicação de residência, agrupamento de raízes completas e cópia de etiquetas por blit. Os [checkpoints anteriores](gt7-metal-handoff.md) incluem experiências em outras telas. Reabrir uma hipótese quando houver evidência específica de custo e elegibilidade no World Map. Manter o cache de estado experimental desativado conforme o [histórico de problemas](gt7-metal-issues.md).

## 6. Como aprovar uma melhoria

| Marco | Orçamento por quadro | Redução necessária a partir da média MP83 |
|---|---:|---:|
| 12 fps | 83,33 ms | 40,43 ms |
| 15 fps | 66,67 ms | 57,09 ms |
| 20 fps | 50,00 ms | 73,76 ms |

1. Usar o mesmo checkout, uma instância e o diretório de build existente. Registrar hash do executável, versão do jogo, opções e controles. Manter a configuração visual e os limites de segurança. Medir carga a frio, primeira entrada, mapa aquecido e retorno de outra cena separadamente.
2. Tirar uma captura antes e outra depois da janela. Repetir iluminação, seleção e movimentos manuais. Descartar a **janela inteira** se houver mudança de tela ou demonstração. Manter travadas e intervalos curtos dentro das janelas válidas. Separar cada teste de desempenho das coletas detalhadas.
3. Comparar uma alteração por vez em A/B/A, com pelo menos três trechos de 30 s por configuração. Verificar se a carga de desenhos, os descartes, a atividade de compilação e o estado visual são comparáveis. Registrar média, mediana, p95, p99, pior intervalo e pares longos/curtos.
4. Para declarar **20 fps sustentados**, exigir três amostras de 60 s, cada uma com média de pelo menos 20 fps e p95 de até 50 ms. Reportar o p99. Verificar o ritmo de apresentação física assim que estiver instrumentado. A MP83 falhou na primeira amostra.
5. Exigir ausência de novos descartes, falhas PM4, erros de GPU e watchdog. Conferir céu, montanhas, reflexos, iluminação, água, praia, sombras, árvores, textos, ícones e cintilação na primeira entrada e no retorno. Nenhum ganho pode depender de reduzir a resolução, ocultar artefatos ou pular trabalho do jogo.

## 7. Evidências e reprodução

O [histórico do menu](gt7-metal-menu.md) contém os checkpoints 79–83. O [relatório de continuidade](gt7-metal-handoff.md), as [notas visuais](gt7-metal.md) e o [registro de problemas](gt7-metal-issues.md) preservam as correções anteriores. A rodada usou a árvore local modificada na branch `prospero/gt7-metal`, com base `419bc1e`. O commit isolado não reproduz essas alterações.

**Diretório local de evidências**, a partir da raiz do checkout

```text
../build/kytx/gt7-layered-cube-depth-20261213-041807/
```

| Arquivos locais | Conteúdo |
|---|---|
| `PLANO-20FPS.md`, `perf-map.log`, `perf-map-queue.csv` | Plano inicial, referência GI79 e amostra de filas. |
| `mp80-identity.json` a `mp83-identity.json` | Executável, hash SHA-256, parâmetros e controles por sessão. |
| `mp80.log` a `mp83.log`, `mpNN-flips.csv` | Carga, falhas, compilação e instante monotônico de cada conclusão. Substituir NN pelo número da sessão. |
| `mp80.csv.gz`, `mp82.csv.gz` | Eventos detalhados comprimidos. MP80 é parcial. MP82 não perdeu eventos. |
| `mp83-poster.jpg`, `mp83-map.jpg`, `mp83-after.jpg` | Pôster excluído, mapa antes e depois da medição. |
| `world-map-perf.patch`, `map-timeline.log`, `map-msl.log` | Mudanças da rodada e resultados dos testes Metal. O patch foi preparado sobre a árvore local anterior. |

O executável MP83 `kyty_emulator-mapperf` teve SHA-256 `6593e6018ab1a746bebaaaaaaacdf3b1e296b49bd6a9f0ebad4ff684efaafeb4`. A sessão de teste foi encerrada depois da medição. Os dados brutos e as capturas permanecem locais.

**Recalcular os resultados sem abrir o jogo** — executar a partir da raiz do checkout.

```sh
cd ../build/kytx/gt7-layered-cube-depth-20261213-041807
python3 perf-map-summary.py
python3 perf-flips.py mp80 1350-1468 1471-1549
python3 perf-flips.py mp81 1360-1420 1520-1580 1680-1740
python3 perf-flips.py mp82 1400-1498 1501-1618
python3 perf-flips.py mp83 1450-1935 1450-1650 1825-1950
python3 analyze-probe.py mp80
python3 analyze-probe.py mp82
python3 probe-spikes.py mp80
python3 probe-spikes.py mp82
```

Para conferir os pares no minuto MP83, usar o mesmo diretório e o arquivo de conclusões.

```python
import csv
from statistics import mean

with open("mp83-flips.csv", newline="") as arquivo:
    t = {int(i): int(ns) for i, ns in csv.reader(arquivo)}
ms = [(t[i] - t[i - 1]) / 1e6 for i in range(1451, 1936)]
pares = [(a, b) for a, b in zip(ms, ms[1:]) if a > 200 and b < 5]
print(len(ms), sum(a > 200 for a in ms), sum(a < 5 for a in ms), len(pares))
print(round(mean((a + b) / 2 for a, b in pares), 2))
```

O resultado esperado é `485 20 19 18` e `128.45`. A análise considera somente pares inteiros dentro da janela.

**Instrumentação opcional.** Em [metalFrameProbe.h](../../src/graphics/host_gpu/metal/metalFrameProbe.h), `KYTY_FLIP_TIMES` define um arquivo novo de conclusões. `KYTY_METAL_FRAME_PROBE` e `KYTY_METAL_FRAME_FROM` selecionam arquivo e início da captura limitada a 120 quadros. Os registros identificam envio físico (`S`), tempos da GPU (`G`), espera com envio (`W`), publicação (`P`), predicado satisfeito (`R`), desenho (`D`) e compute (`C`). A análise descarta os extremos da captura. A escrita do arquivo pode bloquear a thread que a executa. Excluir essa etapa do teste de desempenho.

**Testes realizados na rodada.** Passaram os testes `shader_cfg`, `pm4_root_snapshot`, `pm4_prepare_pool`, `guest_queue_wake`, `resource_tracking` e `resource_materialization`. A linha do tempo Metal foi testada com e sem validação. Os testes nativos de MSL com validação da API e dos shaders confrontaram as leituras escalares com a implementação anterior e com o mapeamento físico esperado, incluindo páginas ausentes e descontínuas. Esses testes verificam correção em casos controlados. A evidência de desempenho do jogo está na sessão MP83.
