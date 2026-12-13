# GT7 no M4 — revisão da MP86 e plano a partir da MP87

13 de dezembro de 2026 · Prospero · Somente World Map · [Relatório anterior](gt7-world-map-desempenho-m4.md)

**Decisão.** A primeira investigação deve descobrir por que a preparação de uma imagem às vezes fica atrás do trabalho destinado à próxima. Para elevar a média, atacar também o custo do lote de 274 desenhos e os envios unitários ao Metal. Preservar o `SuspendPoint`. Nenhum resultado desta rodada demonstra que ele possa ser eliminado.

## O que mudou desde a MP83

A meta de **20 fps sustentados** continua aberta. A MP83 registrou 8,080 fps em 60,02 s com prioridade interativa. A MP86 acrescentou diagnóstico, retirou essa prioridade e capturou parte da transição. A comparação direta não isola uma mudança de desempenho.

| Sessão ou trecho | Observação | Uso recomendado |
|---|---|---|
| MP84 | Pressão de memória interrompeu a captura longa. | Excluir da comparação. |
| MP85 | 80 pedidos da CPU, quatro pares longo/curto na conclusão, nenhum na reserva. Todos os horários de apresentação do drawable eram inválidos. | Localizar a primeira divergência. Não estimar a taxa visível por callbacks inválidos. |
| MP86, pedidos 1390–1469 | 80 pedidos da CPU, 1.760 eventos, sem perdas ou duplicatas. Sete pares surgiram na retirada da fila. Só 69 intervalos entre IDs adjacentes têm horários válidos do drawable. | Diagnóstico de etapas. Inclui transição. |
| MP86, conclusões 1550–1800 | 250 intervalos em 34,79 s após a exportação dos registros. **7,186 fps**, mediana 131,20 ms, p95 276,33 ms, p99 395,85 ms, máximo 603,37 ms. | Referência exploratória. Não é uma sessão limpa de 60 s. |

O trecho 1550–1750 registrou 7,626 fps. Os 50 intervalos seguintes caíram para 5,836 fps. Os dez blocos de desenhos até 1800 mantiveram 11.136–11.148 execuções por 25 conclusões, sem descartes registrados. Os 18 relatórios de taxa no trecho indicaram zero compilação ativa e zero pedidos em primeiro plano. Não excluir a cauda lenta. Não há dados suficientes para atribuí-la a memória, temperatura, GPU ou atividade externa. A captura local `mp86-map.jpg` mostra o mapa diurno com o Café selecionado.

## 1. A imagem atual parece esperar pela próxima

A etapa I registra a fila gráfica sob o mutex, imediatamente antes da inserção. T registra a retirada. J antecede a coleta de lixo e q vem depois dela. A mediana I→T foi de 0,009 ms, o p95 de 167,278 ms e o máximo de 240,318 ms. O máximo T→J foi de 0,003 ms e o p95 J→q de 0,002 ms. A maior demora já ocorreu quando a coleta de lixo começa.

| Estado à entrada do pedido | Pedidos | Mediana I→T | Máximo | Acima de 50 ms |
|---|---:|---:|---:|---:|
| Fila gráfica vazia | 29 | 0,004 ms | 209,685 ms | 1 |
| Apenas um `SuspendPoint` | 40 | 0,012 ms | 0,464 ms | 0 |
| Dois predecessores, primeiro `SuspendPoint` | 10 | 162,194 ms | 240,318 ms | 10 |
| Apenas um `Graphics` | 1 | 130,991 ms | 130,991 ms | 1 |

O segundo predecessor ainda não tem tipo registrado. O pedido 1390 encontrou a fila vazia com o processador ocupado e antecede a janela de trabalho detalhado. Os outros **11 atrasos** permitem cruzar os dois CSVs pelo mesmo relógio monotônico. A quantidade de predecessores descreve a fila gráfica, não todas as filas.

**Novo cruzamento.** Em 56 pedidos rápidos, com até 5 ms na fila e um único alvo de exibição observado entre a retirada anterior e a inserção atual, a associação entre índice e endereço foi consistente. O índice 0 coincidiu com `0x8200a00000` em 21 casos, o 1 com `0x8201270000` em 17 e o 2 com `0x8201ae0000` em 18. Os três endereços aparecem no registro de buffers da sessão.

Nos **11 de 11** atrasos cobertos, entre I e T, os desenhos direcionados a esses três endereços atingiram exclusivamente o endereço associado ao **pedido seguinte**. A tabela destaca os três casos na faixa de carga estabilizada do mapa.

| Pedido | Índice atual → seguinte | Espera I→T | Eventos de desenho | Alvo de exibição durante a espera | GPU rastreada | Esperas PM4 |
|---|---|---:|---:|---|---:|---:|
| 1456 | 2 → 0 | 118,11 ms | 1.745 | 286 em `0x8200a00000` | 53,64 ms | 95,79 ms |
| 1458 | 1 → 2 | 130,99 ms | 1.757 | 286 em `0x8201ae0000` | 59,31 ms | 107,78 ms |
| 1463 | 0 → 1 | 142,78 ms | 1.745 | 286 em `0x8201270000` | 70,08 ms | 113,10 ms |

GPU e esperas se sobrepõem. O intervalo contém aproximadamente um quadro de gravação. Essa associação é inferida de eventos de desenho e do primeiro alvo de cor. Não identifica todos os acessos de compute, cópias ou aliases. Tampouco comprova que o buffer atual já estava pronto ou que se pode passar à frente de comandos anteriores.

O critério de par é um intervalo acima de 200 ms seguido de outro abaixo de 5 ms. Nos 69 intervalos válidos de apresentação não houve pares com esse critério, mas a mediana foi 150 ms e o p95 foi 350 ms. Por exemplo, o par do pedido 1394 passou de 438,78 / 0,94 ms na conclusão para 400 / 33,33 ms no drawable. A pausa longa continuou visível na linha do tempo da apresentação. O horário do drawable também não mede a varredura física da TV.

## 2. Quanto custa um quadro com a carga estabilizada

O intervalo de preparação **[1450, 1509)** exclui a maior parte da transição e o último índice parcial. Os 59 quadros tiveram em média 1.747 eventos de desenho. Repetir a análise em **[1475, 1509)**, com 34 quadros, produz valores próximos. As contagens são de gravação de comandos. Os contadores de execução em `DrawStats` têm outro escopo.

| Medida por quadro | 59 quadros | 34 quadros |
|---|---:|---:|
| Intervalo médio entre limites da captura | 126,97 ms | 128,66 ms |
| União dos intervalos de GPU | 59,88 ms | 60,69 ms |
| União das esperas até a releitura | 100,00 ms | 101,09 ms |
| GPU no lote de 274 desenhos, primeiro alvo `0x920ec00000` | 21,28 ms | 21,61 ms |
| GPU nos lotes unitários correlacionados | 5,92 ms | 5,93 ms |
| Tempo entre envio unitário e início, fora da GPU rastreada | 14,69 ms | 14,72 ms |
| Parcela da linha anterior no alvo `0x92209d0000` | 10,70 ms | 10,82 ms |

O lote principal representa cerca de 36% da cobertura temporal da GPU na janela de 59 quadros. O alvo `0x92209d0000` concentra cerca de 73% das lacunas dos envios unitários. Os intervalos são unidos dentro de cada categoria. Não somar linhas nem tratar essas lacunas como economia garantida. Mesmo com todas as lacunas eliminadas, manter o trabalho de GPU medido deixaria cerca de 60 ms por quadro, acima dos 50 ms pretendidos.

**Correção de interpretação do censo.** Das 37.737 esperas da captura completa, 37.027 tiveram publicação e releitura correspondentes. Em 26.083 casos houve um envio físico identificável pelo tick do produtor, incluindo 18.145 lotes de um desenho. Os 10.944 casos classificados juntos como ausentes ou ambíguos tinham **zero** eventos de envio para o tick pesquisado. Nenhum tinha vários. Em 10.589 deles o tick da publicação era o da própria espera. Outros 710 casos não tinham publicação exata observada.

O caminho `AttachQueuePrefix` pode anexar um tick lógico a um envio existente sem produzir novo evento físico. É uma explicação a verificar, não uma atribuição para os 10.944 casos. A mediana da publicação até a releitura foi 0,0002 ms e o p95 foi 0,0152 ms. Aumentar a frequência de consulta tem prioridade baixa.

## 3. Ordem de execução proposta

### MP87 — Confirmar a ordem e medir uma referência limpa

1. Usar o mesmo executável, cache, preset e navegação. Separar entrada fria, mapa aquecido e retorno. Fazer uma janela limpa de 60 s no Café com movimentos manuais equivalentes, sem coleta de eventos detalhados. Em outra sessão curta, iniciar a coleta após dois blocos completos de 25 conclusões com carga estável. Usar 80 pedidos por captura. Não fixar o início em 1390, pois a duração da transição variou.
2. Em [graphicsRun.cpp](../../src/graphics/guest_gpu/graphicsRun.cpp), registrar sob o mesmo mutex uma sequência monotônica de entrada e saída, IDs e tipos dos dois primeiros predecessores, item em execução e tempo bloqueado. Separar o momento de chegada da submissão do momento em que ela entra na fila. Em [videoOut.cpp](../../src/graphics/presentation/videoOut.cpp), ligar o ID reservado ao índice, endereço, geração do registro e instante da solicitação.
3. Em [metalRenderer.mm](../../src/graphics/host_gpu/metal/metalRenderer.mm), registrar a identidade do recurso, sub-recurso, backing, geração, último escritor e conclusão do produtor selecionado por `PrepareDisplayTexture`. Cobrir render, compute, blit e aliases. Em [metalContext.mm](../../src/graphics/host_gpu/metal/metalContext.mm), ligar cada anexação lógica ao serial físico real, ou marcar o caso já concluído. Não inferir o serial pelo evento anterior.
4. **Decisão.** Se o último escritor já terminou, localizar quem inseriu trabalho da próxima imagem antes da preparação e verificar o contrato de ordenação da API. Se a reserva chegou tarde, investigar o produtor da CPU. Se o escritor ainda está pendente, priorizar a passagem responsável. Reproduzir em duas capturas estáveis antes de alterar a ordem. Não mover o pedido dentro da fila apenas por reconhecer um endereço.

### MP88 — Primeiro experimento de regularidade

Se a MP87 comprovar uma inversão entre a ordem exigida de reserva e a ordem de inserção, testar um ponto único de sequenciamento para os pedidos afetados. Se a ordem for legítima, conservar a fila. Avaliar preparar antecipadamente apenas metadados imutáveis do pedido e revalidá-los ao executar. Não antecipar a leitura dos pixels ou a notificação. Se a medição mostrar que só o trabalho do produtor consome o intervalo, pular esse experimento e ir à MP89.

Preservar barreira, semáforo e reset de `SuspendPoint`, conclusão real do produtor, operações de prioridade e ordem de publicação. Cobrir pedidos simultâneos, cancelamento, processamento já iniciado, reutilização de índice, troca de mapeamento, erro da GPU e escrita posterior por outro encoder. Comparar p95/p99 de I→T e dos drawables, intervalos acima de 200 ms, repetição de imagens e taxa média. Uma melhora só em `CompleteFlip` é insuficiente.

### MP89 — Primeiro experimento de vazão

No alvo `0x92209d0000`, começar pelo shader de pixel `9eabf4308a50b84a` e depois `57e228b851067636`. Confirmar por sessão a identidade do recurso e as variantes de pipeline. Auditar a cadeia escrita → publicação → releitura → consumo, incluindo observadores da CPU e de outras filas. Quantificar o custo **exclusivo** dos grupos elegíveis antes de implementar agrupamento. Se uma leitura da CPU exigir publicação intermediária, conservar esse limite. Só sobrepor preparação independente com dependências demonstradas.

Registrar envios físicos por quadro, lacunas fora da GPU, tempo de GPU e tempo de quadro. O primeiro marco é 12 fps, ou 83,33 ms por quadro. Eliminar integralmente os 14,69 ms estimados ainda deixaria cerca de 112 ms na janela instrumentada. O resultado justifica trabalhar também na MP90.

### MP90 — Reduzir o custo de GPU

Medir o lote de 274 desenhos com o encoder intacto. Usar os shaders `80548f9b4c05a595`, `819248cef2d97d69` e `ae74cd89b6455394` para orientar a investigação. O perfil dividido da MP85 só ordena candidatos. Distinguir sobreposição de fragmentos, custo de textura, largura de banda e pressão de registradores. Selecionar uma alteração por vez a partir dos contadores. Validar resultado no lote intacto e no quadro inteiro. Se o custo migrar, repetir o levantamento dos despachos de compute.

### MP91 — Aceitação

Comparar A/B/A com três trechos de pelo menos 30 s por configuração. Medir pressão de memória e atividade de compilação fora do caminho crítico. Manter as pausas na avaliação. Repetir o protocolo de três janelas de 60 s em 1080p a 60 Hz, cada uma com média mínima de 20 fps e p95 de até 50 ms. Informar p99, máximo e cobertura de horários válidos dos drawables. Não preencher tempos ausentes com zeros. Verificar primeira entrada e retorno, céu, água, iluminação, reflexos, textos e cintilação. Manter RT desligado, quatro buffers em voo e watchdog de 4 s. Sem novos descartes, falhas PM4 ou erros de GPU.

## Reprodução da revisão

A análise usou os registros locais, sem abrir o jogo ou recompilar. O SHA-256 do executável MP86 coincide com o registrado na rodada, `89b7650a6e6fbcf6c6ccbbaec02d7740c032b52d451591ac129b0fc96c1b16bd`. Os CSVs, logs e o script auxiliar específico dessa captura ficam no diretório de evidências. Os caminhos abaixo partem da raiz do checkout local.

```sh
cd ../build/kytx/gt7-layered-cube-depth-20261213-041807
python3 ../../../source/tools/analyze_flip_chain.py mp85-chain.csv
python3 ../../../source/tools/analyze_flip_chain.py mp86-chain.csv
python3 ../../../source/tools/analyze_wait_producers.py mp86-waits.csv
python3 perf-flips.py mp86 1550-1750 1750-1800 1550-1800
python3 mp86-review.py
```

O script local `mp86-review.py` cruza os dois CSVs por `CLOCK_UPTIME_RAW`, sem equiparar números de pedido e índices de preparação. As estatísticas de apresentação usam somente IDs adjacentes com horários válidos no relógio do drawable. Os resultados deste documento descrevem a captura existente. MP87 a MP91 são propostas.
