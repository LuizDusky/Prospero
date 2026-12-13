# World Map no M4 — decisão após a MP91

13 de dezembro de 2026 · [Registro MP87–91](gt7-world-map-plano-mp87.md)

**Prioridade para a MP92.** Explicar por que a duração de vários tipos de trabalho Metal muda ao mesmo tempo dentro da mesma execução. Manter o modo inline desligado e a ordem de conclusão intacta. Esta revisão usa arquivos locais já gravados. Nenhuma nova sessão de jogo foi executada.

## Uma mudança de ritmo na MP87

Os índices abaixo são de preparação, com fim exclusivo. Escolhi os três trechos depois de encontrar um intervalo sem envios unitários acima de 0,5 ms no alvo `0x92209d0000`. São janelas exploratórias de seis quadros, curtas demais para avaliar FPS sustentado.

| MP87 | Eventos D / C | Intervalo médio (ms) | GPU rastreada (ms) | 103 envios unitários por quadro (ms) | Lote de 274 (ms) | Compute exclusivo (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1597–1603 | 10.472 / 840 | 158,94 | 86,01 | 12,83 | 23,25 | 21,80 |
| 1603–1609 | 10.483 / 866 | 113,95 | 52,20 | 3,29 | 15,68 | 17,86 |
| 1609–1615 | 10.484 / 866 | 166,38 | 90,88 | 14,03 | 22,80 | 21,32 |

Do trecho central ao seguinte há apenas um evento de desenho a mais e o mesmo número de despachos. A cobertura de GPU aumenta 38,68 ms dos 52,44 ms de diferença por quadro. Contagens próximas ainda permitem variações de recursos, pixels, sincronização e concorrência. A duração entre início e fim de um command buffer inclui possíveis interrupções. Não mede ocupação das unidades de shader.

Mesmo no trecho rápido, há **61,75 ms fora das janelas de GPU**. A meta de 50 ms exige investigar tanto o tempo de GPU quanto os intervalos entre trabalhos.

## Verificação em janelas maiores

| Média em ms por quadro | MP86 [1450,1509) | MP87 [1575,1625) |
|---|---:|---:|
| Intervalo total | 126,97 | 157,54 |
| GPU rastreada | 59,88 | 83,62 |
| Envio até início, fora da GPU | 25,61 | 31,41 |
| Fim até entrada do callback, fora das anteriores | 15,21 | 18,08 |
| Espera até releitura, fora das anteriores | 7,01 | 6,34 |
| Sem cobertura dessas categorias | 19,26 | 18,10 |

Os intervalos são recortados pela primeira ocorrência de cada índice limite, unidos e classificados na ordem da tabela. O serial liga S a G. A última linha pode incluir CPU, escalonamento e trabalho sem rastreamento. A sobreposição temporal não demonstra dependência. As três últimas colunas da primeira tabela são subconjuntos da GPU e não devem ser somadas ao total.

- O lote de 274 desenhos em `0x920ec00000` custa 21,28 e 21,72 ms. O compute exclusivo ocupa 21,29 e 21,08 ms. O par `e8e6209f4fd95c5f` → `e546d264c9790ede` aparece uma vez por quadro e ocupa 4,93 e 4,26 ms, incluindo ambos os despachos.
- Nos envios unitários ao alvo `0x92209d0000`, 0 de 6.077 e 350 de 5.150 ultrapassam 0,5 ms. Para o PS `94c8b4ddeaa925fb`, a mediana fica perto de 0,012 ms e o p95 passa de 0,015 para 0,740 ms. Executáveis e diagnósticos diferem. Esta comparação não identifica uma regressão de código.
- Ao ampliar a MP87 para [1575,1644), a média sobe a 199,23 ms, incluindo uma lacuna de 2,43 s perto de 1627. A pausa de 24,8 s entre reservas 1651 e 1652 ocorreu depois do fim de `mp87-waits.csv`. Não vincular as duas pelo número de quadro.
- Na MP91, A1/B1/A2 registraram 6,688 / 6,668 / 6,757 fps. Os incrementos de swapouts do sistema foram 1.132 / 20.232 / 8.020 páginas. Há variação de pressão de memória entre janelas. Não atribuir esses totais ao Prospero nem concluir que inline causou a cauda de B1.

## Próximo experimento

1. Usar a mesma build MP89, 1080p/60 Hz, RT desligado, máximo de quatro buffers, watchdog de 4 s, mesmo cache e ponto do mapa. Confirmar o mapa visualmente antes e depois. Fazer uma janela limpa e outra curta com Metal System Trace, sem perfil simultâneo por passagem. Marcar os intervalos pelo relógio comum e separar as cargas de 258 e 274 desenhos.
2. Comparar, em blocos com carga semelhante, os envios unitários acima de 0,5 ms, outras filas na GPU, pausas do thread de envio, conclusão e pressão de memória. Se a cauda coincidir com outro cliente de GPU ou paginação, repetir mudando apenas essa condição. Se aparecer apenas com diagnóstico, medir o custo do coletor antes de alterar o renderizador.
3. Se persistir com o processo isolado, verificar quais recursos ou dependências mudam nos envios lentos. Para medir vértices e fragmentos, separar os acumuladores de [metalPassTimer.mm](../../src/graphics/host_gpu/metal/metalPassTimer.mm#L294) por alvo, número de desenhos e assinatura ordenada da passagem. O log atual junta 57 passagens com 5.947 itens sob o mesmo rótulo misto. Usar as quatro fronteiras com encoder intacto e sem o modo fragment-only. Conferir quantas passagens tiveram amostras válidas. Os estágios podem se sobrepor.
4. Quando a GPU estiver ociosa, localizar o primeiro intervalo longo entre releitura, gravação, commit e callback. Só testar um agrupamento onde a ordem das escritas, a visibilidade e a conclusão estiverem demonstradas. Repetir a triagem A/B/A antes do protocolo de aceitação da MP91.

Reprodução local a partir da raiz do checkout, com os CSVs e os registros de memória originais. O auxiliar específico da captura permanece junto às evidências.

```sh
cd ../build/kytx/gt7-layered-cube-depth-20261213-041807
python3 mp91-review.py
```
