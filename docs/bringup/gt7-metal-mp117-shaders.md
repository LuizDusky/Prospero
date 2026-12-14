# MP117 — preparar shaders e pipelines do GT7 no M4

Este checkpoint trata do carregamento. A meta de 20 fps continua em aberto. A base local é o preset cumulativo da MP110, com o mesmo executável de controle preservado, 1080p, 60 Hz, ray tracing desligado, watchdog de 4 s, até quatro lotes em voo e navegação manual. Os controles de medição por passagem e divisão de lotes ficaram em zero. A árvore de trabalho já continha mudanças locais posteriores à MP110. O preset preserva os controles, mas os dois binários têm fontes diferentes.

## Onde ocorre a espera

Uma biblioteca Metal contém funções. Para desenhar, o driver ainda precisa combinar funções, formatos de destino, estado de mesclagem e outros parâmetros em um pipeline (PSO). Uma mesma função pode participar de vários pipelines. As combinações só são conhecidas depois que o jogo as pede. Alterações na fonte, no perfil de linguagem, no dispositivo ou na versão do sistema podem invalidar o trabalho anterior.

- A janela separa leituras de bibliotecas (Cached), preparações novas (New), pipelines construídos ou recuperados (Pipelines), acertos estritos no arquivo (archived) e gravações pendentes (Saving). Os contadores são cumulativos por processo e incluem antecipação. A parcela archived já está em Pipelines.
- Com `KYTY_METAL_NATIVE_CACHE_BUILD=async`, o primeiro uso de uma fonte ausente ainda depende do compilador interno. A gravação persistente usa outra fila, serial e com até 512 entradas. A fonte é registrada por SHA-256 para recuperação offline. O modo anterior, `1`, continua disponível.
- O jogo abre um arquivo verificado apenas para leitura. A gravação de descritores de renderização já provocou falha no driver. Por isso o gravador fica em um programa separado. Um segundo processo exige acertos estritos do Metal antes da substituição atômica. Se o arquivo faltar ou uma combinação ficar de fora, o jogo cria o pipeline normalmente. Mesh continua pelo caminho original.
- A antecipação mantém 128 posições na partida e permite até 1.024 na rota observada depois do primeiro uso. A fila deixa de admitir novas tarefas enquanto há pedidos em primeiro plano. Um salto confirmado para o histórico preserva o trecho da rota recente já liberado e volta à janela curta no histórico. Colisões de identificadores de previsão só afetam a ordem. A execução sempre usa a chave inteira.

## Reprodução

No Mac com Xcode e compilador Metal instalados, use a mesma pasta de build arm64 já configurada para o projeto. Estes exemplos partem da raiz do código. Feche o jogo antes da preparação offline. O arquivo é local ao dispositivo e à versão do jogo.

```bash
build=../build/kytx
cache="$build/gt7-m4-bincache"
bash tools/build_metal_archive.sh "$build"
python3 -B tools/precompile_native_cache.py "$cache" --jobs 5
python3 -B tools/prepare_metal_archive.py "$build/metal_archive" "$cache" gt7-171 --limit 32 --test-only
python3 -B tools/prepare_metal_archive.py "$build/metal_archive" "$cache" gt7-171 --limit 2112 --if-needed
for mode in driver archive; do
  python3 -B tools/prepare_metal_archive.py "$build/metal_archive" "$cache" gt7-171 --recent-only --limit 4096 --replay "$mode"
done
```

A preparação requer um journal v2 da mesma instalação e as bibliotecas correspondentes. A opção de replay mede a criação serial de pipelines a partir do último registro de primeiro uso, sem alterar o arquivo. O cronômetro cobre o laço de carga das funções e criação dos pipelines. A inicialização do dispositivo, a abertura do arquivo, a tradução de código do jogo e os desenhos ficam fora. Confira plan, patches, mesh_excluded, skipped, hits e misses antes de comparar os tempos.

No ambiente do processo da MP110, preserve os diretórios de cache, o compilador e o SDK de `xcrun`, o journal v2 com tag `gt7-171`, o modo forecast, dois trabalhadores, histórico combinado e deduplicação. Aplique somente ao processo de teste as seguintes alterações de cache.

```bash
unset KYTY_METAL_NO_BINARY_ARCHIVE KYTY_METAL_BINARY_ARCHIVE
export KYTY_METAL_NATIVE_CACHE_BUILD=async
export KYTY_METAL_READONLY_ARCHIVE=1
export KYTY_METAL_NEXT_SCENE_WINDOW=1024
```

O atalho local de desenvolvimento verifica os hashes do controle e da MP117, a assinatura e a ausência de outro emulador. A opção `--prepare-cache` faz a preparação com o jogo fechado. Nenhuma compilação integral do histórico é exigida ao abrir o jogo. Para voltar ao controle, use diretamente `mp110-launch.py` na pasta do preset.

## Verificação no M4

```bash
python3 -B tests/metalArchivePublicationTests.py
bash tools/test_metal_shader_cache.sh "$build"
bash tools/test_metal_pipeline.sh "$build"
ctest --test-dir "$build" --output-on-failure -R '^(shader_cfg|guest_queue_wake|pm4_root_snapshot|pm4_prepare_pool|resource_materialization|resource_tracking)$'
```

Em 13/12/2026 os dois testes Metal passaram, inclusive o bloqueio controlado do compilador externo até a GPU concluir a prova MSL 3.0/3.2, a reabertura das bibliotecas, o salto para histórico, a recuperação dos índices adiados, a tesselação e a deduplicação. Passaram os seis testes selecionados do CTest. A preparação inicial compilou 1.806 bibliotecas e a sessão posterior deixou mais 17 para completar offline. A nova varredura encontrou 19.863 fontes e zero binários pendentes.

### Jogo real, primeira revisão

O mapa abriu. O primeiro intervalo de 1 a 1.200 apresentações durou 44,46 s. Na demonstração de 1970 houve um intervalo de 96,477 s entre as apresentações 3.590 e 3.591. A imagem voltou. Depois, na apresentação 4.848, o watchdog encerrou o processo com código 3 após um lote exceder 4 s. O diagnóstico lista os desenhos 843474 e 843475. Essa espera da GPU precisa de investigação separada. O registro não prova que a compilação tenha causado o encerramento.

A previsão apontou a posição 5.024 após apenas 317 pedidos e deixou 3.258 posições adiadas. A revisão seguinte limita o avanço no histórico e inclui pipelines de tesselação no arquivo. Repetir a mesma rota com o mesmo carro de demonstração é necessário para avaliar o intervalo no jogo. Comparações de demonstrações diferentes ou testes isolados de pipelines não validam o tempo de carregamento do jogo.

### Segunda revisão e arquivo verificado

A gravação e verificação offline levaram 4 min 55 s. O arquivo final de 480.217.360 bytes substituiu o primeiro. Foram verificados 1.888 pipelines de renderização, incluindo 40 de tesselação, e 224 de compute. Um novo processo confirmou 2.112 acertos e zero falhas. A preparação com `--if-needed` repetiu a verificação e manteve o arquivo. Os quatro testes simulados de publicação cobrem falhas do gravador e do verificador, arquivo já válido, substituição e modo de teste.

O replay serial da sessão anterior encontrou 1.127 chaves. Cinco exigiam mesh. As mesmas 971 de renderização e 151 de compute foram processadas em cada rodada. O caminho do arquivo acertou todas as 1.122, incluindo 35 de tesselação.

| Ordem de execução | Caminho | Tempo total | Maior espera individual |
| --- | --- | ---: | ---: |
| 1 | Driver antes da preparação | 45,38 s | 889,90 ms |
| 2 | Arquivo verificado | 3,39 s | 21,50 ms |
| 3 | Driver depois da preparação | 1,01 s | 12,68 ms |
| 4 | Arquivo verificado | 2,63 s | 28,34 ms |

O cache do driver aqueceu entre medições. A rodada 3 foi a mais rápida. O arquivo oferece cobertura verificável para a rota conhecida. Os tempos não isolam o ganho do arquivo nem preveem o tempo de uma cena inédita.

### GT7 no M4 com a segunda revisão

O pôster World Map / Music Rally apareceu. Aos 1.024 trabalhos de antecipação, o log registrou 928 leituras, zero shaders novos e 930 acertos de pipeline, sem falha de consulta. Até a apresentação 1.250 houve três solicitações em primeiro plano, somando 4,1 ms, ante 17 e 115,8 ms na primeira revisão. O intervalo desde a primeira apresentação até a 1.250 passou de 52,34 para 48,87 s. São dois ensaios com caches diferentes. As pausas de 7,23 s e 5,34 s antes do pôster ocorreram em uma janela sem solicitação de compilação em primeiro plano registrada. É preciso medir tradução, carregamento de recursos e esperas de fila separadamente para atribuir o tempo restante.
