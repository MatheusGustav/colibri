# Qwen3.6-35B-A3B num notebook de 12 GB (fork do colibri)

> Fork de [JustVugg/colibri](https://github.com/JustVugg/colibri) com otimizações
> para rodar o **Qwen3.6-35B-A3B** (35B no total, 3B ativos, MoE) num
> **Dell Inspiron 3501**: Intel i3-1005G1 (2 núcleos / 4 threads), **12 GB de
> RAM**, SSD NVMe, Fedora — sem GPU. Todo o trabalho está na branch
> [`qwen36-notebook-otimizacoes`](../../tree/qwen36-notebook-otimizacoes).

## O problema

O colibri original não abria esse modelo neste notebook: o pico de memória
batia **8,7 GB** só para carregar, e com o sistema aberto a máquina ficava sem
RAM. Mesmo forçando, a leitura de um texto médio levava mais de um minuto e a
resposta saía a menos de 2 palavras por segundo.

## O que mudou

Todas as otimizações ligam/desligam por variável de ambiente (`Q36_*`). **Com
elas desligadas, a saída é bit-idêntica ao colibri original** (verificado com
`DUMP_LAYERS` + `cmp`). O modelo em si não foi alterado — tudo é o modo de
executá-lo.

| Área | Mudança |
|---|---|
| **Memória** | Quantiza cada matriz densa ao ler e deixa a tabela de embeddings no disco. Pico **8,7 → 4,8 GB**. |
| **Leitura (prefill)** | MoE agrupado por especialista com busca concorrente; DeltaNet em lote; kernels AVX-512 bit-idênticos ao AVX2. |
| **Cache de conversa** | Guarda o estado ao fim de cada turno (memória + disco) e reaproveita entre mensagens; corrige o formato para não reler a resposta anterior. |
| **Redução de especialistas** (opt-in) | `Q36_TOPK` limita quantos especialistas por token; `Q36_TOPP` corta os de menor peso (adaptativo). |
| **Orçamento de raciocínio** (opt-in) | `Q36_THINK_MAX` fecha o bloco `<think>` após N tokens; encolhe sozinho quando o limite de resposta é pequeno. |
| **Tokenizador** | Casado com o pré-tokenizador oficial da HF (fim de mensagem, espaços/indentação, Latin-1) — conferido em 427k tokens. |
| **Ferramentas** | `coli serve` passa a aceitar `tools` do Qwen3.6 no formato XML oficial (antes: HTTP 400). |
| **Correção de bug** | Com `PILOT=1`, um slot em uso podia ser expulso pelo prefetch, fazendo a saída variar entre rodadas. Corrigido (também afetava o original). |

## Resultados

Medido com um parágrafo de 159 tokens e um texto de 1.113 tokens, cap 40:

| Métrica | Colibri original | Este fork (com redução 6 + adaptativo) |
|---|---|---|
| Pico de memória | 8,7 GB (não abria) | **4,8 GB** |
| Ler um parágrafo (1ª palavra) | 77 s | **~19 s** |
| Velocidade da resposta | ~1,9 tok/s | **~3,5–3,9 tok/s** |
| 3ª mensagem de uma conversa | 89 s | **~10 s** |
| Achar um bug com ferramentas (3 passos) | não funcionava | **~3 min** |

Perplexidade (menor é melhor), num contexto de referência de 800+200 tokens:
8 especialistas 6,78 · `TOPK=6` 7,02 · `TOPK=6 TOPP=0.8` 7,72.

## Como usar

```bash
# chat no terminal (uma linha)
cd colibri && PILOT=1 Q36_TOPK=6 Q36_TOPP=0.8 \
  COLI_MODEL=~/Models/qwen36_i4_gs64 \
  ./c/coli chat --cap 40 --no-think --ngen 2048

# servidor compatível com a API da OpenAI (porta 8000)
#   troque 'chat' por 'serve'; não rode os dois juntos
./c/coli stop   # libera a RAM: o motor fica carregado depois de sair
```

Modelo: [`Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64`](https://huggingface.co/Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64)
(int4 gs64, ~22 GB).

Variáveis principais: `Q36_TOPK`, `Q36_TOPP`, `Q36_THINK_MAX`, `Q36_PCACHE`,
`Q36_EMBED_DISK`, `QWEN36_KEEP_THINK`. Sem nenhuma delas, a saída é a do
colibri original.

## Testes

- Suíte do colibri (`make check`) e testes Python (`python3 -m unittest`).
- Oráculo do tokenizador contra a HF `tokenizers` (427k tokens, idêntico).
- ASan + UBSan sem erros no motor e no tokenizador.
- Renderizador de chat conferido contra o `chat_template.jinja` oficial (88/88).

## Licença e créditos

Este é um fork de [colibri](https://github.com/JustVugg/colibri), licenciado sob
**Apache 2.0** (ver [`LICENSE`](./LICENSE)). Todo o crédito da base é dos autores
do colibri; as otimizações desta branch são de Matheus Gustav.
