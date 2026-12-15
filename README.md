# Atividade 1: GPT-2 do zero em português

**Aluna:** Lívia Aniely de Oliveira Almeida

Este repositório treina um GPT-2 pequeno (~11,4M parâmetros, código do livro *Build a Large Language Model (From Scratch)*) no corpus de trabalhos acadêmicos da UFCG. Ele compara quatro modelos sob o mesmo orçamento de tokens:

1. o vanilla otimizado;
2. um MoE com os mesmos parâmetros ativos por token;
3. um MoE com o mesmo total de parâmetros;
4. RMSNorm + SwiGLU.

Cada experimento roda com um comando e é descrito por completo num arquivo de `configs/`.

## Estrutura

```
README.md
requirements.txt
configs/                 # um YAML por experimento (modelo, LR, batch, seed, otimizações, dados, saídas)
src/                     # código (extraído do notebook, sem mudanças de lógica)
  dados.py               #   corpus, tokenizador, pré-tokenização, DataLoaders
  modelos.py             #   SDPA, MoE, RMSNorm + SwiGLU, escolha dos hiddens pelo orçamento
  treino.py              #   warmup + cosine, AdamW, fp16, checkpoint retomável, logs
  avaliacao.py           #   BPB, SHA-256, geração de texto
  analise_moe.py         #   roteamento por categoria de token e por centro
train.py                 # treina um experimento
benchmark.py             # tokens/s e memória (H1 e throughput dos modelos)
comparar.py              # manifesto de hashes, BPB na validação, tabela final, gerações
analisar_moe.py          # análise dos especialistas de um MoE
evaluate.py              # BPB de um checkpoint num .txt (teste final e oral)
tests.py                 # testes rápidos em CPU
run_all.sh               # todos os comandos, na ordem
logs/                    # logs da execução reportada no artigo
PROJETO_LLM_LiviaAnielydeOliveiraAlmeida.ipynb   # notebook com a explicação e as saídas da execução
```

## Instalação

Os resultados foram obtidos em um Google Colab com GPU T4 (PyTorch, CUDA). 

```bash
git clone https://github.com/LiviaAniely/projeto-LLM.git && cd projeto-LLM
pip install -r requirements.txt
pip install --no-deps llms-from-scratch   
python tests.py                         
```

## Um comando por experimento

Rode na raiz do repositório, com GPU:

```bash
python train.py --config configs/vanilla_fp32.yaml               
python benchmark.py --config configs/benchmark_otimizacoes.yaml  

# Os quatro treinos principais
python train.py --config configs/vanilla_otimizado.yaml          # Treino 1: vanilla otimizado
python train.py --config configs/moe_ativos.yaml                 # Treino 2: MoE com parâmetros ativos = vanilla
python train.py --config configs/moe_total.yaml                  # Treino 3: MoE com parâmetros totais = vanilla
python train.py --config configs/rmsnorm_swiglu.yaml             # Treino 4: RMSNorm + SwiGLU

# Ablações
python train.py --config configs/vanilla_seed124.yaml            # ruído entre seeds
python train.py --config configs/moe_ativos_sem_aux.yaml         # MoE sem perda auxiliar (λ = 0)

# Comparação e análises (depois dos treinos)
python benchmark.py --config configs/benchmark_modelos.yaml      # tokens/s dos 4 modelos na mesma sessão
python comparar.py --config configs/comparacao.yaml              # hashes, BPB na validação, tabela final, gerações
python analisar_moe.py --config configs/moe_ativos.yaml          # roteamento dos especialistas
python analisar_moe.py --config configs/moe_total.yaml
python analisar_moe.py --config configs/moe_ativos_sem_aux.yaml
```

| Experimento | Comando | Config | Saídas |
|---|---|---|---|
| Vanilla do livro em fp32 (linha de base) | `python train.py --config configs/vanilla_fp32.yaml` | `vanilla_fp32.yaml` | `checkpoints/vanilla_fp32.pt`, `logs/vanilla_fp32_log.csv` |
| H1: ganho de cada otimização | `python benchmark.py --config configs/benchmark_otimizacoes.yaml` | `benchmark_otimizacoes.yaml` | `logs/benchmark_otimizacoes.csv` |
| Treino 1: vanilla otimizado | `python train.py --config configs/vanilla_otimizado.yaml` | `vanilla_otimizado.yaml` | `checkpoints/vanilla_otimizado.pt`, `logs/vanilla_otimizado_log.csv` |
| Treino 2: MoE, ativos equivalentes | `python train.py --config configs/moe_ativos.yaml` | `moe_ativos.yaml` | `.pt`, `_log.csv`, `_moe_stats.json` |
| Treino 3: MoE, total equivalente | `python train.py --config configs/moe_total.yaml` | `moe_total.yaml` | `.pt`, `_log.csv`, `_moe_stats.json` |
| Treino 4: RMSNorm + SwiGLU | `python train.py --config configs/rmsnorm_swiglu.yaml` | `rmsnorm_swiglu.yaml` | `.pt`, `_log.csv` |
| Ablação: ruído de seed | `python train.py --config configs/vanilla_seed124.yaml` | `vanilla_seed124.yaml` | `.pt`, `_log.csv` |
| Ablação: MoE sem perda auxiliar | `python train.py --config configs/moe_ativos_sem_aux.yaml` | `moe_ativos_sem_aux.yaml` | `.pt`, `_log.csv`, `_moe_stats.json` |
| Throughput dos 4 modelos (mesma sessão) | `python benchmark.py --config configs/benchmark_modelos.yaml` | `benchmark_modelos.yaml` | `logs/benchmark_modelos.csv` |
| Comparação final (hashes, BPB, gerações) | `python comparar.py --config configs/comparacao.yaml` | `comparacao.yaml` | `logs/hashes_checkpoints.csv`, `bpb_validacao.csv`, `comparacao_final.csv`, `geracoes_finais.csv` |
| Análise dos especialistas | `python analisar_moe.py --config configs/moe_ativos.yaml` (idem `moe_total`, `moe_ativos_sem_aux`) | config do MoE | `logs/<nome>_rotas_categoria.csv`, `_rotas_centro.csv`, `_top_tokens.csv`, `logs/figuras/` |

`bash run_all.sh` roda tudo na ordem acima. Se um checkpoint completo já existir, ele não é retreinado nem sobrescrito: o comando só regrava os logs a partir dele.

Cada `train.py` também grava `logs/<nome>_config.json`, com a config usada e as versões de Python, PyTorch, CUDA e tokenizers, além da GPU.

**Hiperparâmetros comuns** (estão em todas as configs):

| Grupo | Valores |
|---|---|
| Treino | 1 época (1.675 passos), batch 64, contexto 256, seed 123 |
| Taxa de aprendizado | AdamW com weight decay 0,1 só nas matrizes; warmup linear de 3e-5 a 1e-3 em 20% dos passos; cosine decay até 1e-6 |
| Estabilidade | clipping 1,0 depois do warmup |
| Otimizações (exceto fp32) | fp16 + GradScaler, SDPA, AdamW fused, `torch.compile` |
| MoE | 8 especialistas, top-2, λ_aux = 0,01; hidden 512 (ativos) e 128 (total) |
| SwiGLU | hidden 688 |

Os hiddens são escolhidos pelo orçamento de parâmetros. O `train.py` confere se o valor da config é o que o orçamento indica.

## Avaliação de um checkpoint

```bash
python evaluate.py --checkpoint checkpoints/vanilla_otimizado.pt --texto corpus/val.txt
python evaluate.py --checkpoint checkpoints/moe_ativos.pt --texto test.txt
sha256sum checkpoints/*.pt  
```

O `evaluate.py` reconstrói o modelo a partir da config gravada no checkpoint. Ele imprime o tipo do modelo, o SHA-256 do arquivo e o BPB, com bytes UTF-8 contados pelo vocabulário do BPE.

## Checkpoints e hashes

Os checkpoints estão nesta **[pasta do Google Drive](https://drive.google.com/drive/folders/16golAmKHwaKGsC-4bhpb5fXuVe3W9rlu?usp=sharing)**, na subpasta `peak_lr_0.001/`, junto com cópias dos logs. Para baixar e colocar os `.pt` em `checkpoints/`:

```bash
gdown --folder "https://drive.google.com/drive/folders/16golAmKHwaKGsC-4bhpb5fXuVe3W9rlu" -O drive_checkpoints
mkdir -p checkpoints && find drive_checkpoints -name "*.pt" -exec mv {} checkpoints/ \;
sha256sum checkpoints/*.pt
```

SHA-256 dos checkpoints finais (de `logs/hashes_checkpoints.csv`):

| Checkpoint | SHA-256 |
|---|---|
| `vanilla_otimizado.pt` | `a73b5137aa408ada6c76ca8ee9fad2b4d4988626724eef9a02ef358b63cedc4f` |
| `moe_ativos.pt` (melhor modelo) | `5ee90820295c77fdd73032dbf876dee3884fb2b9c41b1262960494f60bebbbf2` |
| `moe_total.pt` | `4b0d1ae72fe655759fa4fb99e85d702198252b6b6871647b4a8aabf1d58dd706` |
| `rmsnorm_swiglu.pt` | `5e6e9c3eba0a98bc4e33497554ce358f40fd7dacb8ff44aaafcdacd225c43377` |
| `vanilla_seed124.pt` | `d636dc4fae25b3867cfab63f4417a98da145a3bad03f52c9f5c0f306c437e7e4` |
| `moe_ativos_sem_aux.pt` | `cc3ad413a9e9451f9596efd23632f7bfc79879dd10737a77c096228bddee3670` |

## Resultados (T4, 1 época, 27,4M tokens)

Todos os números vêm de `logs/comparacao_final.csv`, `logs/benchmark_otimizacoes.csv` e `logs/benchmark_modelos.csv`.

**H1: otimizações** (200 passos, `benchmark_otimizacoes.csv`):

| Etapa | tokens/s | Memória de pico | Ganho sobre a etapa anterior |
|---|---|---|---|
| fp32 | 46,3k | 6,76 GB | — |
| + fp16/GradScaler | 83,6k | 5,29 GB | ×1,81 |
| + SDPA | 98,0k | 4,79 GB | ×1,17 |
| + AdamW fused | 100,3k | 4,79 GB | ×1,02 |
| + torch.compile | 187,9k | 3,94 GB | ×1,87 |

No total, o ganho é ×4,06 e a memória cai 42%.

**Comparação na validação** (`comparacao_final.csv`; o throughput vem de `benchmark_modelos.csv`):

| Modelo | Parâmetros totais / ativos | Val loss | PPL | BPB | tokens/s | vs vanilla |
|---|---|---|---|---|---|---|
| vanilla_otimizado | 11,41M / 11,41M | 4,666 | 106,3 | 1,3449 | 187,2k | ×1,00 |
| moe_ativos | 17,73M / 11,42M | 4,548 | 94,5 | 1,3108 | 125,3k | ×0,67 |
| moe_total | 11,43M / 9,85M | 4,733 | 113,6 | 1,3641 | 134,5k | ×0,72 |
| rmsnorm_swiglu | 11,42M / 11,42M | 4,627 | 102,2 | 1,3335 | 186,8k | ×1,00 |
| vanilla_seed124 (ablação) | 11,41M | 4,653 | 104,9 | 1,3409 | — | — |
| moe_ativos_sem_aux (ablação) | 17,73M / 11,42M | 4,563 | 95,9 | 1,3151 | — | — |

O vanilla em fp32 chega a val loss 4,650 (`vanilla_fp32_log.csv`). A diferença entre as seeds 123 e 124 é de 0,014 nats e serve de referência de ruído.

**BPB no teste:** [a preencher em até 48 h após a liberação do teste, com `evaluate.py`].

## O que foi verificado

Os scripts foram testados no [Colab](https://colab.research.google.com/drive/1UA6h9eQiSiHcKK3-0aVkwo7ehB6vmm-L?usp=sharing), a partir de um clone deste repositório e com os checkpoints baixados do link acima:

| Comando | Resultado | Referência |
|---|---|---|
| `python tests.py` | 3 testes OK (SDPA igual à atenção do livro e causal; MoE; RMSNorm + SwiGLU com 11.422.976 parâmetros) | contagens da Tabela 1 do artigo |
| `python evaluate.py --checkpoint checkpoints/vanilla_otimizado.pt --texto corpus/val.txt` | SHA-256 `a73b5137…`, BPB 1,3449 | `logs/bpb_validacao.csv`: 1,3449 |
| `python evaluate.py --checkpoint checkpoints/moe_ativos.pt --texto corpus/val.txt` | SHA-256 `5ee90820…`, BPB 1,3108 | `logs/bpb_validacao.csv`: 1,3108 |
| `python train.py --config configs/vanilla_otimizado.yaml` (com o checkpoint completo em `checkpoints/`) | 1.675 passos, warmup 335; reconhece o checkpoint completo e não o sobrescreve; val loss 4,6665 | `logs/vanilla_otimizado_log.csv` |

## Logs

| Arquivo | Conteúdo |
|---|---|
| `<nome>_log.csv` | uma linha a cada ~167 passos: passo, tokens vistos, loss de treino e de validação (LM, auxiliar e total), perplexidade, LR, tokens/s, memória de pico, tempo acumulado |
| `<nome>_moe_stats.json` | fração de seleção de cada especialista por camada e entropia do roteamento, a cada avaliação |
| `<nome>_config.json` | config usada e versões das bibliotecas. Só é gerado quando se roda o `train.py` |
| `benchmark_*.csv` | tokens/s, memória e loss média nos passos medidos |
| `comparacao_final.csv`, `bpb_validacao.csv`, `hashes_checkpoints.csv`, `geracoes_finais.csv` | tabela final, BPB, manifesto SHA-256 e gerações com os três prompts fixos |
| `<nome>_rotas_categoria.csv`, `_rotas_centro.csv`, `_top_tokens.csv` | roteamento dos especialistas por categoria de token, por centro e tokens característicos (lift) |
