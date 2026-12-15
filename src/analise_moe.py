import math
import re
from collections import Counter
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import TwoSlopeNorm

from .modelos import modulos_moe

PALAVRAS_FUNCIONAIS = set("""
a o as os um uma uns umas de da do das dos em na no nas nos num numa ao aos à às
por pela pelo pelas pelos para com sem sob sobre entre até desde após contra
e ou mas nem que se como quando porque pois porém embora já também não mais muito
eu tu ele ela nós eles elas você vocês me te lhe vos lhes seu sua seus suas
este esta estes estas esse essa esses essas aquele aquela aqueles aquelas isto isso aquilo
qual quais cujo cuja onde quem é são foi ser ter há
""".split())

PADRAO_CITACAO = re.compile(r"\([^()]*?[A-ZÀ-Ý]{2,}[^()]*?,\s*\d{4}[a-z]?[^()]*\)")

def categoria_token(texto_token, em_citacao, inicio_de_palavra):
    t = texto_token.strip()
    if em_citacao:
        return "citação"
    if not t:
        return "espaço"
    if any(c.isdigit() for c in t) and all(c.isdigit() or c in ".," for c in t):
        return "número"
    if not any(c.isalnum() for c in t):
        return "pontuação"
    if inicio_de_palavra and t.lower() in PALAVRAS_FUNCIONAIS:
        return "funcional"
    return "conteúdo"


@torch.no_grad()
def analisar_roteamento(model, caminho_parquet, tokenizer, device, context_length,
                        seed=123, docs_por_centro=50, top_tokens=15):
    dados = pd.read_parquet(caminho_parquet)
    coluna_centro = next((c for c in ["sigla_centro", "centro"] if c in dados.columns), None)
    coluna_texto = next((c for c in ["introducao", "texto", "text", "content"] if c in dados.columns), None)
    if coluna_centro is None or coluna_texto is None:
        raise ValueError(f"Ajuste os nomes das colunas. Disponíveis: {list(dados.columns)}")
    dados = dados.dropna(subset=[coluna_centro, coluna_texto])

    amostra = dados.sample(frac=1, random_state=seed).groupby(coluna_centro).head(docs_por_centro)

    model.eval()
    mods = modulos_moe(model)
    por_categoria, por_centro = Counter(), Counter()
    tokens_especialista = [[Counter() for _ in range(m.num_experts)] for m in mods]
    for texto, centro in zip(amostra[coluna_texto].astype(str), amostra[coluna_centro].astype(str)):
        codificacao = tokenizer.tok.encode(texto)
        ids = codificacao.ids[:context_length]
        if not ids:
            continue
        citacoes = [m.span() for m in PADRAO_CITACAO.finditer(texto)]
        categorias = []
        for pos, (token_id, (inicio, _)) in enumerate(zip(ids, codificacao.offsets)):
            texto_token = tokenizer.decode([token_id])
            em_citacao = any(a <= inicio < b for a, b in citacoes)
            categorias.append(categoria_token(texto_token, em_citacao, pos == 0 or texto_token[:1].isspace()))
        model(torch.tensor([ids], device=device))
        for camada, moe in enumerate(mods):
            rotas = moe.last_topk_indices[0].tolist() 
            for token_id, categoria, escolhidos in zip(ids, categorias, rotas):
                for especialista in escolhidos:
                    por_categoria[(camada, categoria, especialista)] += 1
                    por_centro[(camada, centro, especialista)] += 1
                    tokens_especialista[camada][especialista][token_id] += 1

    def para_tabela(contagens, grupo):
        tabela = pd.DataFrame([{"camada": c, grupo: g, "especialista": e, "selecoes": n}
                               for (c, g, e), n in contagens.items()])
        tabela["fracao"] = tabela["selecoes"] / tabela.groupby(["camada", grupo])["selecoes"].transform("sum")
        return tabela

    def tokens_caracteristicos(por_especialista, minimo=20):
        total_token = Counter()
        for contagem in por_especialista:
            total_token.update(contagem)
        n_total = sum(total_token.values())
        resultado = []
        for e, contagem in enumerate(por_especialista):
            n_e = max(1, sum(contagem.values()))
            lifts = sorted(((contagem[t] / n_e) / (total_token[t] / n_total), t)
                           for t in contagem if total_token[t] >= minimo)
            resultado.append((e, lifts[::-1][:top_tokens]))
        return resultado

    top = pd.DataFrame([
        {"camada": c, "especialista": e,
         "tokens_caracteristicos": " | ".join(f"{tokenizer.decode([t])!r} ({lift:.1f}x)" for lift, t in lifts),
         "tokens_mais_frequentes": " | ".join(
             repr(tokenizer.decode([t])) for t, _ in por_especialista[e].most_common(top_tokens))}
        for c, por_especialista in enumerate(tokens_especialista)
        for e, lifts in tokens_caracteristicos(por_especialista)])
    return para_tabela(por_categoria, "categoria"), para_tabela(por_centro, "centro"), top


def plotar_utilizacao_historica(historico, nome, caminho_figura):
    usos = historico.get("moe_utilizacao", []) if historico else []
    if not usos:
        print(f"Sem estatísticas MoE para {nome}.")
        return
    dados = np.asarray(usos)
    fig, axes = plt.subplots(dados.shape[1], 1, figsize=(9, 3 * dados.shape[1]), squeeze=False)
    for camada in range(dados.shape[1]):
        axes[camada, 0].plot(historico["step"], dados[:, camada, :])
        axes[camada, 0].axhline(1 / dados.shape[2], color="gray", linestyle="--")
        axes[camada, 0].set(title=f"{nome} — camada {camada}", xlabel="passo", ylabel="fração de seleção")
    plt.tight_layout()
    fig.savefig(caminho_figura, dpi=120)
    plt.close(fig)
    entropia_max = math.log(dados.shape[2])
    for camada, entropia in enumerate(historico["moe_entropia"][-1]):
        print(f"{nome} camada {camada}: entropia final {entropia:.3f} "
              f"(uniforme = {entropia_max:.3f}; colapso → 0)")


def plotar_heatmap_roteamento(tabela, grupo, titulo, caminho_figura):
    n_especialistas = tabela["especialista"].nunique()
    norma = TwoSlopeNorm(vmin=0, vcenter=1, vmax=max(2.0, float(tabela["fracao"].max() * n_especialistas)))
    camadas = sorted(tabela["camada"].unique())
    altura = max(3, 0.35 * tabela[grupo].nunique() + 1.5)
    fig, axes = plt.subplots(1, len(camadas), figsize=(4.5 * len(camadas), altura), squeeze=False)
    for ax, camada in zip(axes[0], camadas):
        matriz = tabela[tabela["camada"] == camada].pivot(
            index=grupo, columns="especialista", values="fracao").fillna(0)
        imagem = ax.imshow(matriz.values * n_especialistas, aspect="auto", cmap="RdBu_r", norm=norma)
        ax.set_xticks(range(len(matriz.columns)), matriz.columns)
        ax.set_yticks(range(len(matriz.index)), matriz.index)
        ax.set(xlabel="especialista", title=f"camada {camada}")
    fig.colorbar(imagem, ax=axes[0].tolist(), label="fração / uso uniforme")
    fig.suptitle(titulo)
    fig.savefig(caminho_figura, dpi=120, bbox_inches="tight")
    plt.close(fig)
