import argparse
import os
import pandas as pd
import torch

from src.avaliacao import (PROMPTS_FIXOS, avaliar_arquivo_checkpoint, carregar_modelo_avaliacao, checkpoint_completo, gerar_texto, sha256_arquivo)
from src.dados import carregar_tokenizador, localizar_corpus
from src.treino import carregar_config

def caminho_checkpoint(cfg):
    return os.path.join(cfg["saida"]["dir_checkpoints"], f"{cfg['nome']}.pt")

def linha_comparacao(nome, historico, parametros_totais, parametros_ativos, val_bpb=None):
    if not historico or not historico.get("val_lm_loss"):
        return None
    return {
        "modelo": nome, "val_loss": historico["val_lm_loss"][-1],
        "val_perplexidade": historico["perplexidade"][-1],
        "val_bpb": val_bpb, "val_aux_loss": historico.get("val_aux_loss", [0])[-1],
        "parametros_totais": parametros_totais, "parametros_ativos_token": parametros_ativos,
        "tokens_s_treino": historico["tokens_por_segundo"][-1],
        "memoria_pico_gb": max(historico["memoria_pico_gb"]),
        "tempo_total_s": historico["tempo_total_s"][-1],
    }

def carregar_resultados_checkpoints(caminhos, resultados_bpb, caminho_benchmark):
    linhas = []
    for nome, caminho in caminhos.items():
        if not os.path.exists(caminho):
            continue
        checkpoint = torch.load(caminho, map_location="cpu", weights_only=False)
        total = sum(t.numel() for t in checkpoint["model"].values())
        orcamento = checkpoint.get("extras", {}).get("orcamento", {})
        ativos = orcamento.get("ativos_por_token", total)
        linha = linha_comparacao(nome, checkpoint["historico"], total, ativos, resultados_bpb.get(nome))
        if linha is not None:
            realizado = checkpoint.get("estado", {}).get("global_step")
            esperado = checkpoint.get("config", {}).get("total_steps")
            linha["passos"] = realizado
            linha["completo"] = esperado is not None and realizado == esperado
            linhas.append(linha)
    tabela = pd.DataFrame(linhas)
    if len(tabela) and os.path.exists(caminho_benchmark):
        bench = pd.read_csv(caminho_benchmark)
        bench = bench[["modelo", "tokens_por_segundo", "memoria_pico_gb"]].rename(columns={
            "tokens_por_segundo": "tokens_s_bench", "memoria_pico_gb": "memoria_pico_gb_bench"})
        tabela = tabela.merge(bench, on="modelo", how="left")
    return tabela

def tabela_hashes(caminhos, somente_completos=True):
    linhas = []
    for nome, caminho in caminhos.items():
        if os.path.exists(caminho) and (not somente_completos or checkpoint_completo(caminho)):
            linhas.append({"modelo": nome, "arquivo": caminho, "sha256": sha256_arquivo(caminho)})
    return pd.DataFrame(linhas)

def main():
    parser = argparse.ArgumentParser(description="Comparação final do PROJETO_LLM")
    parser.add_argument("--config", required=True, help="configs/comparacao.yaml")
    args = parser.parse_args()

    comp = carregar_config(args.config)
    principais = {cfg["nome"]: cfg for cfg in map(carregar_config, comp["principais"])}
    ablacoes = {cfg["nome"]: cfg for cfg in map(carregar_config, comp["ablacoes"])}
    cfg_ref = next(iter(principais.values()))
    dir_logs = cfg_ref["saida"]["dir_logs"]
    caminhos_principais = {nome: caminho_checkpoint(cfg) for nome, cfg in principais.items()}
    caminhos = {**caminhos_principais, **{nome: caminho_checkpoint(cfg) for nome, cfg in ablacoes.items()}}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = localizar_corpus(cfg_ref["dados"]["corpus"])
    tokenizer = carregar_tokenizador(data_dir)

    if len(tabela_hashes(caminhos_principais)) != len(caminhos_principais):
        raise RuntimeError("Os quatro checkpoints principais precisam estar completos antes do manifesto final")
    hashes = tabela_hashes(caminhos)
    caminho_manifesto = os.path.join(dir_logs, "hashes_checkpoints.csv")
    if os.path.exists(caminho_manifesto):
        manifesto = pd.read_csv(caminho_manifesto)
        conferencia = manifesto.merge(hashes, on="modelo", how="inner", suffixes=("_registrado", "_atual"))
        divergentes = conferencia[conferencia["sha256_registrado"] != conferencia["sha256_atual"]]
        if len(divergentes):
            raise RuntimeError(f"Checkpoints diferentes do manifesto: {list(divergentes['modelo'])}")
        novos = hashes[~hashes["modelo"].isin(manifesto["modelo"])]
        print("Hashes do manifesto conferidos; acrescentados:", list(novos["modelo"]))
        hashes = pd.concat([manifesto, novos], ignore_index=True)
    hashes.to_csv(caminho_manifesto, index=False)
    print(hashes.to_string(index=False))

    resultados_bpb = {}
    for nome, caminho in caminhos.items():
        if os.path.exists(caminho):
            resultados_bpb[nome], _ = avaliar_arquivo_checkpoint(caminho, comp["texto_validacao"], tokenizer, device)
            print(nome, "BPB validação:", resultados_bpb[nome])
    pd.DataFrame({"modelo": list(resultados_bpb), "val_bpb": list(resultados_bpb.values())}
                 ).to_csv(os.path.join(dir_logs, "bpb_validacao.csv"), index=False)

    tabela = carregar_resultados_checkpoints(
        caminhos, resultados_bpb, os.path.join(dir_logs, "benchmark_modelos.csv"))
    tabela.to_csv(os.path.join(dir_logs, "comparacao_final.csv"), index=False)
    print(tabela.to_string(index=False))

    g = comp["geracao"]
    linhas = []
    for nome, caminho in caminhos_principais.items():
        model, checkpoint = carregar_modelo_avaliacao(caminho, device)
        for prompt in PROMPTS_FIXOS:
            texto = gerar_texto(model, tokenizer, prompt, device, checkpoint["config"]["context_length"],
                                max_new_tokens=g["max_new_tokens"], temperature=g["temperature"],
                                top_k=g["top_k"], top_p=g["top_p"], seed=g["seed"])
            linhas.append({"modelo": nome, "prompt": prompt, "texto": texto})
        del model
    pd.DataFrame(linhas).to_csv(os.path.join(dir_logs, "geracoes_finais.csv"), index=False)
    print("Comparação salva em:", dir_logs)

if __name__ == "__main__":
    main()
