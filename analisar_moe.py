import argparse
import glob
import os
import torch

from src.analise_moe import analisar_roteamento, plotar_heatmap_roteamento, plotar_utilizacao_historica
from src.avaliacao import carregar_modelo_avaliacao
from src.dados import carregar_tokenizador, localizar_corpus
from src.treino import carregar_config

def main():
    parser = argparse.ArgumentParser(description="Roteamento dos especialistas de um MoE")
    parser.add_argument("--config", required=True, help="config de um experimento MoE")
    args = parser.parse_args()

    cfg = carregar_config(args.config)
    nome = cfg["nome"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = localizar_corpus(cfg["dados"]["corpus"])
    tokenizer = carregar_tokenizador(data_dir)
    parquets = sorted(glob.glob(os.path.join(data_dir, "**", "*.parquet"), recursive=True))
    caminho_parquet = next((p for p in parquets if "val" in os.path.basename(p)), None)
    if caminho_parquet is None:
        raise FileNotFoundError(f"Parquet da validação não encontrado em {data_dir}")
    print("Parquet usado na análise:", caminho_parquet)

    dir_logs = cfg["saida"]["dir_logs"]
    dir_figuras = os.path.join(dir_logs, "figuras")
    os.makedirs(dir_figuras, exist_ok=True)
    model, checkpoint = carregar_modelo_avaliacao(
        os.path.join(cfg["saida"]["dir_checkpoints"], f"{nome}.pt"), device)
    plotar_utilizacao_historica(checkpoint["historico"], nome,
                                os.path.join(dir_figuras, f"{nome}_utilizacao.png"))
    por_categoria, por_centro, top_tokens = analisar_roteamento(
        model, caminho_parquet, tokenizer, device, cfg["modelo"]["context_length"], seed=cfg["treino"]["seed"])
    plotar_heatmap_roteamento(por_categoria, "categoria", f"{nome}: fração de cada categoria por especialista",
                              os.path.join(dir_figuras, f"{nome}_heatmap_categoria.png"))
    plotar_heatmap_roteamento(por_centro, "centro", f"{nome}: fração de cada centro por especialista",
                              os.path.join(dir_figuras, f"{nome}_heatmap_centro.png"))
    prefixo = os.path.join(dir_logs, nome)
    por_categoria.to_csv(f"{prefixo}_rotas_categoria.csv", index=False)
    por_centro.to_csv(f"{prefixo}_rotas_centro.csv", index=False)
    top_tokens.to_csv(f"{prefixo}_top_tokens.csv", index=False)
    print(top_tokens.to_string(index=False))
    print("Análise salva em:", dir_logs)

if __name__ == "__main__":
    main()
