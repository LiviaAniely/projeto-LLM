import argparse
import torch

from src.dados import criar_loaders
from src.treino import carregar_config, executar_treino

def main():
    parser = argparse.ArgumentParser(description="Treina um experimento do PROJETO_LLM")
    parser.add_argument("--config", required=True, help="arquivo YAML em configs/")
    args = parser.parse_args()

    cfg = carregar_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and cfg["otimizacoes"]["usar_amp"]:
        raise RuntimeError("Esta configuração usa fp16 e precisa de GPU CUDA (os resultados são de uma T4)")
    print("Dispositivo:", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")

    _, _, train_loader, val_loader = criar_loaders(cfg, device)
    _, estado, historico = executar_treino(cfg, train_loader, val_loader, device)
    print(f"{cfg['nome']}: {estado['global_step']} passos | val loss {historico['val_lm_loss'][-1]:.4f} | "
          f"perplexidade {historico['perplexidade'][-1]:.1f} | {historico['tempo_total_s'][-1]:.0f} s")


if __name__ == "__main__":
    main()
