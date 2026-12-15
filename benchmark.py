import argparse
import os
import pandas as pd
import torch

from src.dados import criar_loaders
from src.modelos import criar_modelo_sdpa, reconstruir_modelo
from src.treino import (benchmark_treino, carregar_config, criar_grad_scaler, criar_otimizador_adamw, fixar_seed, montar_config_checkpoint)
from llms_from_scratch.ch04 import GPTModel

def benchmark_otimizacoes(bench, device):
    cfg = carregar_config(bench["base"])
    t = cfg["treino"]
    _, _, train_loader, _ = criar_loaders(cfg, device)
    resultados = []
    for nome, (usar_amp, usar_sdpa, usar_fused, usar_compile) in bench["etapas"].items():
        fixar_seed(t["seed"])
        model = (criar_modelo_sdpa(cfg["modelo"]) if usar_sdpa else GPTModel(cfg["modelo"])).to(device)
        optimizer, _ = criar_otimizador_adamw(model, float(t["peak_lr"]), float(t["weight_decay"]), fused=usar_fused)
        scaler = criar_grad_scaler(device) if usar_amp else None
        if usar_compile:
            model = torch.compile(model)
        resultados.append(benchmark_treino(
            model, optimizer, train_loader, device, passos_medidos=bench["passos_medidos"],
            passos_aquecimento=bench["passos_aquecimento"], usar_amp=usar_amp, scaler=scaler, nome=nome))
        del model, optimizer, scaler
        torch.cuda.empty_cache()

    tabela = pd.DataFrame(resultados)
    tps, mem = tabela["tokens_por_segundo"], tabela["memoria_pico_gb"]
    tabela["ganho_vs_fp32"] = tps / tps.iloc[0]
    tabela["ganho_vs_etapa_anterior"] = tps / tps.shift(1)
    tabela["memoria_vs_fp32"] = mem / mem.iloc[0]
    return tabela, cfg["saida"]["dir_logs"]

def benchmark_modelos(bench, device):
    configs = [carregar_config(c) for c in bench["modelos"]]
    _, _, train_loader, _ = criar_loaders(configs[0], device)
    resultados = []
    for cfg in configs:
        t = cfg["treino"]
        config = montar_config_checkpoint(cfg, total_steps=len(train_loader))
        fixar_seed(t["seed"])
        model = reconstruir_modelo(config, config["tipo_modelo"]).to(device)
        optimizer, _ = criar_otimizador_adamw(model, float(t["peak_lr"]), float(t["weight_decay"]), fused=True)
        resultados.append(benchmark_treino(
            torch.compile(model), optimizer, train_loader, device,
            passos_medidos=bench["passos_medidos"], passos_aquecimento=bench["passos_aquecimento"],
            usar_amp=True, scaler=criar_grad_scaler(device), nome=cfg["nome"],
            lambda_aux=config["lambda_aux"]))
        del model, optimizer
        torch.cuda.empty_cache()

    tabela = pd.DataFrame(resultados)
    tabela["vs_vanilla"] = tabela["tokens_por_segundo"] / tabela["tokens_por_segundo"].iloc[0]
    return tabela, configs[0]["saida"]["dir_logs"]

def main():
    parser = argparse.ArgumentParser(description="Benchmark de throughput do PROJETO_LLM")
    parser.add_argument("--config", required=True, help="configs/benchmark_otimizacoes.yaml ou configs/benchmark_modelos.yaml")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("O benchmark precisa de GPU CUDA (os resultados são de uma T4)")
    bench = carregar_config(args.config)
    tabela, dir_logs = (benchmark_otimizacoes(bench, device) if "etapas" in bench
                        else benchmark_modelos(bench, device))
    tabela["gpu"] = torch.cuda.get_device_name(device)
    os.makedirs(dir_logs, exist_ok=True)
    caminho = os.path.join(dir_logs, f"{bench['nome']}.csv")
    tabela.to_csv(caminho, index=False)
    print(tabela.to_string(index=False))
    print("Salvo em:", caminho)


if __name__ == "__main__":
    main()
