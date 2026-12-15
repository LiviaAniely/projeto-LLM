import json
import math
import os
import platform
import random
import time
import numpy as np
import pandas as pd
import torch
import yaml

from .modelos import (TIPOS_MOE, calcular_orcamento_moe, extrair_saida_modelo, modelo_sem_compile, modulos_moe, reconstruir_modelo, selecionar_hidden_moe, selecionar_hidden_swiglu)

def carregar_config(caminho):
    with open(caminho, encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)

def montar_config_checkpoint(cfg, total_steps):
    t, o = cfg["treino"], cfg["otimizacoes"]
    config = {
        **cfg["modelo"], "seed": t["seed"], "total_steps": total_steps,
        "warmup_steps": max(1, int(float(t["warmup_fraction"]) * total_steps)),
        "lambda_aux": float(t["lambda_aux"]), "usar_amp": o["usar_amp"], "fused": o["fused"],
        "usar_compile": o["usar_compile"], "tipo_modelo": cfg["tipo_modelo"],
    }
    if t.get("seed_inicializacao", t["seed"]) != t["seed"]:
        config["seed_inicializacao"] = t["seed_inicializacao"]
    moe = cfg.get("moe")
    if cfg["tipo_modelo"] in TIPOS_MOE:
        hidden, _ = selecionar_hidden_moe(cfg["modelo"], moe["pareamento"], moe["num_experts"], moe["top_k"])
        if hidden != moe["hidden_dim"]:
            raise ValueError(f"hidden_dim {moe['hidden_dim']} difere do pareamento '{moe['pareamento']}' ({hidden})")
        config.update({"hidden_dim": moe["hidden_dim"], "num_experts": moe["num_experts"], "top_k": moe["top_k"],
                       "orcamento": calcular_orcamento_moe(cfg["modelo"], moe["hidden_dim"],
                                                           moe["num_experts"], moe["top_k"])})
    if cfg["tipo_modelo"] == "rmsnorm_swiglu":
        hidden, orcamento = selecionar_hidden_swiglu(cfg["modelo"])
        if hidden != cfg["swiglu"]["hidden_dim"]:
            raise ValueError(f"hidden_dim {cfg['swiglu']['hidden_dim']} difere do pareamento ({hidden})")
        config.update({"hidden_dim": hidden, "orcamento": orcamento})
    return config

def registrar_ambiente(cfg, config, caminho, device):
    import tokenizers
    ambiente = {
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "tokenizers": tokenizers.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    with open(caminho, "w", encoding="utf-8") as arquivo:
        json.dump({"yaml": cfg, "config_checkpoint": config, "ambiente": ambiente},
                  arquivo, ensure_ascii=False, indent=2)

def fixar_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def calcular_lr(global_step, total_steps, warmup_steps, initial_lr, peak_lr, min_lr):
    if warmup_steps > 0 and global_step < warmup_steps:
        lr_increment = (peak_lr - initial_lr) / warmup_steps
        return initial_lr + global_step * lr_increment
    progress = (global_step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

def criar_otimizador_adamw(model, lr, weight_decay, fused=False):
    com_decay, sem_decay = [], []
    nomes_com_decay, nomes_sem_decay = [], []
    for nome, parametro in model.named_parameters():
        if not parametro.requires_grad:
            continue
        if parametro.ndim >= 2:
            com_decay.append(parametro)
            nomes_com_decay.append(nome)
        else:
            sem_decay.append(parametro)
            nomes_sem_decay.append(nome)

    ids = [id(p) for p in com_decay + sem_decay]
    assert len(ids) == len(set(ids)), "Há parâmetros repetidos nos grupos do AdamW"
    assert len(ids) == sum(p.requires_grad for p in model.parameters()), "Algum parâmetro ficou fora do AdamW"

    optimizer = torch.optim.AdamW(
        [{"params": com_decay, "weight_decay": weight_decay},
         {"params": sem_decay, "weight_decay": 0.0}],
        lr=lr, fused=fused)
    resumo = {
        "nomes_com_decay": nomes_com_decay, "nomes_sem_decay": nomes_sem_decay,
        "n_params_com_decay": sum(p.numel() for p in com_decay),
        "n_params_sem_decay": sum(p.numel() for p in sem_decay),
    }
    return optimizer, resumo

def criar_grad_scaler(device):
    if device.type != "cuda":
        raise RuntimeError("GradScaler fp16 requer CUDA")
    try:
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler()

def salvar_checkpoint(caminho, model, optimizer, scaler, estado, historico, config, tipo_modelo, extras):
    pasta = os.path.dirname(str(caminho))
    if pasta:
        os.makedirs(pasta, exist_ok=True)
    if os.path.exists(caminho):
        existente = torch.load(caminho, map_location="cpu", weights_only=False)
        passos_existentes = existente.get("estado", {}).get("global_step")
        total_existente = existente.get("config", {}).get("total_steps")
        if total_existente is not None and passos_existentes == total_existente:
            print("Checkpoint completo já existe e não será sobrescrito:", caminho)
            return False
    checkpoint = {
        "model": modelo_sem_compile(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "estado": dict(estado), "historico": historico,
        "config": dict(config), "tipo_modelo": tipo_modelo,
        "extras": dict(extras),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporario = f"{caminho}.tmp"
    torch.save(checkpoint, temporario)
    os.replace(temporario, caminho)
    return True

def carregar_checkpoint(caminho, model, optimizer, scaler, device):
    checkpoint = torch.load(caminho, map_location=device, weights_only=False)
    modelo_sem_compile(model).load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state_all") is not None:
        torch.cuda.set_rng_state_all([estado.cpu() for estado in checkpoint["cuda_rng_state_all"]])
    return (checkpoint["estado"], checkpoint["historico"], checkpoint["config"],
            checkpoint["tipo_modelo"], checkpoint.get("extras", {}))

def salvar_logs_experimento(historico, dir_logs, nome):
    os.makedirs(dir_logs, exist_ok=True)
    escalares = {k: v for k, v in historico.items() if k not in {"moe_utilizacao", "moe_entropia"}}
    pd.DataFrame(escalares).to_csv(os.path.join(dir_logs, f"{nome}_log.csv"), index=False)
    stats = {k: historico[k] for k in ("moe_utilizacao", "moe_entropia") if k in historico}
    if stats:
        with open(os.path.join(dir_logs, f"{nome}_moe_stats.json"), "w") as arquivo:
            json.dump(stats, arquivo)

@torch.no_grad()
def avaliar_modelo(model, loader, device, max_lotes=10, lambda_aux=0.01, usar_amp=True):
    estava_treinando = model.training
    model.eval()
    lm_losses, aux_losses = [], []
    mods = modulos_moe(model)  # nos modelos MoE, conta quantas vezes cada especialista foi escolhido
    route_counts = [torch.zeros(m.num_experts, dtype=torch.long) for m in mods]
    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=usar_amp and device.type == "cuda"):
            logits, aux_loss = extrair_saida_modelo(model(xb))
            lm_loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), yb.flatten())
        lm_losses.append(lm_loss.float().item())
        aux_losses.append(aux_loss.float().item())
        for camada, moe in enumerate(mods):
            route_counts[camada] += torch.bincount(
                moe.last_topk_indices.reshape(-1).cpu(), minlength=moe.num_experts)
    model.train(estava_treinando)
    if not lm_losses:
        raise ValueError("O DataLoader de avaliação não produziu lotes")
    lm = float(np.mean(lm_losses))
    aux = float(np.mean(aux_losses))
    resultado = {"lm_loss": lm, "aux_loss": aux, "total_loss": lm + lambda_aux * aux}
    if route_counts:
        proporcoes = [c.float() / c.sum().clamp_min(1) for c in route_counts]
        resultado["moe_utilizacao"] = [p.tolist() for p in proporcoes]
        resultado["moe_entropia"] = [float(-(p * p.clamp_min(1e-12).log()).sum()) for p in proporcoes]
    return resultado

def treinar_modelo(
    model, optimizer, scaler, train_loader, val_loader, device,
    total_steps, warmup_steps, initial_lr, peak_lr, min_lr, grad_clip_norm, lambda_aux=0.01,
    eval_freq=None, eval_iter=10, checkpoint_freq=None, checkpoint_path=None,
    tipo_modelo="modelo", config=None, extras=None, estado=None, historico=None,
    max_steps=None, seed=123, usar_amp=True,
):
    if estado is None:
        estado = {"global_step": 0, "lote_na_epoca": 0, "tokens_vistos": 0}
    if historico is None:
        historico = {chave: [] for chave in [
            "step", "tokens_vistos", "train_lm_loss", "train_aux_loss",
            "train_total_loss", "val_lm_loss", "val_aux_loss",
            "val_total_loss", "perplexidade", "learning_rate",
            "tokens_por_segundo", "memoria_pico_gb", "tempo_total_s"]}
    config = dict(config or {})
    extras = dict(extras or {})
    eval_freq = eval_freq or max(1, total_steps // 10)
    amp_ativo = usar_amp and device.type == "cuda"

    if amp_ativo and scaler is None:
        raise ValueError("GradScaler obrigatório quando fp16 está ativo")
    if getattr(train_loader, "generator", None) is not None:
        train_loader.generator.manual_seed(seed)

    iterator = iter(train_loader)
    for _ in range(estado["lote_na_epoca"]):
        next(iterator)
    tempo_anterior = float(estado.get("tempo_total_s", 0.0))
    inicio = time.perf_counter()
    passos_execucao = 0
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    while estado["global_step"] < total_steps:
        if max_steps is not None and passos_execucao >= max_steps:
            break
        try:
            xb, yb = next(iterator)
        except StopIteration:
            break
        step = estado["global_step"]
        lr = calcular_lr(step, total_steps, warmup_steps, initial_lr, peak_lr, min_lr)
        for grupo in optimizer.param_groups:
            grupo["lr"] = lr
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_ativo):
            logits, aux_loss = extrair_saida_modelo(model(xb))
            lm_loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), yb.flatten())
            total_loss = lm_loss + lambda_aux * aux_loss
        if amp_ativo:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
        else:
            total_loss.backward()
        if step >= warmup_steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        if amp_ativo:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        estado["global_step"] += 1
        estado["lote_na_epoca"] += 1
        estado["tokens_vistos"] += xb.numel()
        passos_execucao += 1

        avaliar = (step == 0 or estado["global_step"] % eval_freq == 0
                   or estado["global_step"] == total_steps)
        if avaliar:
            if device.type == "cuda":
                torch.cuda.synchronize()
            train_m = avaliar_modelo(model, train_loader, device, eval_iter, lambda_aux, usar_amp)
            val_m = avaliar_modelo(model, val_loader, device, None, lambda_aux, usar_amp)  # validação inteira
            tempo = tempo_anterior + (time.perf_counter() - inicio)
            estado["tempo_total_s"] = tempo
            memoria = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
            valores = {
                "step": estado["global_step"], "tokens_vistos": estado["tokens_vistos"],
                "train_lm_loss": train_m["lm_loss"], "train_aux_loss": train_m["aux_loss"],
                "train_total_loss": train_m["total_loss"], "val_lm_loss": val_m["lm_loss"],
                "val_aux_loss": val_m["aux_loss"], "val_total_loss": val_m["total_loss"],
                "perplexidade": math.exp(val_m["lm_loss"]) if val_m["lm_loss"] < 20 else float("inf"),
                "learning_rate": lr, "tokens_por_segundo": estado["tokens_vistos"] / max(tempo, 1e-9),
                "memoria_pico_gb": memoria, "tempo_total_s": tempo}
            for chave, valor in valores.items():
                historico[chave].append(valor)
            if "moe_utilizacao" in val_m:
                historico.setdefault("moe_utilizacao", []).append(val_m["moe_utilizacao"])
                historico.setdefault("moe_entropia", []).append(val_m["moe_entropia"])
            print(f"{tipo_modelo} | {estado['global_step']}/{total_steps} | "
                  f"val {val_m['lm_loss']:.4f} | {valores['tokens_por_segundo']:,.0f} tok/s", flush=True)
        if checkpoint_freq and checkpoint_path and estado["global_step"] % checkpoint_freq == 0:
            estado["tempo_total_s"] = tempo_anterior + (time.perf_counter() - inicio)
            salvar_checkpoint(checkpoint_path, model, optimizer, scaler, estado, historico,
                              config, tipo_modelo, extras)
    return estado, historico

def executar_treino(cfg, train_loader, val_loader, device):
    t = cfg["treino"]
    if t["epocas"] != 1:
        raise ValueError("O loop treina uma única época (total_steps = lotes do treino)")
    total_steps = len(train_loader)
    config = montar_config_checkpoint(cfg, total_steps)
    caminho = os.path.join(cfg["saida"]["dir_checkpoints"], f"{cfg['nome']}.pt")
    dir_logs = cfg["saida"]["dir_logs"]
    os.makedirs(dir_logs, exist_ok=True)
    registrar_ambiente(cfg, config, os.path.join(dir_logs, f"{cfg['nome']}_config.json"), device)
    print(f"{cfg['nome']}: {total_steps:,} passos, warmup {config['warmup_steps']:,} -> {caminho}")

    fixar_seed(t.get("seed_inicializacao", t["seed"]))
    model_base = reconstruir_modelo(config, config["tipo_modelo"]).to(device)
    optimizer, _ = criar_otimizador_adamw(model_base, float(t["peak_lr"]), float(t["weight_decay"]),
                                          fused=config["fused"])
    scaler = criar_grad_scaler(device) if config["usar_amp"] else None
    estado = historico = None
    if os.path.exists(caminho):
        estado, historico, config_salva, tipo_ck, _ = carregar_checkpoint(
            caminho, model_base, optimizer, scaler, device)
        if tipo_ck != config["tipo_modelo"] or config_salva.get("hidden_dim") != config.get("hidden_dim"):
            raise ValueError(f"Checkpoint incompatível com a configuração: {caminho}")
        print(f"Retomando de {caminho} no passo {estado['global_step']}")
    model = torch.compile(model_base) if config["usar_compile"] else model_base
    extras = {"orcamento": config["orcamento"]} if "orcamento" in config else {}
    estado, historico = treinar_modelo(
        model, optimizer, scaler, train_loader, val_loader, device,
        total_steps=total_steps, warmup_steps=config["warmup_steps"],
        initial_lr=float(t["initial_lr"]), peak_lr=float(t["peak_lr"]), min_lr=float(t["min_lr"]),
        grad_clip_norm=float(t["grad_clip_norm"]), lambda_aux=config["lambda_aux"],
        eval_freq=max(1, total_steps // t["avaliacoes"]), eval_iter=t["eval_iter"],
        checkpoint_freq=t["checkpoint_freq"], checkpoint_path=caminho,
        tipo_modelo=config["tipo_modelo"], config=config, extras=extras,
        estado=estado, historico=historico, seed=t["seed"], usar_amp=config["usar_amp"])
    salvar_checkpoint(caminho, model, optimizer, scaler, estado, historico,
                      config, config["tipo_modelo"], extras)
    salvar_logs_experimento(historico, dir_logs, cfg["nome"])
    return model, estado, historico

def benchmark_treino(model, optimizer, loader, device, passos_medidos=200, passos_aquecimento=10,
                     usar_amp=False, scaler=None, nome="modelo", lambda_aux=0.0):
    if passos_medidos <= 0 or passos_aquecimento < 0:
        raise ValueError("A quantidade de passos deve ser válida")
    if usar_amp and device.type != "cuda":
        raise ValueError("O benchmark fp16 requer uma GPU CUDA")
    if usar_amp and scaler is None:
        raise ValueError("Informe um GradScaler quando usar_amp=True")

    model.train()
    iterator = iter(loader)
    total_passos = passos_aquecimento + passos_medidos
    tokens_medidos = 0
    losses_medidas = []
    inicio = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for passo in range(total_passos):
        try:
            xb, yb = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            xb, yb = next(iterator)
        if passo == passos_aquecimento:
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
            inicio = time.perf_counter()
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=usar_amp):
            saida = model(xb)  
            logits, aux_loss = saida if isinstance(saida, tuple) else (saida, 0.0)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), yb.flatten()) + lambda_aux * aux_loss
        if usar_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if passo >= passos_aquecimento:
            tokens_medidos += xb.numel()
            losses_medidas.append(loss.detach().float().item())

    if device.type == "cuda":
        torch.cuda.synchronize()
    segundos = time.perf_counter() - inicio
    memoria_pico_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
    resultado = {
        "modelo": nome, "passos_medidos": passos_medidos, "tokens": tokens_medidos,
        "segundos": segundos, "tokens_por_segundo": tokens_medidos / segundos,
        "memoria_pico_gb": memoria_pico_gb, "loss_media": float(np.mean(losses_medidas)),
    }
    print(f"{nome}: {resultado['tokens_por_segundo']:,.0f} tokens/s | "
          f"pico {memoria_pico_gb:.2f} GB | {segundos:.1f} s", flush=True)
    return resultado
