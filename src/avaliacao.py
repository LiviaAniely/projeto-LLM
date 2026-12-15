import hashlib
import math
import torch
from torch.utils.data import DataLoader
from .dados import GPTDatasetTokens, tabela_bytes_por_token, tokenizar_arquivo_documentos
from .modelos import extrair_saida_modelo, reconstruir_modelo
from .treino import fixar_seed

PROMPTS_FIXOS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]

def sha256_arquivo(caminho, bloco=1024 * 1024):
    digest = hashlib.sha256()
    with open(caminho, "rb") as arquivo:
        while True:
            pedaco = arquivo.read(bloco)
            if not pedaco:
                break
            digest.update(pedaco)
    return digest.hexdigest()

@torch.no_grad()
def avaliar_bpb_modelo(model, loader, bytes_vocab, device, usar_amp=True):
    model.eval()
    soma_nats = 0.0
    soma_bytes = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb_device = yb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=usar_amp and device.type == "cuda"):
            logits, _ = extrair_saida_modelo(model(xb))
            soma_nats += torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), yb_device.flatten(), reduction="sum").item()
        soma_bytes += bytes_vocab[yb].sum().item()
    if soma_bytes == 0:
        raise ValueError("Nenhum byte foi avaliado")
    return soma_nats / (math.log(2) * soma_bytes)

def carregar_modelo_avaliacao(caminho, device):
    checkpoint = torch.load(caminho, map_location=device, weights_only=False)
    model = reconstruir_modelo(checkpoint["config"], checkpoint["tipo_modelo"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint

def avaliar_arquivo_checkpoint(caminho_checkpoint, caminho_texto, tokenizer, device, batch_size=32):
    model, checkpoint = carregar_modelo_avaliacao(caminho_checkpoint, device)
    token_ids = tokenizar_arquivo_documentos(caminho_texto, tokenizer)
    ctx = checkpoint["config"]["context_length"]
    loader = DataLoader(GPTDatasetTokens(token_ids, ctx, ctx), batch_size=batch_size,
                        shuffle=False, drop_last=False)
    bytes_vocab = tabela_bytes_por_token(tokenizer)
    return avaliar_bpb_modelo(model, loader, bytes_vocab, device, usar_amp=True), checkpoint

def checkpoint_completo(caminho):
    checkpoint = torch.load(caminho, map_location="cpu", weights_only=False)
    esperado = checkpoint.get("config", {}).get("total_steps")
    realizado = checkpoint.get("estado", {}).get("global_step")
    return esperado is not None and realizado == esperado

@torch.no_grad()
def gerar_texto(model, tokenizer, prompt, device, context_length, max_new_tokens=100,
                temperature=0.8, top_k=50, top_p=0.9, seed=123):
    fixar_seed(seed)
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt)], device=device)
    for _ in range(max_new_tokens):
        entrada = ids[:, -context_length:]
        logits, _ = extrair_saida_modelo(model(entrada))
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if top_k is not None:
            limite = torch.topk(logits, min(top_k, logits.shape[-1])).values[:, -1:]
            logits = logits.masked_fill(logits < limite, -torch.inf)
        probs = torch.softmax(logits, dim=-1)
        if top_p is not None:
            probs_ord, idx_ord = torch.sort(probs, descending=True)
            remover = torch.cumsum(probs_ord, dim=-1) - probs_ord > top_p
            probs_ord = probs_ord.masked_fill(remover, 0)
            probs = torch.zeros_like(probs).scatter(1, idx_ord, probs_ord)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        proximo = torch.multinomial(probs, 1)
        ids = torch.cat([ids, proximo], dim=1)
    return tokenizer.decode(ids[0].tolist())
