import torch
import torch.nn as nn
from llms_from_scratch.ch04 import GPTModel

def modelo_sem_compile(model):
    return model._orig_mod if hasattr(model, "_orig_mod") else model

def extrair_saida_modelo(saida):
    zero = None
    if isinstance(saida, torch.Tensor):
        logits = saida
    elif isinstance(saida, dict):
        logits = saida["logits"]
        zero = saida.get("aux_loss")
    elif isinstance(saida, (tuple, list)) and len(saida) >= 2:
        logits, zero = saida[0], saida[1]
    else:
        raise TypeError("Saída do modelo deve ser Tensor, dict ou tuple")
    if zero is None:
        zero = logits.new_zeros(())
    return logits, zero

class MultiHeadAttentionSDPA(nn.Module):
    def __init__(self, d_in, d_out, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.d_out = d_out
        self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = dropout

    def forward(self, x):
        batch_size, num_tokens, _ = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        queries, keys, values = qkv
        dropout_p = self.dropout if self.training else 0.0
        context = torch.nn.functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=None, dropout_p=dropout_p, is_causal=True)
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, num_tokens, self.d_out)
        return self.out_proj(context)

def criar_modelo_sdpa(cfg):
    model = GPTModel(cfg)
    for bloco in model.trf_blocks:
        bloco.att = MultiHeadAttentionSDPA(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"], num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"])
    return model

class ExpertGELU(nn.Module):
    def __init__(self, emb_dim, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, x):
        return self.layers(x)

class MoEFeedForward(nn.Module):
    def __init__(self, emb_dim, hidden_dim, num_experts=8, top_k=2):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k deve estar entre 1 e num_experts")
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(emb_dim, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertGELU(emb_dim, hidden_dim) for _ in range(num_experts)])
        self.last_topk_indices = None 

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, self.emb_dim)
        router_logits = self.router(flat)
        router_probs = torch.softmax(router_logits.float(), dim=-1)
        topk_probs, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            selecionados = (topk_indices == expert_id).nonzero(as_tuple=False)
            if selecionados.numel() == 0:
                continue
            token_idx, slot_idx = selecionados[:, 0], selecionados[:, 1]
            expert_out = expert(flat.index_select(0, token_idx))
            pesos = topk_weights[token_idx, slot_idx].unsqueeze(-1)
            contribuicao = (expert_out * pesos).to(output.dtype)
            output.index_add_(0, token_idx, contribuicao)

        importance = router_probs.mean(dim=0)
        dispatch = torch.nn.functional.one_hot(
            topk_indices, num_classes=self.num_experts).float().mean(dim=(0, 1))
        aux_loss = self.num_experts * torch.sum(importance * dispatch)
        self.last_topk_indices = topk_indices.detach().view(*shape[:-1], self.top_k)
        return output.view(*shape), aux_loss

class MoEAdapter(nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.moe = moe
        self.aux_loss = None

    def forward(self, x):
        output, self.aux_loss = self.moe(x)
        return output

class GPTModelMoE(nn.Module):
    def __init__(self, cfg, hidden_dim, num_experts=8, top_k=2):
        super().__init__()
        self.base = criar_modelo_sdpa(cfg)
        for bloco in self.base.trf_blocks:
            bloco.ff = MoEAdapter(MoEFeedForward(cfg["emb_dim"], hidden_dim, num_experts, top_k))

    def forward(self, in_idx):
        logits = self.base(in_idx)
        losses = [bloco.ff.aux_loss for bloco in self.base.trf_blocks]
        aux_loss = torch.stack(losses).sum()  # soma por camada, como no Switch Transformer
        return logits, aux_loss

def criar_modelo_moe(cfg, hidden_dim, num_experts=8, top_k=2):
    return GPTModelMoE(cfg, hidden_dim, num_experts, top_k)

def modulos_moe(model):
    return [m for m in modelo_sem_compile(model).modules() if isinstance(m, MoEFeedForward)]

def contar_parametros_moe(model):
    base = modelo_sem_compile(model)
    total = sum(p.numel() for p in base.parameters())
    total_experts = 0
    active_experts = 0
    for moe in modulos_moe(base):
        por_expert = sum(p.numel() for p in moe.experts[0].parameters())
        total_experts += moe.num_experts * por_expert
        active_experts += moe.top_k * por_expert
    return {"totais": total, "ativos_por_token": total - total_experts + active_experts}

def calcular_base_orcamento_moe(cfg):
    dense = criar_modelo_sdpa(cfg)
    dense_total = sum(p.numel() for p in dense.parameters())
    dense_ffn = sum(p.numel() for bloco in dense.trf_blocks for p in bloco.ff.parameters())
    return dense_total, dense_total - dense_ffn

def calcular_orcamento_moe(cfg, hidden_dim, num_experts=8, top_k=2, base_orcamento=None):
    dense_total, shared = base_orcamento or calcular_base_orcamento_moe(cfg)
    d = cfg["emb_dim"]
    n_layers = cfg["n_layers"]
    por_expert = 2 * d * hidden_dim + hidden_dim + d
    router_por_camada = d * num_experts
    total = shared + n_layers * (router_por_camada + num_experts * por_expert)
    ativos = shared + n_layers * (router_por_camada + top_k * por_expert)
    return {"alvo_vanilla": dense_total, "totais": total, "ativos_por_token": ativos,
            "por_expert": por_expert, "compartilhados": shared}

def selecionar_hidden_moe(cfg, modo, num_experts=8, top_k=2, max_hidden=None, multiplo=8):
    """Hidden (múltiplo de 8) que mais aproxima os parâmetros ativos ou totais do vanilla."""
    if modo not in {"ativos", "totais"}:
        raise ValueError("modo deve ser 'ativos' ou 'totais'")
    max_hidden = max_hidden or 8 * cfg["emb_dim"]
    base_orcamento = calcular_base_orcamento_moe(cfg)
    chave = "ativos_por_token" if modo == "ativos" else "totais"
    candidatos = []
    for hidden in range(multiplo, max_hidden + 1, multiplo):  # múltiplos de 8: tensor cores em fp16
        budget = calcular_orcamento_moe(cfg, hidden, num_experts, top_k, base_orcamento=base_orcamento)
        erro = abs(budget[chave] - budget["alvo_vanilla"])
        candidatos.append((erro, hidden, budget))
    _, hidden, budget = min(candidatos, key=lambda item: (item[0], item[1]))
    return hidden, budget

class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True)
        return self.scale * x * torch.rsqrt(rms + self.eps)

class SwiGLU(nn.Module):
    def __init__(self, emb_dim, hidden_dim):
        super().__init__()
        self.gate = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.value = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, emb_dim, bias=False)

    def forward(self, x):
        return self.out(torch.nn.functional.silu(self.gate(x)) * self.value(x))

def selecionar_hidden_swiglu(cfg, max_hidden=None, multiplo=8):
    base = criar_modelo_sdpa(cfg)
    alvo = sum(p.numel() for p in base.parameters())
    antigos = sum(p.numel() for bloco in base.trf_blocks for p in bloco.ff.parameters())
    antigos += sum(p.numel() for bloco in base.trf_blocks
                   for norm in (bloco.norm1, bloco.norm2) for p in norm.parameters())
    antigos += sum(p.numel() for p in base.final_norm.parameters())
    compartilhados = alvo - antigos
    d = cfg["emb_dim"]
    n_layers = cfg["n_layers"]
    n_norms = 2 * n_layers + 1
    max_hidden = max_hidden or 8 * d
    candidatos = []
    for hidden in range(multiplo, max_hidden + 1, multiplo):  # múltiplos de 8: tensor cores em fp16
        total = compartilhados + n_norms * d + n_layers * 3 * d * hidden
        candidatos.append((abs(total - alvo), hidden, total))
    _, hidden, total = min(candidatos, key=lambda item: (item[0], item[1]))
    return hidden, {"alvo_vanilla": alvo, "totais": total, "diferenca": total - alvo}

def criar_modelo_rmsnorm_swiglu(cfg, hidden_dim):
    model = criar_modelo_sdpa(cfg)
    for bloco in model.trf_blocks:
        bloco.norm1 = RMSNorm(cfg["emb_dim"])
        bloco.norm2 = RMSNorm(cfg["emb_dim"])
        bloco.ff = SwiGLU(cfg["emb_dim"], hidden_dim)
    model.final_norm = RMSNorm(cfg["emb_dim"])
    return model

TIPOS_MOE = {"moe_ativos", "moe_total", "moe_ativos_sem_aux"}

def reconstruir_modelo(config, tipo_modelo):
    if tipo_modelo == "vanilla_fp32":
        return GPTModel(config)
    if tipo_modelo == "vanilla_otimizado":
        return criar_modelo_sdpa(config)
    if tipo_modelo in TIPOS_MOE:
        return criar_modelo_moe(config, config["hidden_dim"], config["num_experts"], config["top_k"])
    if tipo_modelo == "rmsnorm_swiglu":
        return criar_modelo_rmsnorm_swiglu(config, config["hidden_dim"])
    raise ValueError(f"Tipo de modelo desconhecido: {tipo_modelo}")
