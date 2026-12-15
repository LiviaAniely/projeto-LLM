import torch

from llms_from_scratch.ch03 import MultiHeadAttention
from src.modelos import (MoEFeedForward, MultiHeadAttentionSDPA, RMSNorm, SwiGLU, contar_parametros_moe,
                         criar_modelo_moe, criar_modelo_rmsnorm_swiglu, selecionar_hidden_moe,
                         selecionar_hidden_swiglu)
from src.treino import carregar_config

GPT_CONFIG = carregar_config("configs/vanilla_otimizado.yaml")["modelo"]

def testar_mha_sdpa(d=64, n_heads=4, n_tokens=16):
    torch.manual_seed(0)
    livro = MultiHeadAttention(d, d, n_tokens, 0.0, n_heads, qkv_bias=False).eval()
    sdpa = MultiHeadAttentionSDPA(d, d, n_heads, dropout=0.0, qkv_bias=False).eval()
    with torch.no_grad():
        sdpa.qkv.weight.copy_(torch.cat([livro.W_query.weight, livro.W_key.weight, livro.W_value.weight]))
        sdpa.out_proj.load_state_dict(livro.out_proj.state_dict())
        x = torch.randn(2, n_tokens, d)
        saida = sdpa(x)
        assert saida.shape == x.shape
        torch.testing.assert_close(saida, livro(x), atol=1e-5, rtol=1e-4)
        x2 = x.clone()
        x2[:, -1] += 1.0
        torch.testing.assert_close(sdpa(x2)[:, :-1], saida[:, :-1])
    print("OK: SDPA igual à MultiHeadAttention do livro e causal")

def testar_moe():
    torch.manual_seed(0)
    moe = MoEFeedForward(emb_dim=32, hidden_dim=64, num_experts=8, top_k=2)
    x = torch.randn(4, 32, 32)
    saida, aux = moe(x)
    assert saida.shape == x.shape
    assert moe.last_topk_indices.shape == (4, 32, 2)
    assert (moe.last_topk_indices[..., 0] != moe.last_topk_indices[..., 1]).all()
    # O gradiente chega ao roteador e exatamente aos especialistas que receberam tokens.
    (saida.pow(2).mean() + aux).backward()
    assert moe.router.weight.grad.abs().sum() > 0
    usados = set(moe.last_topk_indices.unique().tolist())
    com_grad = {e for e, exp in enumerate(moe.experts) if exp.layers[0].weight.grad is not None}
    assert usados == com_grad, (usados, com_grad)
    # Roteador uniforme: P_i = 1/N e o despacho soma 1, então N·Σ f_i·P_i = 1 (por camada).
    with torch.no_grad():
        moe.router.weight.zero_()
        _, aux_uniforme = moe(x)
    torch.testing.assert_close(aux_uniforme, torch.tensor(1.0))
    # Hiddens das configs e contagem de parâmetros do modelo instanciado batem com o orçamento.
    for modo, hidden_config in (("ativos", 512), ("totais", 128)):
        hidden, orcamento = selecionar_hidden_moe(GPT_CONFIG, modo)
        assert hidden == hidden_config, (modo, hidden)
        contagem = contar_parametros_moe(criar_modelo_moe(GPT_CONFIG, hidden))
        assert contagem["totais"] == orcamento["totais"], contagem
        assert contagem["ativos_por_token"] == orcamento["ativos_por_token"], contagem
    print("OK: MoE (formas, top-2, gradientes, aux = 1 com roteador uniforme, orçamento)")

def testar_rmsnorm_swiglu():
    torch.manual_seed(0)
    x = 3 + 5 * torch.randn(4, 16, 32)
    y = RMSNorm(32)(x)
    torch.testing.assert_close(y.pow(2).mean(dim=-1), torch.ones(4, 16), atol=1e-3, rtol=1e-3)
    ff = SwiGLU(32, 48)
    saida = ff(x)
    assert saida.shape == x.shape
    saida.sum().backward()
    assert all(p.grad is not None for p in ff.parameters())
    hidden, orcamento = selecionar_hidden_swiglu(GPT_CONFIG)
    assert hidden == 688, hidden
    total = sum(p.numel() for p in criar_modelo_rmsnorm_swiglu(GPT_CONFIG, hidden).parameters())
    assert total == orcamento["totais"], (total, orcamento)
    print(f"OK: RMSNorm e SwiGLU; {total:,} parâmetros ({orcamento['diferenca']:+,} em relação ao vanilla)")


if __name__ == "__main__":
    testar_mha_sdpa()
    testar_moe()
    testar_rmsnorm_swiglu()
