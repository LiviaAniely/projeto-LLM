import os
import subprocess
import zipfile
import numpy as np
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

SEP = "\n<|endoftext|>\n"  
ID_DRIVE_PROFESSOR = "1bwMhXvZK0QXUrbeXQLq3cmyGuQGfZ2Ch"


def localizar_corpus(data_dir="corpus"):
    if os.path.exists(os.path.join(data_dir, "train.txt")):
        return data_dir
    if os.path.exists("corpus.zip"): 
        os.remove("corpus.zip")
    print("Baixando corpus do Google Drive...")
    subprocess.run(["gdown", "--id", ID_DRIVE_PROFESSOR, "-O", "corpus.zip"], check=True)
    with zipfile.ZipFile("corpus.zip", "r") as zip_ref:
        zip_ref.extractall(data_dir)
    if not os.path.exists(os.path.join(data_dir, "train.txt")):
        raise FileNotFoundError(f"train.txt não encontrado em {data_dir} depois do download")
    return data_dir


class TokenizadorUFCG:
    def __init__(self, caminho):
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()

    def encode(self, texto, allowed_special=None):
        return self.tok.encode(texto).ids

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)


def carregar_tokenizador(data_dir):
    return TokenizadorUFCG(os.path.join(data_dir, "tokenizer_16k", "tokenizer.json"))


def pre_tokenizar(tokenizer, data_dir, cache_dir, nome, tamanho_lote=1000):
    os.makedirs(cache_dir, exist_ok=True)
    destino = os.path.join(cache_dir, f"{nome}_ids.npy")
    if os.path.exists(destino):
        return np.load(destino)
    with open(os.path.join(data_dir, f"{nome}.txt"), encoding="utf-8") as f:
        docs = [d for d in f.read().split(SEP) if d.strip()]
    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        for ids in tokenizer.encode_batch(docs[i:i + tamanho_lote]):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))
    tokens = np.concatenate(pedacos)
    np.save(destino, tokens)
    return tokens


class GPTDatasetTokens(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(token_ids.astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        x = self.ids[i:i + self.max_length]
        y = self.ids[i + 1:i + self.max_length + 1]
        return x, y


def criar_dataloader(token_ids, batch_size=32, max_length=256, stride=256,
                     shuffle=True, drop_last=True, num_workers=2, seed=123, pin_memory=False):
    dataset = GPTDatasetTokens(token_ids, max_length, stride)
    gerador = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      num_workers=num_workers, pin_memory=pin_memory, generator=gerador)


def criar_loaders(cfg, device):
    data_dir = localizar_corpus(cfg["dados"]["corpus"])
    tokenizer = carregar_tokenizador(data_dir)
    cache = cfg["dados"]["cache"]
    train_ids = pre_tokenizar(tokenizer, data_dir, cache, "train")
    val_ids = pre_tokenizar(tokenizer, data_dir, cache, "val")
    ctx = cfg["modelo"]["context_length"]
    batch = cfg["treino"]["batch_size"]
    seed = cfg["treino"]["seed"]
    pin = device.type == "cuda"
    train_loader = criar_dataloader(train_ids, batch, ctx, ctx, shuffle=True, drop_last=True,
                                    seed=seed, pin_memory=pin)
    val_loader = criar_dataloader(val_ids, batch, ctx, ctx, shuffle=False, drop_last=False,
                                  seed=seed, pin_memory=pin)
    return tokenizer, data_dir, train_loader, val_loader


def tabela_bytes_por_token(tokenizer):
    bytes_vocab = torch.zeros(tokenizer.n_vocab, dtype=torch.long)
    for token, i in tokenizer.tok.get_vocab().items():
        bytes_vocab[i] = len(token)
    bytes_vocab[tokenizer.eot_id] = 1 
    return bytes_vocab


def tokenizar_arquivo_documentos(caminho_texto, tokenizer):
    with open(caminho_texto, encoding="utf-8") as arquivo:
        texto = arquivo.read()
    documentos = [doc for doc in texto.split(SEP) if doc.strip()]
    partes = [np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16)
              for ids in tokenizer.encode_batch(documentos)]
    if not partes:
        raise ValueError("O arquivo não contém documentos avaliáveis")
    return np.concatenate(partes)
