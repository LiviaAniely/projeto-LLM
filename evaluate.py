import argparse
import torch

from src.avaliacao import avaliar_arquivo_checkpoint, sha256_arquivo
from src.dados import TokenizadorUFCG

def main():
    parser = argparse.ArgumentParser(description="BPB de um checkpoint num arquivo .txt")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--texto", required=True, help="arquivo .txt a avaliar (ex.: test.txt)")
    parser.add_argument("--tokenizer", default="corpus/tokenizer_16k/tokenizer.json",
                        help="tokenizer.json de 16k do corpus")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = TokenizadorUFCG(args.tokenizer)
    bpb, checkpoint = avaliar_arquivo_checkpoint(args.checkpoint, args.texto, tokenizer, device, args.batch_size)
    print(f"modelo: {checkpoint['tipo_modelo']}")
    print(f"sha256: {sha256_arquivo(args.checkpoint)}")
    print(f"BPB: {bpb:.4f}")


if __name__ == "__main__":
    main()
