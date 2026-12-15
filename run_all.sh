set -euo pipefail

python tests.py
python train.py --config configs/vanilla_fp32.yaml
python benchmark.py --config configs/benchmark_otimizacoes.yaml
python train.py --config configs/vanilla_otimizado.yaml
python train.py --config configs/moe_ativos.yaml
python train.py --config configs/moe_total.yaml
python train.py --config configs/rmsnorm_swiglu.yaml
python train.py --config configs/vanilla_seed124.yaml
python train.py --config configs/moe_ativos_sem_aux.yaml
python benchmark.py --config configs/benchmark_modelos.yaml
python comparar.py --config configs/comparacao.yaml
python analisar_moe.py --config configs/moe_ativos.yaml
python analisar_moe.py --config configs/moe_total.yaml
python analisar_moe.py --config configs/moe_ativos_sem_aux.yaml
