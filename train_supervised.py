"""
Treinamento supervisionado da CNNSolver por aprendizado por imitação.

DIFERENÇAS CRÍTICAS vs versão anterior:
════════════════════════════════════════

Versão antiga:  CrossEntropy(pred, ação_do_professor)
   → Label = índice da célula que o Heurístico escolheu
   → Com 10 células seguras, 9 respostas certas eram punidas como erro
   → Rede nunca converge porque o sinal é contraditório

Esta versão:    BCEWithLogits(pred_mapa, mapa_de_segurança_real)
   → Label = mapa completo: 1.0 para cada célula segura, 0.0 para bomba
   → Vem de game.bomb_positions (ground truth real, não do professor)
   → Loss calculado APENAS sobre células ocultas (máscara)
   → Gradientes consistentes: revelar qualquer célula segura é igualmente certo

Fluxo de coleta (por worker):
   game → HeuristicSolver joga → a cada passo gravamos:
     state   = encode_state(game)      # (11,16,30) numpy
     safety  = mapa de segurança real  # (16,30) — bomb_positions
     mask    = células ocultas         # (16,30) — loss só aqui

Treinamento:
   GPU (CUDA) com Mixed Precision (AMP)
   Multiprocessing para coleta (CPU)
   LR scheduler ReduceLROnPlateau
   Melhor modelo salvo em cnn_model.pth
   Log JSON em logs/CNN/<timestamp>/training_log.json
"""

import os
import sys
import json
import time
import random

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"]       = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datetime import datetime
from multiprocessing import Pool, cpu_count

try:
    from torch.amp import GradScaler, autocast
    _AMP_DEVICE = "cuda"
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    _AMP_DEVICE = "cuda"

from game_engine import GameEngine
from supervised_solver import MinesweeperCNN, encode_state, MAX_ROWS, MAX_COLS, device

# ═══════════════════════════════════════════════════════════════
#   CONFIGURAÇÕES
# ═══════════════════════════════════════════════════════════════

DIFFICULTY       = "Médio"
EPOCHS           = 200        # overnight — ~7h estimado
GAMES_PER_EPOCH  = 2000       # mais dados por época → menos ruído no loss
BATCH_SIZE       = 512
LR               = 3e-4       # LR inicial, cosine vai oscilar suavemente
N_WORKERS        = max(1, cpu_count() - 4)
MODEL_PATH       = "cnn_model.pth"
USE_AMP          = torch.cuda.is_available()

# ═══════════════════════════════════════════════════════════════
#   COLETA DE DADOS — roda em processos CPU separados
# ═══════════════════════════════════════════════════════════════

def _worker(args: tuple) -> list:
    """Wrapper: suprime stdout/stderr do filho para evitar arrays no console."""
    import sys, os as _os
    _devnull = open(_os.devnull, 'w')
    sys.stdout, sys.stderr = _devnull, _devnull
    try:
        return _worker_inner(args)
    except Exception:
        return []


def _worker_inner(args: tuple) -> list:
    """
    Worker de coleta: joga n_games com HeuristicSolver e retorna
    lista de (state, safety, mask) como arrays numpy.

    Roda em processo filho — sem estado compartilhado, sem tkinter,
    sem GPU. Só numpy + GameEngine.
    """
    n_games, difficulty = args

    # Imports locais: cada processo filho precisa importar no próprio namespace
    from game_engine import GameEngine
    from solvers import HeuristicSolver
    from supervised_solver import encode_state, MAX_ROWS, MAX_COLS

    data = []

    for _ in range(n_games):
        game   = GameEngine.from_difficulty(difficulty)
        solver = HeuristicSolver(game)

        start = game.get_safe_start()
        if start:
            game.reveal(*start)

        for _ in range(600):
            if game.game_over_flag:
                break

            # ── Captura estado ANTES da jogada ──────────────
            state = encode_state(game)   # (11, 16, 30) numpy

            # ── Mapa de segurança real (ground truth) ───────
            # Para cada célula oculta: 1.0 se segura, 0.0 se bomba.
            # Fonte: game.bomb_positions — não depende do professor.
            # Isso é o que a versão anterior errava: usava a ação
            # do professor como label, não o mapa real de bombas.
            safety = np.zeros((MAX_ROWS, MAX_COLS), dtype=np.float32)
            mask   = np.zeros((MAX_ROWS, MAX_COLS), dtype=np.float32)

            for r in range(game.rows):
                for c in range(game.cols):
                    if not game.revealed[r][c] and (r, c) not in game.flags:
                        mask[r][c]   = 1.0
                        safety[r][c] = 0.0 if (r, c) in game.bomb_positions else 1.0

            if mask.sum() > 0:
                data.append((state, safety, mask))

            if not solver.make_move():
                break

    return data


def _collect_parallel(n_games: int, difficulty: str, n_workers: int) -> list:
    """Distribui coleta entre workers e concatena resultados."""
    per_worker = max(1, n_games // n_workers)
    args       = [(per_worker, difficulty)] * n_workers

    with Pool(processes=n_workers) as pool:
        chunks = pool.map(_worker, args)

    return [item for chunk in chunks for item in chunk]


# ═══════════════════════════════════════════════════════════════
#   LOOP DE TREINAMENTO
# ═══════════════════════════════════════════════════════════════

def train():
    print(
        f"\n{'='*60}\n"
        f"  CNN SUPERVISIONADA — Dificuldade: {DIFFICULTY}\n"
        f"  Épocas: {EPOCHS} | Jogos/época: {GAMES_PER_EPOCH}\n"
        f"  Batch: {BATCH_SIZE} | LR inicial: {LR}\n"
        f"  Device: {device}  |  AMP (Mixed Precision): {USE_AMP}\n"
        f"  Workers coleta: {N_WORKERS}\n"
        f"{'='*60}\n",
        flush=True
    )

    # ── Pastas de log ────────────────────────────────────────
    ts       = datetime.now().strftime("%Y-%m-%d_%H-%M")
    log_dir  = os.path.join("logs", "CNN", ts)
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "training_log.json")

    log_data = {
        "difficulty":      DIFFICULTY,
        "epochs":          EPOCHS,
        "games_per_epoch": GAMES_PER_EPOCH,
        "batch_size":      BATCH_SIZE,
        "lr_inicial":      LR,
        "device":          str(device),
        "timestamp":       ts,
        "history":         []
    }

    # ── Modelo + Optimizer ───────────────────────────────────
    model = MinesweeperCNN().to(device)

    best_loss = float('inf')
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(
                torch.load(MODEL_PATH, map_location=device, weights_only=True)
            )
            print(f"Checkpoint carregado de '{MODEL_PATH}'\n", flush=True)
        except Exception:
            print("Iniciando modelo do zero.\n", flush=True)

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    # CosineAnnealingWarmRestarts: oscila LR suavemente entre LR e LR/100.
    # Vantagem sobre ReduceLROnPlateau com dados online:
    # nunca destrói o modelo ao reduzir LR quando o "plateau" é só ruído de coleta.
    # T_0=20: reinicia ciclo a cada 20 épocas → explora regiões diferentes do espaço.
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=1, eta_min=LR / 100
    )
    scaler = GradScaler() if USE_AMP else None

    # ── Épocas ───────────────────────────────────────────────
    for epoch in range(1, EPOCHS + 1):
        t_epoch = time.time()

        # --- Coleta paralela ---
        print(
            f"Época {epoch:3d}/{EPOCHS} — coletando {GAMES_PER_EPOCH} jogos"
            f" ({N_WORKERS} workers)...",
            end=" ", flush=True
        )
        data = _collect_parallel(GAMES_PER_EPOCH, DIFFICULTY, N_WORKERS)
        random.shuffle(data)
        print(f"{len(data)} estados.", flush=True)

        if not data:
            print("  Nenhum dado coletado, pulando.", flush=True)
            continue

        # --- Treino em GPU ---
        model.train()
        total_loss, n_batches = 0.0, 0

        for i in range(0, len(data), BATCH_SIZE):
            batch    = data[i: i + BATCH_SIZE]
            states   = torch.from_numpy(np.stack([x[0] for x in batch])).to(device)
            safeties = torch.from_numpy(np.stack([x[1] for x in batch])).to(device)
            masks    = torch.from_numpy(np.stack([x[2] for x in batch])).to(device)

            optimizer.zero_grad()

            if USE_AMP:
                with autocast(_AMP_DEVICE):
                    preds = model(states)   # (B, 16, 30)
                    # BCE apenas nas células ocultas (mask=1)
                    # Versão anterior usava CrossEntropy com 1 label por jogo —
                    # aqui cada célula tem seu próprio label binário correto.
                    raw_loss = F.binary_cross_entropy_with_logits(
                        preds, safeties, reduction='none'
                    )
                    loss = (raw_loss * masks).sum() / masks.sum().clamp(min=1)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                preds    = model(states)
                raw_loss = F.binary_cross_entropy_with_logits(
                    preds, safeties, reduction='none'
                )
                loss = (raw_loss * masks).sum() / masks.sum().clamp(min=1)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        avg_loss = total_loss / max(1, n_batches)
        scheduler.step(epoch - 1 + (1 / max(1, len(data) // BATCH_SIZE)))
        elapsed  = time.time() - t_epoch
        cur_lr   = optimizer.param_groups[0]['lr']

        # --- Salva melhor modelo ---
        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss
            torch.save(model.state_dict(), MODEL_PATH)

        marker = "  ← MELHOR" if is_best else ""
        print(
            f"  Loss: {avg_loss:.5f} | LR: {cur_lr:.2e} | {elapsed:.1f}s{marker}",
            flush=True
        )

        # --- Log JSON ---
        log_data["history"].append({
            "epoch":   epoch,
            "loss":    round(avg_loss, 6),
            "lr":      cur_lr,
            "elapsed": round(elapsed, 1),
            "best":    is_best
        })
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)

    print(
        f"\nTreinamento concluído.\n"
        f"  Melhor loss:  {best_loss:.5f}\n"
        f"  Modelo salvo: '{MODEL_PATH}'\n"
        f"  Log:          '{log_path}'",
        flush=True
    )


if __name__ == "__main__":
    # Guard obrigatório no Windows para multiprocessing com spawn.
    train()