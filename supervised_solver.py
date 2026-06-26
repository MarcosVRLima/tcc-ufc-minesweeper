"""
CNNSolver — Solver supervisionado por CNN com visão global do tabuleiro.

PROBLEMAS DA VERSÃO ANTERIOR (por que não funcionava):
══════════════════════════════════════════════════════════

1. API MORTA
   Usava game.headless / game._headless_button_states → quebra com GameEngine.
   Corrigido: usa game.revealed[][] diretamente.

2. OBJETIVO ERRADO (maior problema)
   CrossEntropyLoss com 1 label por passo = aprende QUAL célula o professor
   escolheu. Mas quando 10 células são igualmente seguras, escolher qualquer
   uma é correto — o loss punia 9 respostas certas como se fossem erradas.
   Resultado: gradientes conflitantes, rede não converge.

   Solução: BCEWithLogitsLoss por célula. A rede aprende um MAPA DE SEGURANÇA
   completo — cada célula oculta recebe um score 0.0 (bomba) ou 1.0 (segura).
   O supervisor não é mais o Heurístico escolhendo UMA célula, mas o mapa
   de bombas dizendo QUAIS células são seguras.

3. DADOS RUIDOSOS
   Incluía movimentos probabilísticos/aleatórios do Heurístico como labels.
   Corrigido: a label agora vem de game.bomb_positions (ground truth real),
   não da ação do professor.

4. ARQUITETURA RUIM
   fc1: 64×16×30 → 512 = 15 milhões de parâmetros só nessa camada.
   Sem BatchNorm → instabilidade. Sem padding correto para bordas.
   Corrigido: rede totalmente convolucional (sem FC), 4 blocos Conv+BN+ReLU
   + 1×1 conv final. Muito mais leve e generaliza melhor.

5. SEM CERTEZAS MATEMÁTICAS
   A rede tentava decidir até em casos onde a matemática garante a resposta.
   Corrigido: hierarquia idêntica ao NeuroSolver — matemática tem prioridade.
"""

import torch
import torch.nn as nn
import numpy as np

from solvers import BaseSolver, DIRECTIONS
from probability_calculator import ProbabilityCalculator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_ROWS   = 16
MAX_COLS   = 30
N_CHANNELS = 11   # canal 0: oculto | 1: flag | 2: vazio revelado | 3-10: números 1-8


# ─────────────────────────────────────────────────────────────
#   CODIFICAÇÃO DO ESTADO — função standalone para multiprocessing
# ─────────────────────────────────────────────────────────────

def encode_state(game) -> np.ndarray:
    """
    Converte estado do jogo para array numpy (11, 16, 30).
    Pode ser chamada de processos workers sem instanciar o solver.
    """
    state = np.zeros((N_CHANNELS, MAX_ROWS, MAX_COLS), dtype=np.float32)

    for r in range(game.rows):
        for c in range(game.cols):
            if (r, c) in game.flags:
                state[1, r, c] = 1.0
            elif game.revealed[r][c]:
                val = game.board[r][c]
                if str(val).isdigit():
                    state[int(val) + 2, r, c] = 1.0   # números: canais 3-10
                else:
                    state[2, r, c] = 1.0               # célula vazia
            else:
                state[0, r, c] = 1.0                   # oculta

    return state


# ─────────────────────────────────────────────────────────────
#   ARQUITETURA CNN — totalmente convolucional
# ─────────────────────────────────────────────────────────────

class ResBlock(nn.Module):
    """
    Bloco residual: F(x) + x
    Permite gradientes fluírem diretamente — resolve o problema de
    vanishing gradient em redes mais profundas.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))


class MinesweeperCNN(nn.Module):
    """
    CNN com blocos residuais para Minesweeper.

    Input:  (B, 11, 16, 30)
    Output: (B, 16, 30)  — logit de segurança por célula

    Melhorias vs versão anterior (4 conv simples):
    - Residual connections: gradientes fluem melhor, treino mais estável
    - Dilatação (kernel 5×5 via padding=2): vê padrões de maior alcance
      sem aumentar parâmetros (ex: padrão 1-2-1 que tem distância 2)
    - Mesma dimensão espacial preservada durante todo o forward
    """

    def __init__(self):
        super().__init__()
        # Projeção de entrada: 11 → 64 canais
        self.input_proj = nn.Sequential(
            nn.Conv2d(N_CHANNELS, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # 4 blocos residuais em 64 canais
        self.res_blocks = nn.Sequential(
            ResBlock(64),
            ResBlock(64),
            ResBlock(64),
            ResBlock(64),
        )
        # Expansão para 128 + mais 2 blocos residuais
        self.expand = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.res_blocks2 = nn.Sequential(
            ResBlock(128),
            ResBlock(128),
        )
        # Score final
        self.output = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.res_blocks(x)
        x = self.expand(x)
        x = self.res_blocks2(x)
        return self.output(x).squeeze(1)   # (B, 16, 30)


# ─────────────────────────────────────────────────────────────
#   SOLVER
# ─────────────────────────────────────────────────────────────

class CNNSolver(BaseSolver):
    """
    Solver com CNN global. Hierarquia:
      1. Certezas matemáticas (prob=0 ou 1) — sempre primeiro
      2. CNN decide qual célula ambígua revelar
      3. Salto estratégico se sem fronteira
    """

    def __init__(self, game, model_path: str = "cnn_model.pth"):
        super().__init__(game)
        self.model      = MinesweeperCNN().to(device)
        self.model_path = model_path
        self._load()

    # ── Estado ──────────────────────────────────────────────

    def _state_tensor(self) -> torch.Tensor:
        arr = encode_state(self.game)
        return torch.from_numpy(arr).unsqueeze(0).to(device)   # (1,11,16,30)

    # ── Decisão ─────────────────────────────────────────────

    def make_move(self) -> bool:
        candidates: set[tuple[int, int]] = set()

        # Passo 1 — certezas matemáticas
        for r in range(self.game.rows):
            for c in range(self.game.cols):
                if not (self.game.revealed[r][c] and str(self.game.board[r][c]).isdigit()):
                    continue
                for dr, dc in DIRECTIONS:
                    nr, nc = r + dr, c + dc
                    if not self.is_valid_hidden(nr, nc):
                        continue
                    candidates.add((nr, nc))
                    prob = ProbabilityCalculator.calculate_cell_probability(self.game, nr, nc)
                    if prob <= 0.001:
                        return self.reveal_cell(nr, nc)
                    if prob >= 0.999:
                        return self.toggle_flag(nr, nc)

        if not candidates:
            return self._jump()

        # Passo 2 — CNN escolhe qual candidato revelar
        self.model.eval()
        with torch.no_grad():
            scores = self.model(self._state_tensor()).squeeze(0)   # (16, 30)

        best_cell:  tuple[int, int] | None = None
        best_score: float = -float('inf')

        for r, c in candidates:
            s = scores[r, c].item()
            if s > best_score:
                best_score, best_cell = s, (r, c)

        return self.reveal_cell(*best_cell) if best_cell else False

    # ── Salto estratégico ────────────────────────────────────

    def _jump(self) -> bool:
        rows, cols = self.game.rows, self.game.cols
        priority = [
            (0, 0), (0, cols-1), (rows-1, 0), (rows-1, cols-1),
            (0, cols//2), (rows-1, cols//2), (rows//2, 0), (rows//2, cols-1),
        ]
        for r, c in priority:
            if self.is_valid_hidden(r, c):
                return self.reveal_cell(r, c)
        return False

    # ── I/O ─────────────────────────────────────────────────

    def _load(self) -> None:
        try:
            self.model.load_state_dict(
                torch.load(self.model_path, map_location=device, weights_only=True)
            )
            self.model.eval()
        except Exception:
            pass   # modelo novo — treinar do zero

    def save(self) -> None:
        torch.save(self.model.state_dict(), self.model_path)