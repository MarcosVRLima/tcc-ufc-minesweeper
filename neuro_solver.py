# neuro_solver.py
"""
NeuroSolver — Solver por Neuroevolução com janela espacial 7x7 CNN.

MUDANÇA PRINCIPAL:
──────────────────────────────────────
Adotamos uma mini-CNN local. A rede agora recebe um tensor 3D de 12 canais
representando uma janela 7x7 ao redor da célula candidata.
Isso permite à rede enxergar a geometria real do tabuleiro (padrões 1-2-1, cantos).

Codificação One-Hot (12 canais):
  0: Oculta
  1: Flag
  2: Vazia revelada (' ')
  3 a 10: Números de 1 a 8
  11: Fora do tabuleiro (borda)
"""

import torch
import torch.nn as nn
import numpy as np
import random

from solvers import BaseSolver, DIRECTIONS
from probability_calculator import ProbabilityCalculator
from config import DIRECTIONS as DIR_CFG

WINDOW_SIZE  = 7
CHANNELS     = 12
GLOBAL_FEATS = 6

class HybridNet(nn.Module):
    """
    Mini-CNN Local.
    Entrada: Janela 7x7x12 + 6 Features globais.
    """
    def __init__(self):
        super().__init__()
        
        # Mini extrator convolucional
        self.conv = nn.Sequential(
            nn.Conv2d(CHANNELS, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(16, 32, kernel_size=3, padding=0), # Reduz de 7x7 para 5x5
            nn.LeakyReLU(0.1),
            nn.Flatten() # 32 canais * 5 * 5 = 800 features
        )
        
        # Concatena as 800 features da Conv com as 6 globais = 806
        self.dense = nn.Sequential(
            nn.Linear(800 + GLOBAL_FEATS, 64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 1),
            nn.Tanh()
        )

    def forward(self, window: torch.Tensor, globals: torch.Tensor) -> torch.Tensor:
        c_out = self.conv(window)
        x = torch.cat([c_out, globals], dim=1)
        return self.dense(x)

class NeuroSolver(BaseSolver):
    """
    Solver híbrido: certezas matemáticas têm prioridade absoluta,
    rede neural decide apenas em situações ambíguas.
    """

    def __init__(self, game, weights: np.ndarray | None = None):
        super().__init__(game)
        self.device = torch.device("cpu")
        self.net    = HybridNet().to(self.device)

        if weights is not None:
            self.set_weights(weights)
        else:
            # Inicialização Kaiming — ideal para LeakyReLU e CNNs
            for m in self.net.modules():
                if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                    nn.init.kaiming_uniform_(m.weight, nonlinearity='leaky_relu')

    # ------------------------------------------------------------------
    # Extração de Features — JANELA 7x7 (One-Hot)
    # ------------------------------------------------------------------

    def extract_window(self, r: int, c: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Gera a janela 7x7 em formato One-Hot (CHANNELS, 7, 7).
        """
        half = WINDOW_SIZE // 2
        window = np.zeros((CHANNELS, WINDOW_SIZE, WINDOW_SIZE), dtype=np.float32)

        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                nr, nc = r + dr, c + dc
                wr, wc = dr + half, dc + half

                # 11: Fora do tabuleiro
                if not (0 <= nr < self.game.rows and 0 <= nc < self.game.cols):
                    window[11, wr, wc] = 1.0
                    continue

                # 1: Flag
                if (nr, nc) in self.game.flags:
                    window[1, wr, wc] = 1.0
                    continue

                # 2 a 10: Revelada
                if self.game.revealed[nr][nc]:
                    val = self.game.board[nr][nc]
                    if str(val).isdigit():
                        window[int(val) + 2, wr, wc] = 1.0
                    else:
                        window[2, wr, wc] = 1.0 # Vazia
                    continue

                # 0: Oculta
                window[0, wr, wc] = 1.0

        # Features globais
        prob          = ProbabilityCalculator.calculate_cell_probability(self.game, r, c)
        bombs_left    = self.game.num_bombs - len(self.game.flags)
        total_cells   = self.game.rows * self.game.cols
        hidden_count  = total_cells - self.game.cells_revealed - len(self.game.flags)
        total_safe    = total_cells - self.game.num_bombs

        global_density  = bombs_left / max(1, hidden_count)
        progress        = self.game.cells_revealed / max(1, total_safe)
        mines_remaining = bombs_left / max(1, self.game.num_bombs)
        row_norm        = r / max(1, self.game.rows - 1)
        col_norm        = c / max(1, self.game.cols - 1)

        globals_array = np.array([prob, global_density, progress, mines_remaining, row_norm, col_norm], dtype=np.float32)

        t_window  = torch.from_numpy(window).unsqueeze(0).to(self.device)
        t_globals = torch.from_numpy(globals_array).unsqueeze(0).to(self.device)
        return t_window, t_globals

    # ------------------------------------------------------------------
    # Decisão
    # ------------------------------------------------------------------

    def make_move(self) -> bool:
        candidates: set[tuple[int, int]] = set()

        # --- Passo 1: Certezas Matemáticas ---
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

        # Sem candidatos na fronteira → salto estratégico
        if not candidates:
            pos = self._strategic_jump()
            return self.reveal_cell(*pos) if pos else False

        # --- Passo 2: Intuição Neural ---
        best_cell  = None
        best_score = -999.0
        best_prob  = 0.5

        for r, c in candidates:
            t_window, t_globals = self.extract_window(r, c)
            prob_bomb = t_globals[0, 0].item()

            with torch.no_grad():
                reveal_score = self.net(t_window, t_globals).item()

            if reveal_score > best_score:
                best_score = reveal_score
                best_cell  = (r, c)
                best_prob  = prob_bomb

        # --- Passo 3: Lógica de Pânico ---
        if best_cell and best_prob > 0.30 and best_score < 0.1:
            pos = self._strategic_jump()
            if pos:
                return self.reveal_cell(*pos)

        # --- Execução Normal ---
        if best_cell:
            return self.reveal_cell(*best_cell)

        return False

    # ------------------------------------------------------------------
    # Salto Estratégico (Panic Jump)
    # ------------------------------------------------------------------

    def _strategic_jump(self) -> tuple[int, int] | None:
        rows, cols = self.game.rows, self.game.cols
        priority = [
            (0, 0), (0, cols - 1), (rows - 1, 0), (rows - 1, cols - 1),
            (0, cols // 2), (rows - 1, cols // 2),
            (rows // 2, 0), (rows // 2, cols - 1),
        ]
        random.shuffle(priority[:4])

        for r, c in priority:
            if self.is_valid_hidden(r, c):
                return (r, c)

        borders = (
            [(0, c) for c in range(1, cols - 1)] +
            [(rows - 1, c) for c in range(1, cols - 1)] +
            [(r, 0) for r in range(1, rows - 1)] +
            [(r, cols - 1) for r in range(1, rows - 1)]
        )
        random.shuffle(borders)
        for r, c in borders:
            if self.is_valid_hidden(r, c):
                return (r, c)

        return None

    # ------------------------------------------------------------------
    # Serialização de Pesos (para o algoritmo genético)
    # ------------------------------------------------------------------

    def get_weights(self) -> np.ndarray:
        return np.concatenate([
            p.data.cpu().numpy().flatten()
            for p in self.net.parameters()
        ])

    def set_weights(self, flat_weights: np.ndarray) -> None:
        offset = 0
        for param in self.net.parameters():
            n     = int(np.prod(param.data.shape))
            chunk = flat_weights[offset: offset + n]
            param.data = (
                torch.from_numpy(chunk.reshape(param.data.shape))
                .float()
                .to(self.device)
            )
            offset += n