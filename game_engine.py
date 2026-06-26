# game_engine.py
"""
Núcleo do Campo Minado: lógica pura, sem qualquer dependência de UI.

Responsabilidades:
  - Estado do tabuleiro (board, revealed, flags, bomb_positions)
  - Ações: reveal(), toggle_flag(), chord_reveal()
  - Flood-fill interno
  - Detecção de vitória/derrota

NÃO conhece tkinter, matplotlib, solvers nem simulação.
"""

import random
from itertools import product
from config import DIRECTIONS, DIFFICULTY_SETTINGS


class GameEngine:
    """
    Representa uma partida de Campo Minado.

    A única fonte de verdade do estado do jogo.
    Tanto o GameUI (visual) quanto o SimulationRunner (headless)
    operam sobre esta mesma classe — sem if/else de modo.
    """

    def __init__(self, rows: int, cols: int, num_bombs: int):
        self.rows      = rows
        self.cols      = cols
        self.num_bombs = num_bombs

        # ----- Estado do Tabuleiro -----
        # ' '  = vazia, 'B' = bomba, '1'-'8' = número
        self.board: list[list[str]] = [[' '] * cols for _ in range(rows)]

        # Matriz booleana: True = célula revelada ao jogador
        self.revealed: list[list[bool]] = [[False] * cols for _ in range(rows)]

        self.flags:          set[tuple[int, int]] = set()
        self.bomb_positions: set[tuple[int, int]] = set()
        self.cells_revealed: int = 0

        # ----- Estado da Partida -----
        self.game_over_flag: bool = False
        self.won:            bool = False

        # Shim de compatibilidade — solvers externos podem checar isso
        self.headless: bool = True

        self._place_bombs()
        self._calculate_numbers()

    # ------------------------------------------------------------------
    # Inicialização
    # ------------------------------------------------------------------

    def _place_bombs(self) -> None:
        positions = random.sample(
            [(r, c) for r in range(self.rows) for c in range(self.cols)],
            self.num_bombs,
        )
        self.bomb_positions = set(positions)
        for r, c in self.bomb_positions:
            self.board[r][c] = 'B'

    def _calculate_numbers(self) -> None:
        for r, c in product(range(self.rows), range(self.cols)):
            if self.board[r][c] == 'B':
                continue
            count = sum(
                1 for dr, dc in DIRECTIONS
                if (r + dr, c + dc) in self.bomb_positions
            )
            if count > 0:
                self.board[r][c] = str(count)

    # ------------------------------------------------------------------
    # Ações Públicas
    # ------------------------------------------------------------------

    def reveal(self, r: int, c: int) -> str:
        """
        Revela uma célula.

        Retorna uma string descrevendo o resultado:
          'invalid'  — fora dos limites
          'blocked'  — já revelada, flagged ou jogo encerrado
          'bomb'     — bateu em bomba → game_over_flag = True, won = False
          'won'      — última célula segura revelada → won = True
          'ok'       — revelação normal
        """
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return 'invalid'
        if self.game_over_flag:
            return 'blocked'
        if self.revealed[r][c] or (r, c) in self.flags:
            return 'blocked'

        if (r, c) in self.bomb_positions:
            self.game_over_flag = True
            self.won = False
            return 'bomb'

        self._flood_fill(r, c)

        if self.cells_revealed == self.rows * self.cols - self.num_bombs:
            self.game_over_flag = True
            self.won = True
            return 'won'

        return 'ok'

    def toggle_flag(self, r: int, c: int) -> bool:
        """
        Alterna flag em (r, c).
        Retorna True se a operação foi realizada, False caso contrário.
        """
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        if self.revealed[r][c]:
            return False
        if (r, c) in self.flags:
            self.flags.remove((r, c))
        else:
            self.flags.add((r, c))
        return True

    def chord_reveal(self, r: int, c: int) -> list[str]:
        """
        Duplo-clique: revela todos os vizinhos ocultos de (r, c) quando
        o número de flags adjacentes == valor da célula.

        Retorna lista com os resultados de cada reveal() executado.
        """
        if not self.revealed[r][c]:
            return []
        val = self.board[r][c]
        if not val.isdigit():
            return []

        flags_adj = sum(1 for dr, dc in DIRECTIONS if (r + dr, c + dc) in self.flags)
        if flags_adj != int(val):
            return []

        results = []
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                if not self.revealed[nr][nc] and (nr, nc) not in self.flags:
                    results.append(self.reveal(nr, nc))
        return results

    # ------------------------------------------------------------------
    # Utilitários
    # ------------------------------------------------------------------

    def _flood_fill(self, r: int, c: int) -> None:
        """BFS para revelar células em cascata a partir de (r, c)."""
        queue:   list[tuple[int, int]] = [(r, c)]
        visited: set[tuple[int, int]]  = set()

        while queue:
            cr, cc = queue.pop(0)
            if (cr, cc) in visited:
                continue
            if not (0 <= cr < self.rows and 0 <= cc < self.cols):
                continue
            if self.revealed[cr][cc] or (cr, cc) in self.flags:
                continue

            visited.add((cr, cc))
            self.revealed[cr][cc] = True
            self.cells_revealed  += 1

            # Só propaga a partir de células vazias
            if self.board[cr][cc] != ' ':
                continue
            for dr, dc in DIRECTIONS:
                queue.append((cr + dr, cc + dc))

    def get_safe_start(self) -> tuple[int, int] | None:
        """
        Retorna uma posição inicial segura para o solver.
        Prefere células vazias (' ') que provocam flood-fill maior.
        """
        for r, c in product(range(self.rows), range(self.cols)):
            if (r, c) not in self.bomb_positions and self.board[r][c] == ' ':
                return (r, c)
        for r, c in product(range(self.rows), range(self.cols)):
            if (r, c) not in self.bomb_positions:
                return (r, c)
        return None

    @property
    def remaining_bombs(self) -> int:
        """Bombas restantes = total − flags colocadas."""
        return self.num_bombs - len(self.flags)

    @classmethod
    def from_difficulty(cls, difficulty: str) -> "GameEngine":
        """Fábrica por nome de dificuldade."""
        rows, cols, bombs = DIFFICULTY_SETTINGS[difficulty]
        return cls(rows, cols, bombs)
