# solvers.py
"""
BaseSolver: interface base entre todos os solvers e o GameEngine.

MUDANÇA PRINCIPAL vs versão anterior:
  - reveal_cell() e toggle_flag() chamam diretamente engine.reveal() e
    engine.toggle_flag() — sem if game.headless.
  - is_valid_hidden() usa game.revealed[][] diretamente.
  - get_cell_number() usa game.revealed[][] diretamente.

HeuristicSolver (Professor): solver básico usado para gerar dados de
  treinamento do modelo Supervisionado. Mantido aqui por historicidade.
"""

import random
from config import DIRECTIONS
from probability_calculator import ProbabilityCalculator

ACTION_REVEAL = "reveal"
ACTION_FLAG   = "flag"


class BaseSolver:
    """
    Contrato base para todos os solvers.

    Recebe um GameEngine e interage com ele EXCLUSIVAMENTE pelos métodos
    públicos reveal() e toggle_flag(). Nunca toca em botões Tkinter.
    """

    def __init__(self, game):   # game = GameEngine
        self.game  = game
        self.steps = 0

        # Rastreamento para o treinamento supervisionado
        self.last_action:      str | None   = None
        self.last_move_coords: tuple | None = None

    def make_move(self) -> bool:
        """Executa um passo. Retorna True se alguma ação foi tomada."""
        raise NotImplementedError("Implemente make_move() na subclasse.")

    # ------------------------------------------------------------------
    # Abstração de Estado — consultam game.revealed diretamente
    # ------------------------------------------------------------------

    def is_valid_hidden(self, r: int, c: int) -> bool:
        """True se a célula existe, não foi revelada e não tem flag."""
        if not (0 <= r < self.game.rows and 0 <= c < self.game.cols):
            return False
        return not self.game.revealed[r][c] and (r, c) not in self.game.flags

    def get_cell_number(self, r: int, c: int) -> int:
        """
        Retorna o número da célula revelada, ou -1 se não for número/não revelada.
        """
        if not (0 <= r < self.game.rows and 0 <= c < self.game.cols):
            return -1
        if not self.game.revealed[r][c]:
            return -1
        val = self.game.board[r][c]
        return int(val) if val.isdigit() else -1

    # ------------------------------------------------------------------
    # Ações — delegam ao GameEngine, sem if/else de modo
    # ------------------------------------------------------------------

    def reveal_cell(self, r: int, c: int) -> bool:
        """Revela (r, c) via engine. Registra ação para o Supervisionado."""
        self.last_action      = ACTION_REVEAL
        self.last_move_coords = (r, c)

        if not self.is_valid_hidden(r, c):
            return False

        result = self.game.reveal(r, c)
        self.steps += 1
        return result not in ('invalid', 'blocked')

    def toggle_flag(self, r: int, c: int) -> bool:
        """Alterna flag em (r, c) via engine. Registra ação para o Supervisionado."""
        self.last_action      = ACTION_FLAG
        self.last_move_coords = (r, c)

        result = self.game.toggle_flag(r, c)
        if result:
            self.steps += 1
        return result

    # ------------------------------------------------------------------
    # Auxiliares de Vizinhança
    # ------------------------------------------------------------------

    def get_adjacent(self, r: int, c: int) -> list[tuple[int, int]]:
        return [
            (r + dr, c + dc) for dr, dc in DIRECTIONS
            if 0 <= r + dr < self.game.rows and 0 <= c + dc < self.game.cols
        ]

    def count_adjacent_flags(self, r: int, c: int) -> int:
        return sum(1 for dr, dc in DIRECTIONS if (r + dr, c + dc) in self.game.flags)

    def get_adjacent_hidden(self, r: int, c: int) -> list[tuple[int, int]]:
        return [cell for cell in self.get_adjacent(r, c) if self.is_valid_hidden(*cell)]


# ==============================================================================
#  HeuristicSolver — Professor para o Supervisionado
# ==============================================================================

class HeuristicSolver(BaseSolver):
    """
    Solver heurístico básico.
    Usado principalmente como "professor" para gerar dados de treinamento
    do modelo Supervisionado (CNN). A versão avançada está em heuristic.py.
    """

    def make_move(self) -> bool:
        rows, cols   = self.game.rows, self.game.cols
        safe_moves:  list[tuple[int, int]] = []
        bomb_moves:  list[tuple[int, int]] = []

        for r in range(rows):
            for c in range(cols):
                num = self.get_cell_number(r, c)
                if num == -1:
                    continue

                hidden  = self.get_adjacent_hidden(r, c)
                n_flags = self.count_adjacent_flags(r, c)

                if not hidden:
                    continue

                # Regra de Saturação: ocultos + flags == número → todos são bombas
                if len(hidden) + n_flags == num:
                    bomb_moves.extend(
                        (hr, hc) for hr, hc in hidden
                        if (hr, hc) not in self.game.flags
                    )

                # Regra de Satisfação: flags == número → ocultos são seguros
                if n_flags == num:
                    safe_moves.extend(hidden)

        if safe_moves:
            return self.reveal_cell(*safe_moves[0])

        if bomb_moves:
            return self.toggle_flag(*bomb_moves[0])

        # Chute aleatório quando não há certeza
        all_hidden = [
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if self.is_valid_hidden(r, c)
        ]
        if all_hidden:
            return self.reveal_cell(*random.choice(all_hidden))

        return False
