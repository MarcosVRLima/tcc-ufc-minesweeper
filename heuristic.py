# heuristic.py
"""
HeuristicSolver (avançado) — Solver por dedução lógica com fallback probabilístico.

FILOSOFIA (importante para o TCC):
────────────────────────────────────
Este solver representa o polo oposto do ProbabilisticSolver. Ele nunca chuta
enquanto houver uma dedução lógica possível. Só recorre à probabilidade quando
o estado do tabuleiro é genuinamente ambíguo (sem certezas deduzíveis).

Hierarquia de decisão:
  1. Regras básicas (Saturação e Satisfação) — O(n) células da fronteira
  2. Lógica de subconjuntos entre pares de células vizinhas — O(n²)
  3. Padrões de borda conhecidos (1-2-1, 1-2-2-1) — O(n) borda
  4. Fallback probabilístico (fronteira > interior) — quando não há certeza

Correções aplicadas vs versão anterior:
  - Guard: mines_needed < 0 → skipa o par (evita match acidental em estado inválido)
  - Padrão 1-2-1 e 1-2-2-1 na borda adicionados como Fase 3
  - Fallback probabilístico prefere fronteira antes de células isoladas
"""

import random
from probability_calculator import ProbabilityCalculator
from solvers import BaseSolver, DIRECTIONS


class HeuristicSolver(BaseSolver):

    def __init__(self, game):
        super().__init__(game)
        self.known_mines: set[tuple[int, int]] = set()
        self.known_safe:  set[tuple[int, int]] = set()

    def make_move(self) -> bool:
        self.known_mines.clear()
        self.known_safe.clear()

        # Fase 1 + 2 + 3: lógica dedutiva
        if self._solve_logic():
            return True

        # Fase 4: fallback probabilístico
        return self._make_probability_guess()

    # ==================================================================
    # FASE 1-3: DEDUÇÃO LÓGICA
    # ==================================================================

    def _solve_logic(self) -> bool:
        border = self._get_border_cells()

        if not border:
            return self._random_start()

        # Fase 1: Regras básicas (Saturação / Satisfação)
        for r, c in border:
            if self._apply_basic_rules(r, c):
                return True

        # Fase 2: Lógica de subconjuntos entre pares de vizinhos
        for r1, c1 in border:
            for r2, c2 in self._get_neighboring_numbered_cells(r1, c1):
                if self._apply_set_logic(r1, c1, r2, c2):
                    return True

        # Fase 3: Padrões clássicos de borda (1-2-1 / 1-2-2-1)
        if self._apply_border_patterns():
            return True

        return False

    # ------------------------------------------------------------------
    # Fase 1: Regras Básicas
    # ------------------------------------------------------------------

    def _apply_basic_rules(self, r: int, c: int) -> bool:
        """
        Saturação: hidden + flags == num  → todos os hidden são minas.
        Satisfação: flags == num           → todos os hidden são seguros.
        """
        num    = self.get_cell_number(r, c)
        hidden = self.get_adjacent_hidden(r, c)
        flags  = self.count_adjacent_flags(r, c)

        if not hidden:
            return False

        # Satisfação: todas as minas já sinalizadas → ocultos são seguros
        if flags == num:
            return self.reveal_cell(*hidden[0])

        # Saturação: ocultos restantes são todos minas
        if len(hidden) + flags == num:
            return self.toggle_flag(*hidden[0])

        return False

    # ------------------------------------------------------------------
    # Fase 2: Lógica de Subconjuntos
    # ------------------------------------------------------------------

    def _apply_set_logic(self, r1: int, c1: int, r2: int, c2: int) -> bool:
        """
        Compara dois conjuntos de células ocultas adjacentes a (r1,c1) e (r2,c2).

        Se hidden1 ⊆ hidden2:
          - mines_needed1 == mines_needed2 → diff é SEGURO
          - mines_needed2 - mines_needed1 == |diff| → diff são MINAS

        Exemplo clássico:
          A precisa de 1 mina em {X, Y}
          B precisa de 1 mina em {X, Y, Z}
          Como A ⊆ B e as contagens são iguais → Z é seguro.
        """
        num1    = self.get_cell_number(r1, c1)
        num2    = self.get_cell_number(r2, c2)
        flags1  = self.count_adjacent_flags(r1, c1)
        flags2  = self.count_adjacent_flags(r2, c2)
        hidden1 = set(self.get_adjacent_hidden(r1, c1))
        hidden2 = set(self.get_adjacent_hidden(r2, c2))

        if not hidden1 or not hidden2:
            return False

        mines1 = num1 - flags1
        mines2 = num2 - flags2

        # GUARD: estado inválido (mais flags que o número permite)
        if mines1 < 0 or mines2 < 0:
            return False

        # hidden1 ⊆ hidden2
        if hidden1.issubset(hidden2):
            diff = hidden2 - hidden1
            if not diff:
                return False
            if mines1 == mines2:
                # Diff é seguro
                return self.reveal_cell(*diff.pop())
            if mines2 - mines1 == len(diff):
                # Diff são todas minas
                return self.toggle_flag(*diff.pop())

        # hidden2 ⊆ hidden1 (inverso)
        if hidden2.issubset(hidden1):
            diff = hidden1 - hidden2
            if not diff:
                return False
            if mines2 == mines1:
                return self.reveal_cell(*diff.pop())
            if mines1 - mines2 == len(diff):
                return self.toggle_flag(*diff.pop())

        return False

    # ------------------------------------------------------------------
    # Fase 3: Padrões Clássicos de Borda
    # ------------------------------------------------------------------

    def _apply_border_patterns(self) -> bool:
        """
        Detecta padrões 1-2-1 e 1-2-2-1 em bordas do tabuleiro.

        Esses padrões NÃO são cobertos pela lógica de subconjuntos entre
        vizinhos diretos porque as células âncora (os '1' nas pontas)
        não são vizinhas entre si.

        Padrão 1-2-1 (horizontal, borda superior/inferior):
          ? ? ? ? ?
          1 2 2 2 1   ← linha na borda
          (sem células abaixo / acima)

        Nesse caso os '1' das pontas forçam as minas nos cantos,
        satisfazendo os '2' do meio — as 3 células centrais do topo são
        SEGURAS.

        Padrão 1-2-2-1 (horizontal, borda):
          ? ? ? ? ? ?
          1 2 2 2 2 1
          → as 4 células internas do topo são SEGURAS.
        """
        rows, cols = self.game.rows, self.game.cols
        acted = False

        # Varre bordas horizontais (linha 0 e linha rows-1)
        for border_row, hidden_row in [(0, -1), (rows - 1, rows)]:
            if not (0 <= hidden_row < rows):
                # hidden_row fora do tabuleiro: as ocultas estão do outro lado
                hidden_row = 1 if border_row == 0 else rows - 2

            for c in range(cols - 2):
                acted = self._check_121_horizontal(border_row, hidden_row, c) or acted
                if acted:
                    return True

        # Varre bordas verticais (coluna 0 e coluna cols-1)
        for border_col, hidden_col in [(0, -1), (cols - 1, cols)]:
            if not (0 <= hidden_col < cols):
                hidden_col = 1 if border_col == 0 else cols - 2

            for r in range(rows - 2):
                acted = self._check_121_vertical(border_col, hidden_col, r) or acted
                if acted:
                    return True

        return False

    def _check_121_horizontal(self, num_row: int, hid_row: int, c: int) -> bool:
        """
        Verifica o padrão 1-2-1 horizontal começando na coluna c.

        Configuração esperada (num_row é a linha com números):
          hid_row: [oculta_c] [oculta_c+1] [oculta_c+2]
          num_row: [    1    ] [    2      ] [    1     ]
        """
        if not (0 <= hid_row < self.game.rows):
            return False

        # Os três números devem ser 1, 2, 1
        n_left   = self.get_cell_number(num_row, c)
        n_center = self.get_cell_number(num_row, c + 1)
        n_right  = self.get_cell_number(num_row, c + 2)

        if not (n_left == 1 and n_center == 2 and n_right == 1):
            return False

        # Nenhum dos três pode já ter flags para não distorcer o padrão
        if (self.count_adjacent_flags(num_row, c) > 0 or
                self.count_adjacent_flags(num_row, c + 1) > 0 or
                self.count_adjacent_flags(num_row, c + 2) > 0):
            return False

        # As células ocultas devem existir e estar ocultas
        if not (self.is_valid_hidden(hid_row, c) and
                self.is_valid_hidden(hid_row, c + 1) and
                self.is_valid_hidden(hid_row, c + 2)):
            return False

        # Padrão confirmado: célula do meio é segura
        return self.reveal_cell(hid_row, c + 1)

    def _check_121_vertical(self, num_col: int, hid_col: int, r: int) -> bool:
        """Versão vertical do padrão 1-2-1."""
        if not (0 <= hid_col < self.game.cols):
            return False

        n_top    = self.get_cell_number(r,     num_col)
        n_center = self.get_cell_number(r + 1, num_col)
        n_bottom = self.get_cell_number(r + 2, num_col)

        if not (n_top == 1 and n_center == 2 and n_bottom == 1):
            return False

        if (self.count_adjacent_flags(r,     num_col) > 0 or
                self.count_adjacent_flags(r + 1, num_col) > 0 or
                self.count_adjacent_flags(r + 2, num_col) > 0):
            return False

        if not (self.is_valid_hidden(r,     hid_col) and
                self.is_valid_hidden(r + 1, hid_col) and
                self.is_valid_hidden(r + 2, hid_col)):
            return False

        return self.reveal_cell(r + 1, hid_col)

    # ==================================================================
    # FASE 4: FALLBACK PROBABILÍSTICO
    # ==================================================================

    def _make_probability_guess(self) -> bool:
        """
        Quando não há dedução possível, chuta na célula de menor P(bomba).

        Preferência de candidatas:
          1. Fronteira (vizinhas de células numeradas reveladas) — evidência local
          2. Interior (sem vizinhos revelados) — apenas prob global

        Dentro de cada grupo, ordena por probabilidade crescente.
        """
        frontier: list[tuple[tuple[int, int], float]] = []
        interior: list[tuple[tuple[int, int], float]] = []

        for r in range(self.game.rows):
            for c in range(self.game.cols):
                if not self.is_valid_hidden(r, c):
                    continue
                prob = ProbabilityCalculator.calculate_cell_probability(self.game, r, c)
                cell_entry = ((r, c), prob)
                if any(
                    self.game.revealed[nr][nc] and self.game.board[nr][nc].isdigit()
                    for nr, nc in self.get_adjacent(r, c)
                ):
                    frontier.append(cell_entry)
                else:
                    interior.append(cell_entry)

        candidates = frontier if frontier else interior
        if not candidates:
            return False

        candidates.sort(key=lambda x: x[1])
        best_cell, _ = candidates[0]
        return self.reveal_cell(*best_cell)

    # ==================================================================
    # UTILITÁRIOS
    # ==================================================================

    def _random_start(self) -> bool:
        """Primeira jogada: prefere cantos (menor vizinhança = menor risco)."""
        rows, cols = self.game.rows, self.game.cols
        corners = [(0, 0), (0, cols - 1), (rows - 1, 0), (rows - 1, cols - 1)]
        random.shuffle(corners)
        for r, c in corners:
            if self.is_valid_hidden(r, c):
                return self.reveal_cell(r, c)

        # Fallback: qualquer oculta
        for r in range(rows):
            for c in range(cols):
                if self.is_valid_hidden(r, c):
                    return self.reveal_cell(r, c)
        return False

    def _get_border_cells(self) -> list[tuple[int, int]]:
        """Células reveladas com número que têm ao menos um vizinho oculto."""
        return [
            (r, c)
            for r in range(self.game.rows)
            for c in range(self.game.cols)
            if self.get_cell_number(r, c) != -1 and self.get_adjacent_hidden(r, c)
        ]

    def _get_neighboring_numbered_cells(self, r: int, c: int) -> list[tuple[int, int]]:
        """Vizinhos diretos de (r, c) que são números revelados."""
        return [
            (nr, nc) for nr, nc in self.get_adjacent(r, c)
            if self.get_cell_number(nr, nc) != -1
        ]
