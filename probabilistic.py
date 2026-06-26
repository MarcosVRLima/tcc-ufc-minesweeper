# probabilistic.py
"""
ProbabilisticSolver — Solver puramente estatístico.

FILOSOFIA (importante para o TCC):
────────────────────────────────────
Este solver representa a hipótese: "O quão longe conseguimos chegar usando
APENAS probabilidade, sem raciocínio lógico simbólico?"

Dois passos por turno, ambos guiados exclusivamente por P(bomba):

  1. FLAGGING (prob == 1.0):
     Marca todas as células com certeza absoluta de bomba.
     Isso NÃO é dedução lógica — é atualização do estado informacional.
     Sem essa etapa, o ProbabilityCalculator daria estimativas distorcidas
     para as células vizinhas nas rodadas seguintes, pois continuaria
     contando bombas confirmadas como "incertezas".
     É o equivalente ao belief update bayesiano: nova evidência (P=1.0)
     deve propagar pelo sistema antes do próximo cálculo.

  2. REVEAL (prob mínima):
     Revela a célula de menor P(bomba) dentre todas as ocultas não-flagadas.
     Prefere células na FRONTEIRA (vizinhas de reveladas numeradas) pois
     sua probabilidade vem de evidência local real — não do fallback global.
     Células com prob == 0.0 são naturalmente escolhidas aqui (min == 0).

O que este solver NÃO faz (e o Heurístico faz):
  - Não aplica regras de Saturação/Satisfação explicitamente.
  - Não compara conjuntos de células (lógica de subconjuntos).
  - Não reconhece padrões de borda (1-2-1).
  Em resumo: não raciocina sobre o tabuleiro, apenas calcula e age.
"""

from itertools import product
from probability_calculator import ProbabilityCalculator
from solvers import BaseSolver


class ProbabilisticSolver(BaseSolver):

    def make_move(self) -> bool:
        """
        Executa um turno completo:
          1. Flaga todas as bombas certas (prob == 1.0) — atualiza o estado
          2. Revela a célula de menor probabilidade
        """
        # Passo 1: Flagging — necessário para manter probabilidades consistentes
        if self._flag_certain_bombs():
            return True

        # Passo 2: Reveal — escolha guiada puramente pela probabilidade
        return self._reveal_safest_cell()

    # ------------------------------------------------------------------
    # Passo 1: Flagging de Certezas
    # ------------------------------------------------------------------

    def _flag_certain_bombs(self) -> bool:
        """
        Marca UMA célula com prob == 1.0 como bomba.

        Por que apenas uma por turno?
        Para que o ProbabilityCalculator recalcule as probabilidades
        vizinhas após cada nova flag — a propagação é incremental.
        Se flagarmos tudo de uma vez antes de recalcular, podemos
        perder atualizações em cascata.
        """
        for r, c in product(range(self.game.rows), range(self.game.cols)):
            if not self.is_valid_hidden(r, c):
                continue
            prob = ProbabilityCalculator.calculate_cell_probability(self.game, r, c)
            if prob == 1.0:
                return self.toggle_flag(r, c)
        return False

    # ------------------------------------------------------------------
    # Passo 2: Reveal da Célula mais Segura
    # ------------------------------------------------------------------

    def _reveal_safest_cell(self) -> bool:
        """
        Revela a célula oculta de menor P(bomba).

        Desempate por tipo de candidata:
          1. FRONTEIRA: vizinha de célula revelada numerada.
             Sua probabilidade vem de evidência local (mais confiável).
          2. INTERIOR: sem vizinhos revelados.
             Sua probabilidade é apenas o fallback global uniforme
             (menos informativo — evitamos até esgotar a fronteira).

        Nota: se a menor prob for 0.0 (certeza de segurança), essa célula
        é naturalmente escolhida aqui — sem precisar de um passo especial.
        Isso é diferente do heurístico, que busca explicitamente por 0.0
        via raciocínio lógico de satisfação/saturação.
        """
        frontier: list[tuple[tuple[int, int], float]] = []
        interior: list[tuple[tuple[int, int], float]] = []

        for r, c in product(range(self.game.rows), range(self.game.cols)):
            if not self.is_valid_hidden(r, c):
                continue

            prob = ProbabilityCalculator.calculate_cell_probability(self.game, r, c)

            if self._is_frontier(r, c):
                frontier.append(((r, c), prob))
            else:
                interior.append(((r, c), prob))

        # Prefere fronteira; recorre ao interior só se não houver candidatas
        candidates = frontier if frontier else interior

        if not candidates:
            return False

        best_cell, _ = min(candidates, key=lambda x: x[1])
        return self.reveal_cell(*best_cell)

    # ------------------------------------------------------------------
    # Utilitário
    # ------------------------------------------------------------------

    def _is_frontier(self, r: int, c: int) -> bool:
        """True se (r, c) tem ao menos um vizinho revelado com número."""
        return any(
            self.game.revealed[nr][nc] and self.game.board[nr][nc].isdigit()
            for nr, nc in self.get_adjacent(r, c)
        )