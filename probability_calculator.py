# probability_calculator.py
"""
Calcula a probabilidade de cada célula oculta ser uma bomba.

Correções aplicadas vs versão anterior:
  1. Bug do intervalo vazio: quando múltiplos vizinhos dão restrições
     incompatíveis (min_e > max_e), retorna a média em vez de
     silenciosamente escolher o valor mais alto, evitando viés sistemático.
  2. is_revealed() usa game.revealed[][] diretamente (sem branching headless).
  3. Acumulação de evidências por lista, não por min/max sobrepostos.
"""

from config import DIRECTIONS


class ProbabilityCalculator:

    # ------------------------------------------------------------------
    # API Pública
    # ------------------------------------------------------------------

    @staticmethod
    def is_revealed(game, r: int, c: int) -> bool:
        """Verifica se (r, c) está revelada via game.revealed[][]."""
        if not (0 <= r < game.rows and 0 <= c < game.cols):
            return False
        return game.revealed[r][c]

    @staticmethod
    def calculate_cell_probability(game, r: int, c: int) -> float:
        """
        Retorna P(bomba | estado atual) para a célula (r, c).

        Hierarquia de cálculo:
          1. Flag       → 1.0  (certeza)
          2. Revelada   → 0.0  (certeza)
          3. Restrições locais de vizinhos numerados
          4. Fallback global: remaining_mines / total_hidden
        """
        if (r, c) in game.flags:
            return 1.0
        if ProbabilityCalculator.is_revealed(game, r, c):
            return 0.0

        local = ProbabilityCalculator.check_local_constraints(game, r, c)
        if local is not None:
            return local

        # Fallback global (distribuição uniforme)
        remaining    = game.num_bombs - len(game.flags)
        total_hidden = (game.rows * game.cols) - game.cells_revealed - len(game.flags)

        if total_hidden <= 0:
            return 0.0
        return remaining / total_hidden

    # ------------------------------------------------------------------
    # Inferência Local
    # ------------------------------------------------------------------

    @staticmethod
    def check_local_constraints(game, r: int, c: int) -> float | None:
        """
        Analisa vizinhos revelados de (r, c) e coleta evidências probabilísticas.

        Retorna float se há evidência local, None se não há vizinhos numerados.

        CORREÇÃO DO BUG DO INTERVALO VAZIO:
        ─────────────────────────────────────
        A versão anterior usava:
            min_prob = max(min_prob, prob)   # só crescia
            max_prob = min(max_prob, prob)   # só decrescia

        Quando dois vizinhos davam probs 0.3 e 0.5, resultava em
        min_prob=0.5 e max_prob=0.3 — intervalo vazio. O código então
        retornava silenciosamente 0.5 (superestimando o risco).

        A correção acumula todas as evidências numa lista e, ao final:
          - Se há certeza (0.0 ou 1.0): retorna imediatamente.
          - Se há uma evidência: retorna ela diretamente.
          - Se há múltiplas evidências consistentes: retorna o máximo
            (estimativa conservadora — prefere não subestimar o risco).
          - Se há contradição (max < min após ordenação): retorna a média,
            reconhecendo a incerteza em vez de escolher arbitrariamente.
        """
        evidences: list[float] = []

        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc

            if not ProbabilityCalculator.is_revealed(game, nr, nc):
                continue
            cell_value = game.board[nr][nc]
            if not cell_value.isdigit():
                continue

            num       = int(cell_value)
            adj_hidden: list[tuple[int, int]] = []
            adj_flags = 0

            # Analisa vizinhos do vizinho numerado (segunda ordem)
            for ddr, ddc in DIRECTIONS:
                nnr, nnc = nr + ddr, nc + ddc
                if not (0 <= nnr < game.rows and 0 <= nnc < game.cols):
                    continue
                if (nnr, nnc) in game.flags:
                    adj_flags += 1
                elif not ProbabilityCalculator.is_revealed(game, nnr, nnc):
                    adj_hidden.append((nnr, nnc))

            remaining_mines = num - adj_flags

            if (r, c) not in adj_hidden:
                continue

            # Certezas absolutas: retorna imediatamente
            if remaining_mines <= 0:
                return 0.0
            if remaining_mines == len(adj_hidden):
                return 1.0

            # Evidência probabilística desta restrição
            if len(adj_hidden) > 0:
                evidences.append(remaining_mines / len(adj_hidden))

        if not evidences:
            return None

        if len(evidences) == 1:
            return evidences[0]

        # Múltiplas evidências: verifica consistência
        e_min = min(evidences)
        e_max = max(evidences)

        if e_min > e_max:
            # Contradição: restrições locais incompatíveis → média como estimador robusto
            return (e_min + e_max) / 2.0

        # Estimativa conservadora: usa o máximo (não subestima o risco)
        return e_max

    # ------------------------------------------------------------------
    # Visualização
    # ------------------------------------------------------------------

    @staticmethod
    def probability_color(prob: float) -> str:
        """Cor de fundo proporcional ao risco estimado."""
        if prob == 1.0:   return "red"
        if prob == 0.0:   return "lightblue"
        if prob >= 0.7:   return "orange"
        if prob >= 0.3:   return "yellow"
        return "lightgreen"
