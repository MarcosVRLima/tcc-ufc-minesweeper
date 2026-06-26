# simulation_runner.py
"""
SimulationRunner: executa N partidas headless e coleta métricas.

Responsabilidades:
  - Instanciar GameEngine (sem UI)
  - Conectar o solver escolhido
  - Rodar até game_over ou limite de movimentos
  - Retornar métricas brutas (success, accuracy, time)
  - run_parallel(): versão multiprocessing para 10k runs rápidos

NÃO conhece tkinter, matplotlib nem report_generator.
"""

import time
from multiprocessing import Pool, cpu_count
from game_engine import GameEngine
from config import DIFFICULTY_SETTINGS


# ---------------------------------------------------------------------------
# Worker de nível de módulo — obrigatório para pickle no Windows
# ---------------------------------------------------------------------------
def _worker(args):
    """
    Executa uma única partida. Função no topo do módulo para ser
    serializável pelo multiprocessing no Windows (sem lambda/closures).

    args = (solver_class, solver_kwargs, rows, cols, bombs, max_moves)
    """
    solver_class, solver_kwargs, rows, cols, bombs, max_moves = args

    engine = GameEngine(rows, cols, bombs)
    start  = engine.get_safe_start()
    if start:
        engine.reveal(*start)

    solver = solver_class(engine, **solver_kwargs)

    t0    = time.time()
    moves = 0
    while not engine.game_over_flag and moves < max_moves:
        if not solver.make_move():
            break
        moves += 1
    elapsed = time.time() - t0

    success       = engine.won
    correct_flags = sum(1 for pos in engine.flags if pos in engine.bomb_positions)
    accuracy      = correct_flags / bombs if bombs > 0 else 0.0

    return success, accuracy, elapsed


class SimulationRunner:
    """
    Encapsula a lógica de simulação em batch.

    Parâmetros:
      solver_class  — classe do solver (subclasse de BaseSolver)
      solver_kwargs — kwargs extras passados ao construtor do solver
    """

    MAX_MOVES = 2_000   # Teto de segurança por partida

    def __init__(self, solver_class, solver_kwargs: dict | None = None):
        self.solver_class  = solver_class
        self.solver_kwargs = solver_kwargs or {}

    # ------------------------------------------------------------------
    # API Pública
    # ------------------------------------------------------------------

    def run(
        self,
        difficulty: str,
        n: int,
        progress_callback=None,
    ) -> dict[str, list]:
        """
        Executa n simulações sequencialmente (usado pela UI via root.after).

        Para 10k runs rápidos use run_parallel().
        """
        rows, cols, bombs = DIFFICULTY_SETTINGS[difficulty]
        results: dict[str, list] = {'success': [], 'accuracy': [], 'time': []}

        for i in range(n):
            success, accuracy, elapsed = self._run_one(rows, cols, bombs)
            results['success'].append(success)
            results['accuracy'].append(accuracy)
            results['time'].append(elapsed)

            if progress_callback:
                progress_callback(i + 1, n)

        return results

    def run_parallel(
        self,
        difficulty: str,
        n: int,
        n_workers: int | None = None,
        progress_callback=None,
        chunk_size: int = 100,
    ) -> dict[str, list]:
        """
        Executa n simulações em paralelo usando multiprocessing.

        Divide o trabalho em chunks para permitir atualização de progresso.

        Args:
          difficulty        — chave de DIFFICULTY_SETTINGS
          n                 — número de partidas (ex: 10_000)
          n_workers         — processos (padrão: cpu_count - 1)
          progress_callback — callable(done: int, total: int) opcional
                              chamado após cada chunk concluído
          chunk_size        — partidas por chunk (granularidade do progresso)

        Retorna dict com listas paralelas: 'success', 'accuracy', 'time'
        """
        rows, cols, bombs = DIFFICULTY_SETTINGS[difficulty]
        workers = n_workers or max(1, cpu_count() - 1)

        # Monta lista de args — cada item é uma partida independente
        task_args = [
            (self.solver_class, self.solver_kwargs, rows, cols, bombs, self.MAX_MOVES)
            for _ in range(n)
        ]

        results: dict[str, list] = {'success': [], 'accuracy': [], 'time': []}
        done = 0

        with Pool(processes=workers) as pool:
            # imap_unordered: retorna resultados conforme ficam prontos
            # chunksize interno do Pool (diferente do chunk_size de progresso)
            it = pool.imap_unordered(_worker, task_args, chunksize=10)

            for success, accuracy, elapsed in it:
                results['success'].append(success)
                results['accuracy'].append(accuracy)
                results['time'].append(elapsed)

                done += 1
                if progress_callback and done % chunk_size == 0:
                    progress_callback(done, n)

        # Garante callback final
        if progress_callback:
            progress_callback(n, n)

        return results

    def run_one_for_difficulty(self, difficulty: str) -> tuple[bool, float, float]:
        """Atalho para rodar uma única partida."""
        rows, cols, bombs = DIFFICULTY_SETTINGS[difficulty]
        return self._run_one(rows, cols, bombs)

    # ------------------------------------------------------------------
    # Lógica Interna
    # ------------------------------------------------------------------

    def _run_one(self, rows: int, cols: int, bombs: int) -> tuple[bool, float, float]:
        """
        Executa uma única partida headless.

        Retorna (success, accuracy, elapsed_seconds).
        """
        engine = GameEngine(rows, cols, bombs)

        # Revela posição inicial segura antes de passar para o solver
        start = engine.get_safe_start()
        if start:
            engine.reveal(*start)

        solver = self.solver_class(engine, **self.solver_kwargs)

        t0    = time.time()
        moves = 0

        while not engine.game_over_flag and moves < self.MAX_MOVES:
            if not solver.make_move():
                break
            moves += 1

        elapsed = time.time() - t0

        # Vitória: todas as células seguras reveladas e sem explosão
        success = engine.won

        # Acurácia: proporção de flags que apontam para bombas reais
        correct_flags = sum(1 for pos in engine.flags if pos in engine.bomb_positions)
        accuracy      = correct_flags / bombs if bombs > 0 else 0.0

        return success, accuracy, elapsed