# game_ui.py
"""
GameUI: camada visual do Campo Minado.

Responsabilidades:
  - Menu inicial (seleção de dificuldade e solver)
  - Construção do grid de botões Tkinter
  - Sincronização GameEngine → botões (_sync_buttons)
  - Captura de eventos do jogador (clique, flag, duplo-clique)
  - Loop do solver visual (auto_solve_loop)
  - Janela de probabilidades
  - Disparo de simulações (delega ao SimulationRunner + ReportGenerator)

NÃO contém lógica de jogo — apenas reflete e delega ao GameEngine.
"""

import time
import tkinter as tk
from tkinter import ttk, messagebox
from itertools import product

from game_engine import GameEngine
from probability_calculator import ProbabilityCalculator
from config import DIFFICULTY_SETTINGS, VISUAL_SOLVER_DELAY, UI_FONT, NUMBER_COLORS, SIMULATION_COUNT


class GameUI:
    """
    Camada visual completa do jogo.

    Parâmetros:
      root           — janela Tk raiz
      solver_methods — dict {"Nome Legível": "chave_interna" | None}
    """

    def __init__(self, root: tk.Tk, solver_methods: dict):
        self.root           = root
        self.solver_methods = solver_methods

        self.engine:          GameEngine | None = None
        self.buttons:         list[list] | None = None
        self.solver                             = None
        self.solver_after_id: str | None        = None
        self.solver_paused:   bool              = False
        self.probability_window                 = None
        self.probability_labels                 = None

        # Vars de estado para acessar em callbacks
        self._current_difficulty:  str = ""
        self._current_solver_name: str = ""

        self.root.bind("<Configure>", self._sync_prob_window_position)
        self.show_menu()

    # ==================================================================
    # MENU
    # ==================================================================

    def show_menu(self) -> None:
        self._clear_root()
        if self.probability_window:
            self.probability_window.destroy()
            self.probability_window = None

        frame = tk.Frame(self.root)
        frame.pack(pady=20)

        tk.Label(frame, text="Campo Minado", font=("Arial", 16, "bold")).pack(pady=10)

        sel = tk.Frame(frame)
        sel.pack(pady=15)

        tk.Label(sel, text="Método:").grid(row=0, column=0, padx=5, sticky="e")
        self.method_var = tk.StringVar(value="Manual")
        tk.OptionMenu(sel, self.method_var, *self.solver_methods.keys()).grid(
            row=0, column=1, padx=5, sticky="w"
        )

        tk.Label(sel, text="Dificuldade:").grid(row=1, column=0, padx=5, sticky="e")
        self.difficulty_var = tk.StringVar(value="Fácil")
        tk.OptionMenu(sel, self.difficulty_var, *DIFFICULTY_SETTINGS.keys()).grid(
            row=1, column=1, padx=5, sticky="w"
        )

        btn_row = tk.Frame(frame)
        btn_row.pack(pady=10)
        tk.Button(
            btn_row, text="Jogar (Visual)", command=self._start_visual,
            font=("Arial", 12), bg="#4CAF50", fg="white",
        ).pack(side="left", padx=10)
        tk.Button(
            btn_row, text="Simular (Acurácia)", command=self._start_simulation,
            font=("Arial", 12), bg="#2196F3", fg="white",
        ).pack(side="left", padx=10)

    # ==================================================================
    # JOGO VISUAL
    # ==================================================================

    def _start_visual(self) -> None:
        difficulty    = self.difficulty_var.get()
        method_key    = self.method_var.get()
        solver_method = self.solver_methods[method_key]
        self._launch_game(difficulty, solver_method)

    def _launch_game(self, difficulty: str, solver_method: str | None) -> None:
        rows, cols, bombs = DIFFICULTY_SETTINGS[difficulty]

        self.engine             = GameEngine(rows, cols, bombs)
        self.solver             = None
        self.solver_after_id    = None
        self.solver_paused      = False
        self._current_difficulty  = difficulty
        self._current_solver_name = solver_method or ""

        self._clear_root()
        self._build_toolbar(solver_method)
        self._build_grid()
        self._sync_buttons()

        self.start_time = time.time()
        self._update_timer()

        if solver_method:
            self._init_solver(solver_method)

    # ------------------------------------------------------------------
    # Construção da UI
    # ------------------------------------------------------------------

    def _build_toolbar(self, solver_method: str | None) -> None:
        tb = tk.Frame(self.root)
        tb.grid(row=0, column=0, sticky="ew")

        self.timer_label = tk.Label(tb, text="Tempo: 0s", font=("Arial", 12))
        self.timer_label.pack(side="left", padx=10)

        self.info_label = tk.Label(
            tb, text=f"Bombas: {self.engine.num_bombs}", font=("Arial", 12)
        )
        self.info_label.pack(side="left", padx=10)

        self.toggle_prob_btn = tk.Button(
            tb, text="Mostrar Probabilidades", command=self._toggle_prob_window
        )
        self.toggle_prob_btn.pack(side="right", padx=10)

        if solver_method:
            self.pause_btn = tk.Button(
                tb, text="Pause Solver", command=self._toggle_pause
            )
            self.pause_btn.pack(side="right", padx=10)

    def _build_grid(self) -> None:
        rows, cols = self.engine.rows, self.engine.cols
        self.buttons = [[None] * cols for _ in range(rows)]

        frame = tk.Frame(self.root, padx=20, pady=20)
        frame.grid(row=1, column=0)

        border = tk.Frame(frame, relief="solid", borderwidth=2)
        border.pack(fill="both", expand=True)

        for r in range(rows): border.rowconfigure(r, weight=1)
        for c in range(cols): border.columnconfigure(c, weight=1)

        for r, c in product(range(rows), range(cols)):
            btn = tk.Button(border, width=4, height=2, font=UI_FONT)
            btn.config(command=lambda r=r, c=c: self._on_click(r, c))
            btn.bind("<Button-3>",  lambda e, r=r, c=c: self._on_right_click(r, c))
            btn.bind("<Double-1>",  lambda e, r=r, c=c: self._on_double_click(r, c))
            btn.grid(row=r, column=c, padx=1, pady=1, sticky="nsew")
            self.buttons[r][c] = btn

    # ==================================================================
    # SINCRONIZAÇÃO ENGINE → BOTÕES
    # ==================================================================

    def _sync_buttons(self) -> None:
        """Atualiza todos os botões para refletir o estado atual do engine."""
        for r, c in product(range(self.engine.rows), range(self.engine.cols)):
            self._sync_cell(r, c)
        self._update_info_label()

    def _sync_cell(self, r: int, c: int) -> None:
        """Sincroniza um único botão com o estado do engine."""
        btn = self.buttons[r][c]

        if (r, c) in self.engine.flags:
            btn.config(
                text="🚩", bg="lightyellow", fg="red",
                state="normal", relief=tk.RAISED, font=UI_FONT,
            )
        elif self.engine.revealed[r][c]:
            val = self.engine.board[r][c]
            if val.isdigit():
                color = NUMBER_COLORS.get(int(val), "black")
                btn.config(
                    text=val, bg="lightgrey", fg=color,
                    disabledforeground=color, state="disabled",
                    relief=tk.SUNKEN, font=UI_FONT,
                )
            else:
                btn.config(
                    text="", bg="lightgrey", state="disabled",
                    relief=tk.SUNKEN, font=UI_FONT,
                )
        else:
            btn.config(
                text="", bg="SystemButtonFace", fg="black",
                state="normal", relief=tk.RAISED, font=UI_FONT,
            )

    # ==================================================================
    # INTERAÇÃO DO JOGADOR
    # ==================================================================

    def _on_click(self, r: int, c: int) -> None:
        if self.engine.game_over_flag:
            return
        result = self.engine.reveal(r, c)
        self._sync_buttons()
        self._update_prob_grid()

        if result == 'bomb':
            self.buttons[r][c].config(text="💣", bg="red", state="disabled", font=UI_FONT)
            self._show_all_bombs()
            self._handle_game_over(won=False)
        elif result == 'won':
            self._handle_game_over(won=True)

    def _on_right_click(self, r: int, c: int) -> None:
        if self.engine.game_over_flag:
            return
        self.engine.toggle_flag(r, c)
        self._sync_buttons()
        self._update_prob_grid()

    def _on_double_click(self, r: int, c: int) -> None:
        if self.engine.game_over_flag:
            return
        results = self.engine.chord_reveal(r, c)
        self._sync_buttons()
        self._update_prob_grid()

        if 'bomb' in results:
            self._show_all_bombs()
            self._handle_game_over(won=False)
        elif 'won' in results:
            self._handle_game_over(won=True)

    # ==================================================================
    # SOLVERS
    # ==================================================================

    def _init_solver(self, solver_method: str) -> None:
        solver_cls, kwargs = self._resolve_solver(solver_method)
        if not solver_cls:
            return

        self.solver = solver_cls(self.engine, **kwargs)

        # Revela posição inicial antes de começar o solver
        start = self.engine.get_safe_start()
        if start:
            self.engine.reveal(*start)
            self._sync_buttons()

        # Abre janela de probabilidades automaticamente para solvers
        if not self.probability_window:
            self._create_prob_window()
            self.toggle_prob_btn.config(text="Ocultar Probabilidades")

        self._solve_loop()

    def _resolve_solver(self, method_key: str) -> tuple:
        """Resolve nome de método para (classe, kwargs). Retorna (None, {}) se falhar."""
        if method_key == "heuristic":
            from heuristic import HeuristicSolver
            return HeuristicSolver, {}

        if method_key == "probabilistic":
            from probabilistic import ProbabilisticSolver
            return ProbabilisticSolver, {}

        if method_key == "qlearning":
            try:
                from qlearning_solver import QLearningSolver
                return QLearningSolver, {
                    "epsilon":    0.05,
                    "model_file": f"q_table_{self._current_difficulty}.pkl",
                }
            except ImportError:
                messagebox.showerror("Erro", "qlearning_solver.py não encontrado.")
                return None, {}

        if method_key == "supervised":
            try:
                from supervised_solver import CNNSolver
                return CNNSolver, {"model_path": "cnn_model.pth"}
            except ImportError:
                messagebox.showerror("Erro", "supervised_solver.py não encontrado.")
                return None, {}

        if method_key == "genetic":
            try:
                from genetic_solver import GeneticSolver
                return GeneticSolver, {"genes": [5.0, -1.0, 0.5, 0.1]}
            except ImportError:
                messagebox.showerror("Erro", "genetic_solver.py não encontrado.")
                return None, {}

        if method_key == "neuro":
            try:
                import pickle
                from neuro_solver import NeuroSolver
                with open("neuro_winner.pkl", "rb") as f:
                    weights = pickle.load(f)
                return NeuroSolver, {"weights": weights}
            except FileNotFoundError:
                messagebox.showerror("Erro", "neuro_winner.pkl não encontrado.\nRode train_neuro.py primeiro.")
                return None, {}
            except ImportError:
                messagebox.showerror("Erro", "neuro_solver.py não encontrado.")
                return None, {}

        return None, {}

    def _solve_loop(self) -> None:
        """Executa um passo do solver e agenda o próximo."""
        if self.solver_paused or self.engine.game_over_flag:
            return

        if self.solver and self.solver.make_move():
            self._sync_buttons()
            self._update_prob_grid()

            if self.engine.game_over_flag:
                if not self.engine.won:
                    self._show_all_bombs()
                self._handle_game_over(won=self.engine.won)
                return

            self.solver_after_id = self.root.after(VISUAL_SOLVER_DELAY, self._solve_loop)

    def _toggle_pause(self) -> None:
        self.solver_paused = not self.solver_paused
        self.pause_btn.config(
            text="Resume Solver" if self.solver_paused else "Pause Solver"
        )
        if self.solver_paused and self.solver_after_id:
            self.root.after_cancel(self.solver_after_id)
            self.solver_after_id = None
        elif not self.solver_paused:
            self._solve_loop()

    # ==================================================================
    # FIM DE JOGO
    # ==================================================================

    def _show_all_bombs(self) -> None:
        """Revela todas as bombas no grid visual."""
        for r, c in self.engine.bomb_positions:
            self.buttons[r][c].config(
                text="💣", bg="red", state="disabled", font=UI_FONT,
            )

    def _handle_game_over(self, won: bool) -> None:
        if self.solver_after_id:
            self.root.after_cancel(self.solver_after_id)
            self.solver_after_id = None
        if self.probability_window:
            self.probability_window.destroy()
            self.probability_window = None
        messagebox.showinfo("Fim de Jogo", "Você venceu! 🎉" if won else "Você perdeu! 💣")
        self.show_menu()

    # ==================================================================
    # TIMER E INFO
    # ==================================================================

    def _update_timer(self) -> None:
        if not self.engine or self.engine.game_over_flag:
            return
        elapsed = int(time.time() - self.start_time)
        self.timer_label.config(text=f"Tempo: {elapsed}s")
        self.root.after(1000, self._update_timer)

    def _update_info_label(self) -> None:
        self.info_label.config(
            text=f"Bombas: {self.engine.num_bombs} | Flags: {self.engine.remaining_bombs}"
        )

    # ==================================================================
    # JANELA DE PROBABILIDADES
    # ==================================================================

    def _toggle_prob_window(self) -> None:
        if self.probability_window:
            self.probability_window.destroy()
            self.probability_window = None
            self.toggle_prob_btn.config(text="Mostrar Probabilidades")
        else:
            self._create_prob_window()
            self.toggle_prob_btn.config(text="Ocultar Probabilidades")

    def _create_prob_window(self) -> None:
        self.probability_window = tk.Toplevel(self.root)
        self.probability_window.title("Probabilidades")
        self._sync_prob_window_position()

        frame = tk.Frame(self.probability_window, padx=20, pady=20)
        frame.pack()
        inner = tk.Frame(frame, relief="solid", borderwidth=2)
        inner.pack(padx=2, pady=2)

        rows, cols = self.engine.rows, self.engine.cols
        self.probability_labels = [[None] * cols for _ in range(rows)]

        for r, c in product(range(rows), range(cols)):
            lbl = tk.Label(
                inner, text="", width=3, height=2,
                relief="sunken", bg="lightgrey", font=UI_FONT,
            )
            lbl.grid(row=r, column=c, padx=1, pady=1)
            self.probability_labels[r][c] = lbl

        self._update_prob_grid()

    def _update_prob_grid(self) -> None:
        if not self.probability_window or not self.probability_window.winfo_exists():
            return

        for r, c in product(range(self.engine.rows), range(self.engine.cols)):
            lbl = self.probability_labels[r][c]
            if (r, c) in self.engine.flags:
                lbl.config(text="💣", bg="black", fg="white")
            elif self.engine.revealed[r][c]:
                lbl.config(text="---", bg="white", fg="black")
            else:
                try:
                    prob  = ProbabilityCalculator.calculate_cell_probability(self.engine, r, c)
                    color = ProbabilityCalculator.probability_color(prob)
                    if prob == 1.0:
                        text = "💣"
                    elif 0.0 < prob < 0.20:
                        text = ""
                    else:
                        text = f"{int(prob * 100)}%"
                    lbl.config(text=text, bg=color, fg="black")
                except Exception:
                    pass

        try:
            self.probability_window.update_idletasks()
        except tk.TclError:
            pass

    def _sync_prob_window_position(self, event=None) -> None:
        if self.probability_window and self.probability_window.winfo_exists():
            try:
                x = self.root.winfo_x() + self.root.winfo_width() + 10
                y = self.root.winfo_y()
                self.probability_window.geometry(f"+{x}+{y}")
            except tk.TclError:
                pass

    # ==================================================================
    # SIMULAÇÃO
    # ==================================================================

    def _start_simulation(self) -> None:
        method_key  = self.method_var.get()
        solver_key  = self.solver_methods[method_key]
        difficulty  = self.difficulty_var.get()

        if solver_key is None:
            messagebox.showinfo("Atenção", "Selecione um método de IA para simular.")
            return

        solver_cls, kwargs = self._resolve_solver(solver_key)
        if not solver_cls:
            return

        from simulation_runner import SimulationRunner
        from report_generator  import ReportGenerator
        import threading

        runner   = SimulationRunner(solver_cls, kwargs)
        reporter = ReportGenerator(self.root)

        # Janela de progresso
        prog_win = tk.Toplevel(self.root)
        prog_win.title("Simulando...")
        prog_win.resizable(False, False)
        lbl = tk.Label(prog_win, text=f"0 / {SIMULATION_COUNT}", font=("Arial", 12))
        lbl.pack(padx=20, pady=(15, 5))
        bar = ttk.Progressbar(prog_win, length=320, mode="determinate")
        bar.pack(padx=20, pady=(0, 5))
        lbl_speed = tk.Label(prog_win, text="Iniciando...", font=("Arial", 9), fg="#555555")
        lbl_speed.pack(padx=20, pady=(0, 15))

        start_time = [time.time()]
        result_holder = [None]

        def on_progress(done: int, total: int) -> None:
            # Chamado da thread worker — agenda atualização na thread do tkinter
            elapsed = time.time() - start_time[0]
            rate    = done / elapsed if elapsed > 0 else 0
            eta     = (total - done) / rate if rate > 0 else 0

            def _update():
                if not prog_win.winfo_exists():
                    return
                lbl.config(text=f"{done} / {total}")
                bar['value'] = done / total * 100
                lbl_speed.config(
                    text=f"{rate:.0f} partidas/s  |  ETA: {eta:.0f}s"
                )
            self.root.after(0, _update)

        def run_in_thread():
            results = runner.run_parallel(
                difficulty,
                SIMULATION_COUNT,
                progress_callback=on_progress,
            )
            result_holder[0] = results
            # Quando terminar, agenda o fechamento e geração do relatório
            self.root.after(0, on_done)

        def on_done():
            if prog_win.winfo_exists():
                prog_win.destroy()
            reporter.generate(result_holder[0], method_key, difficulty)

        t = threading.Thread(target=run_in_thread, daemon=True)
        t.start()

    # ==================================================================
    # UTILITÁRIOS
    # ==================================================================

    def _clear_root(self) -> None:
        for widget in self.root.winfo_children():
            widget.destroy()