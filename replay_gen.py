"""
replay_gen.py — Visualiza o melhor indivíduo de qualquer geração no tkinter.

Uso:
    python replay_gen.py                    # abre seletor interativo
    python replay_gen.py --gen 42           # carrega geração 42 direto
    python replay_gen.py --gen 42 --diff Médio

O replay mostra:
  - O tabuleiro se atualizando a cada jogada (como o solver visual normal)
  - Painel lateral com estatísticas da partida e da geração
  - Log de jogadas (revela/flag + resultado)
  - Botões: Próxima partida / Pausar / Velocidade
"""

import json
import sys
import pickle
import argparse
import glob
import os
import time
import tkinter as tk
from tkinter import ttk, messagebox
from itertools import product

# ---------------------------------------------------------------------------
# Imports do projeto
# ---------------------------------------------------------------------------
try:
    from game_engine import GameEngine
    from neuro_solver import NeuroSolver
    from probability_calculator import ProbabilityCalculator
    from config import DIFFICULTY_SETTINGS, UI_FONT, NUMBER_COLORS
except ImportError as e:
    print(f"ERRO: {e}\nExecute dentro da pasta do projeto.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Constantes visuais
# ---------------------------------------------------------------------------
DELAY_OPTIONS  = {"Rápido": 50, "Normal": 200, "Lento": 600, "Passo a passo": 0}
DEFAULT_DELAY  = "Normal"
CELL_W, CELL_H = 3, 1   # largura/altura dos botões do grid


# ---------------------------------------------------------------------------
# Janela principal do Replay
# ---------------------------------------------------------------------------
class ReplayWindow:

    def __init__(self, root: tk.Tk, genome, gen_info: dict, difficulty: str):
        self.root       = root
        self.genome     = genome
        self.gen_info   = gen_info   # {"gen": int, "best": float, "avg": float, ...}
        self.difficulty = difficulty

        rows, cols, bombs = DIFFICULTY_SETTINGS[difficulty]
        self.rows, self.cols, self.bombs = rows, cols, bombs

        self.engine    = None
        self.solver    = None
        self.after_id  = None
        self.paused    = False
        self.move_log  = []      # [(ação, r, c, resultado), ...]
        self.game_num  = 0
        self.wins      = 0
        self.losses    = 0

        self._build_ui()
        self._new_game()

    # ------------------------------------------------------------------
    # Construção da UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        self.root.title(f"Replay — Geração {self.gen_info.get('gen', '?')} | {self.difficulty}")
        self.root.resizable(False, False)

        # Frame principal: tabuleiro à esquerda, painel à direita
        main = tk.Frame(self.root)
        main.pack(padx=10, pady=10)

        # --- Tabuleiro ---
        board_frame = tk.Frame(main, relief="solid", borderwidth=2)
        board_frame.grid(row=0, column=0, padx=(0, 15), sticky="n")

        self.buttons = [[None] * self.cols for _ in range(self.rows)]
        for r, c in product(range(self.rows), range(self.cols)):
            btn = tk.Button(
                board_frame, width=CELL_W, height=CELL_H,
                font=UI_FONT, state="disabled"
            )
            btn.grid(row=r, column=c, padx=1, pady=1)
            self.buttons[r][c] = btn

        # --- Painel direito ---
        panel = tk.Frame(main, width=260)
        panel.grid(row=0, column=1, sticky="n")
        panel.grid_propagate(False)

        # Info da geração
        gen_box = tk.LabelFrame(panel, text="Geração", font=("Arial", 10, "bold"),
                                padx=8, pady=6)
        gen_box.pack(fill="x", pady=(0, 8))

        tk.Label(gen_box, text=f"Gen: {self.gen_info.get('gen','?')}",
                 font=("Arial", 10)).grid(row=0, column=0, sticky="w")
        tk.Label(gen_box, text=f"Fitness: {self.gen_info.get('best', 0):.1f}",
                 font=("Arial", 10)).grid(row=1, column=0, sticky="w")
        tk.Label(gen_box, text=f"Média pop: {self.gen_info.get('avg', 0):.1f}",
                 font=("Arial", 10)).grid(row=2, column=0, sticky="w")
        phase = self.gen_info.get("phase", "")
        tk.Label(gen_box, text=f"Fase: {phase}",
                 font=("Arial", 10)).grid(row=3, column=0, sticky="w")

        # Stats da sessão
        stats_box = tk.LabelFrame(panel, text="Sessão", font=("Arial", 10, "bold"),
                                  padx=8, pady=6)
        stats_box.pack(fill="x", pady=(0, 8))

        self.lbl_game   = tk.Label(stats_box, text="Partida: 0",    font=("Arial", 10))
        self.lbl_wins   = tk.Label(stats_box, text="Vitórias: 0",   font=("Arial", 10), fg="#27AE60")
        self.lbl_losses = tk.Label(stats_box, text="Derrotas: 0",   font=("Arial", 10), fg="#E74C3C")
        self.lbl_wr     = tk.Label(stats_box, text="Win rate: —",   font=("Arial", 10, "bold"))
        for i, lbl in enumerate([self.lbl_game, self.lbl_wins, self.lbl_losses, self.lbl_wr]):
            lbl.grid(row=i, column=0, sticky="w")

        # Stats da partida atual
        cur_box = tk.LabelFrame(panel, text="Partida atual", font=("Arial", 10, "bold"),
                                padx=8, pady=6)
        cur_box.pack(fill="x", pady=(0, 8))

        self.lbl_revealed = tk.Label(cur_box, text="Reveladas: 0",  font=("Arial", 10))
        self.lbl_flags    = tk.Label(cur_box, text="Flags: 0/0",    font=("Arial", 10))
        self.lbl_moves    = tk.Label(cur_box, text="Jogadas: 0",    font=("Arial", 10))
        self.lbl_result   = tk.Label(cur_box, text="",              font=("Arial", 11, "bold"))
        for i, lbl in enumerate([self.lbl_revealed, self.lbl_flags, self.lbl_moves, self.lbl_result]):
            lbl.grid(row=i, column=0, sticky="w")

        # Log de jogadas
        log_box = tk.LabelFrame(panel, text="Jogadas", font=("Arial", 10, "bold"),
                                padx=8, pady=6)
        log_box.pack(fill="x", pady=(0, 8))

        self.log_text = tk.Text(log_box, width=28, height=10, font=("Consolas", 8),
                                state="disabled", wrap="none")
        sb = tk.Scrollbar(log_box, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")

        # Controles
        ctrl_box = tk.LabelFrame(panel, text="Controles", font=("Arial", 10, "bold"),
                                 padx=8, pady=6)
        ctrl_box.pack(fill="x", pady=(0, 4))

        tk.Label(ctrl_box, text="Velocidade:", font=("Arial", 9)).grid(
            row=0, column=0, sticky="w")
        self.speed_var = tk.StringVar(value=DEFAULT_DELAY)
        speed_menu = tk.OptionMenu(ctrl_box, self.speed_var, *DELAY_OPTIONS.keys())
        speed_menu.config(font=("Arial", 9))
        speed_menu.grid(row=0, column=1, sticky="w", padx=4)

        btn_row = tk.Frame(ctrl_box)
        btn_row.grid(row=1, column=0, columnspan=2, pady=(6, 0))

        self.pause_btn = tk.Button(
            btn_row, text="⏸ Pausar", font=("Arial", 9),
            command=self._toggle_pause, bg="#F39C12", fg="white", width=10
        )
        self.pause_btn.pack(side="left", padx=3)

        tk.Button(
            btn_row, text="▶ Nova partida", font=("Arial", 9),
            command=self._new_game, bg="#27AE60", fg="white", width=12
        ).pack(side="left", padx=3)

    # ------------------------------------------------------------------
    # Lógica do jogo / solver
    # ------------------------------------------------------------------

    def _new_game(self):
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        self.game_num += 1
        self.move_log  = []
        self.paused    = False
        self.pause_btn.config(text="⏸ Pausar")

        self.engine = GameEngine(self.rows, self.cols, self.bombs)
        self.solver = NeuroSolver(self.engine)
        self.solver.set_weights(self.genome)

        # Limpa grid visual
        for r, c in product(range(self.rows), range(self.cols)):
            self.buttons[r][c].config(
                text="", bg="SystemButtonFace",
                fg="black", relief=tk.RAISED, state="disabled"
            )

        # Primeiro clique seguro
        start = self.engine.get_safe_start()
        if start:
            self.engine.reveal(*start)

        self._sync_buttons()
        self._update_stats_panel()
        self.lbl_result.config(text="", fg="black")
        self._clear_log()
        self._schedule_step()

    def _schedule_step(self):
        delay = DELAY_OPTIONS[self.speed_var.get()]
        if delay == 0:
            # Passo a passo — espera clique do usuário (não agenda automaticamente)
            self.pause_btn.config(text="▶ Próxima jogada")
            self.paused = True
        else:
            self.after_id = self.root.after(delay, self._step)

    def _step(self):
        """Executa uma jogada do solver e atualiza a UI."""
        if self.engine.game_over_flag or self.paused:
            return

        prev_flags    = self.engine.flags.copy()
        prev_revealed = self.engine.cells_revealed

        moved = self.solver.make_move()

        # Detecta o que aconteceu
        new_reveals = self.engine.cells_revealed - prev_revealed
        new_flags   = self.engine.flags - prev_flags
        rmv_flags   = prev_flags - self.engine.flags

        for pos in new_flags:
            correct = pos in self.engine.bomb_positions
            self._log_move("🚩 Flag", pos, "✓ correta" if correct else "✗ errada",
                           "#27AE60" if correct else "#E74C3C")

        for pos in rmv_flags:
            self._log_move("🔓 Remove flag", pos, "", "#7F8C8D")

        if new_reveals > 0:
            self._log_move(f"👁 Revela ({new_reveals} cél.)", None, "", "#2980B9")

        self._sync_buttons()
        self._update_stats_panel()

        if self.engine.game_over_flag:
            self._handle_end()
            return

        if not moved:
            self._handle_end()
            return

        self._schedule_step()

    def _handle_end(self):
        if self.engine.won:
            self.wins += 1
            self.lbl_result.config(text="✓ VITÓRIA!", fg="#27AE60")
            self._log_move("🏆 VITÓRIA", None, "", "#27AE60")
        else:
            self.losses += 1
            self.lbl_result.config(text="✗ DERROTA", fg="#E74C3C")
            self._log_move("💣 DERROTA", None, "", "#E74C3C")
            self._show_bombs()

        self._update_stats_panel()

        # Agenda próxima partida automaticamente após 2s (exceto passo a passo)
        delay = DELAY_OPTIONS[self.speed_var.get()]
        if delay > 0:
            self.after_id = self.root.after(2000, self._new_game)

    def _toggle_pause(self):
        delay = DELAY_OPTIONS[self.speed_var.get()]
        if delay == 0:
            # Modo passo a passo: executa uma jogada
            self.paused = False
            self._step()
            return

        self.paused = not self.paused
        if self.paused:
            self.pause_btn.config(text="▶ Resumir")
            if self.after_id:
                self.root.after_cancel(self.after_id)
                self.after_id = None
        else:
            self.pause_btn.config(text="⏸ Pausar")
            if not self.engine.game_over_flag:
                self._schedule_step()

    # ------------------------------------------------------------------
    # Sincronização visual
    # ------------------------------------------------------------------

    def _sync_buttons(self):
        for r, c in product(range(self.rows), range(self.cols)):
            btn = self.buttons[r][c]
            if (r, c) in self.engine.flags:
                btn.config(text="🚩", bg="lightyellow", fg="red",
                           relief=tk.RAISED, state="disabled")
            elif self.engine.revealed[r][c]:
                val = self.engine.board[r][c]
                if val.isdigit():
                    color = NUMBER_COLORS.get(int(val), "black")
                    btn.config(text=val, bg="#DCDCDC", fg=color,
                               disabledforeground=color,
                               relief=tk.SUNKEN, state="disabled")
                else:
                    btn.config(text="", bg="#DCDCDC", relief=tk.SUNKEN, state="disabled")
            else:
                btn.config(text="", bg="SystemButtonFace", fg="black",
                           relief=tk.RAISED, state="disabled")

    def _show_bombs(self):
        for r, c in self.engine.bomb_positions:
            if not self.engine.revealed[r][c]:
                self.buttons[r][c].config(text="💣", bg="#E74C3C",
                                          fg="white", state="disabled")

    # ------------------------------------------------------------------
    # Painel de stats
    # ------------------------------------------------------------------

    def _update_stats_panel(self):
        total = self.wins + self.losses
        wr    = f"{self.wins / total * 100:.1f}%" if total > 0 else "—"

        self.lbl_game.config(   text=f"Partida: {self.game_num}")
        self.lbl_wins.config(   text=f"Vitórias: {self.wins}")
        self.lbl_losses.config( text=f"Derrotas: {self.losses}")
        self.lbl_wr.config(     text=f"Win rate: {wr}")

        if self.engine:
            flags_correct = sum(
                1 for f in self.engine.flags if f in self.engine.bomb_positions
            )
            self.lbl_revealed.config(
                text=f"Reveladas: {self.engine.cells_revealed}"
            )
            self.lbl_flags.config(
                text=f"Flags: {flags_correct}/{self.engine.num_bombs} ✓"
            )
            self.lbl_moves.config(
                text=f"Jogadas: {len(self.move_log)}"
            )

    # ------------------------------------------------------------------
    # Log de jogadas
    # ------------------------------------------------------------------

    def _log_move(self, action: str, pos, note: str, color: str):
        self.move_log.append((action, pos, note))
        tag = f"c{len(self.move_log)}"

        self.log_text.config(state="normal")
        pos_str = f"({pos[0]},{pos[1]})" if pos else "      "
        line    = f"{len(self.move_log):3d}. {action:<22} {pos_str} {note}\n"
        self.log_text.insert("end", line, tag)
        self.log_text.tag_configure(tag, foreground=color)
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _clear_log(self):
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")


# ---------------------------------------------------------------------------
# Helpers para nova estrutura de pastas
# ---------------------------------------------------------------------------

def list_sessions(diff_slug: str) -> list[str]:
    """Retorna lista de timestamps disponíveis em genomas/<diff>/ mais recente primeiro."""
    base = os.path.join("genomas", diff_slug)
    if not os.path.isdir(base):
        return []
    sessions = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    return sorted(sessions, reverse=True)


def list_genomes_in_session(diff_slug: str, session: str) -> list[tuple[int, str, bool]]:
    """
    Retorna [(gen, caminho_pkl, is_record), ...] ordenado por gen.
    Exemplos de nomes: gen_0010.pkl, gen_0042_recorde.pkl
    """
    folder = os.path.join("genomas", diff_slug, session)
    result = []
    for fname in os.listdir(folder):
        if not fname.endswith(".pkl"):
            continue
        is_record = "_recorde" in fname
        try:
            gen = int(fname.replace("gen_", "").replace("_recorde", "").replace(".pkl", ""))
            result.append((gen, os.path.join(folder, fname), is_record))
        except ValueError:
            continue
    return sorted(result, key=lambda x: x[0])


def load_log_for_session(diff_slug: str, session: str) -> dict:
    path = os.path.join("logs", diff_slug, session, "training_log.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Janela seletora de geração
# ---------------------------------------------------------------------------
class SelectorWindow:

    def __init__(self, root: tk.Tk):
        self.root         = root
        self.root.title("Replay — Selecionar Geração")
        self.genome       = None
        self.log_data     = {}
        self.gen_info     = {}
        self.genomes_list = []   # [(gen, path, is_record), ...]
        self._build()

    def _build(self):
        frame = tk.Frame(self.root, padx=20, pady=20)
        frame.pack()

        tk.Label(frame, text="Replay de Geração", font=("Arial", 14, "bold")).grid(
            row=0, column=0, columnspan=2, pady=(0, 15)
        )

        # Dificuldade
        tk.Label(frame, text="Dificuldade:").grid(row=1, column=0, sticky="e", padx=5)
        self.diff_var = tk.StringVar(value="Médio")
        diff_menu = tk.OptionMenu(frame, self.diff_var, *DIFFICULTY_SETTINGS.keys(),
                                  command=lambda _: self._on_diff_change())
        diff_menu.grid(row=1, column=1, sticky="w")

        # Sessão (data/hora do treino)
        tk.Label(frame, text="Sessão de treino:").grid(row=2, column=0, sticky="e", padx=5, pady=5)
        self.session_var = tk.StringVar()
        self.session_menu = tk.OptionMenu(frame, self.session_var, "(nenhuma)")
        self.session_menu.grid(row=2, column=1, sticky="w")
        self.session_var.trace_add("write", lambda *_: self._on_session_change())

        # Geração — listbox com gens disponíveis
        tk.Label(frame, text="Geração:").grid(row=3, column=0, sticky="ne", padx=5, pady=5)
        list_frame = tk.Frame(frame)
        list_frame.grid(row=3, column=1, sticky="w")

        self.gen_listbox = tk.Listbox(list_frame, width=28, height=8,
                                      font=("Consolas", 9), exportselection=False)
        sb = tk.Scrollbar(list_frame, command=self.gen_listbox.yview)
        self.gen_listbox.configure(yscrollcommand=sb.set)
        self.gen_listbox.pack(side="left")
        sb.pack(side="left", fill="y")
        self.gen_listbox.bind("<<ListboxSelect>>", lambda _: self._on_gen_select())

        # Info
        self.info_lbl = tk.Label(frame, text="", font=("Arial", 9), fg="#555555",
                                 wraplength=280, justify="left")
        self.info_lbl.grid(row=4, column=0, columnspan=2, pady=5)

        # Botão
        tk.Button(
            frame, text="▶  Abrir Replay", font=("Arial", 11),
            bg="#27AE60", fg="white", command=self._launch
        ).grid(row=5, column=0, columnspan=2, pady=10)

        self._on_diff_change()

    def _on_diff_change(self):
        diff_slug = self.diff_var.get().replace(" ", "_")
        sessions  = list_sessions(diff_slug)

        menu = self.session_menu["menu"]
        menu.delete(0, "end")
        if sessions:
            for s in sessions:
                menu.add_command(label=s, command=lambda v=s: self.session_var.set(v))
            self.session_var.set(sessions[0])
        else:
            menu.add_command(label="(nenhuma)", command=lambda: None)
            self.session_var.set("(nenhuma)")
            self.gen_listbox.delete(0, "end")
            self.info_lbl.config(text="Nenhuma sessão encontrada para esta dificuldade.")

    def _on_session_change(self):
        session   = self.session_var.get()
        diff_slug = self.diff_var.get().replace(" ", "_")

        if session in ("(nenhuma)", ""):
            return

        self.genomes_list = list_genomes_in_session(diff_slug, session)
        self.log_data     = load_log_for_session(diff_slug, session)

        self.gen_listbox.delete(0, "end")
        for gen, _, is_record in self.genomes_list:
            tag = " ★" if is_record else ""
            self.gen_listbox.insert("end", f"Gen {gen:4d}{tag}")

        if self.genomes_list:
            self.gen_listbox.select_set(len(self.genomes_list) - 1)
            self.gen_listbox.see(len(self.genomes_list) - 1)
            self._on_gen_select()

    def _on_gen_select(self):
        sel = self.gen_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        gen, path, is_record = self.genomes_list[idx]

        info_txt = f"Gen {gen} | arquivo: {os.path.basename(path)}"
        if self.log_data:
            entries = {e["gen"]: e for e in self.log_data.get("generations", [])}
            if gen in entries:
                e   = entries[gen]
                rec = " ★ RECORDE" if e.get("record") else ""
                info_txt = (
                    f"Gen {gen} | Fitness: {e['best']:.1f} | "
                    f"Média pop: {e['avg']:.1f} | {e.get('phase','')}{rec}"
                )
        self.info_lbl.config(text=info_txt, fg="#27AE60" if is_record else "#2980B9")

    def _launch(self):
        sel = self.gen_listbox.curselection()
        if not sel:
            messagebox.showerror("Erro", "Selecione uma geração.")
            return

        idx = sel[0]
        gen, path, _ = self.genomes_list[idx]

        try:
            with open(path, "rb") as f:
                genome = pickle.load(f)
        except Exception as e:
            messagebox.showerror("Erro", f"Não foi possível carregar o genoma:\n{e}")
            return

        diff = self.diff_var.get()
        gen_info = {"gen": gen}
        if self.log_data:
            entries = {e["gen"]: e for e in self.log_data.get("generations", [])}
            if gen in entries:
                gen_info = entries[gen]

        self.root.destroy()
        replay_root = tk.Tk()
        ReplayWindow(replay_root, genome, gen_info, diff)
        replay_root.mainloop()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Replay do solver por geração")
    parser.add_argument("--gen",     type=int, default=None)
    parser.add_argument("--diff",    type=str, default="Médio")
    parser.add_argument("--session", type=str, default=None,
                        help="Timestamp da sessão ex: 2025-01-15_14-32 (padrão: mais recente)")
    args = parser.parse_args()

    if args.gen is not None:
        diff_slug = args.diff.replace(" ", "_")
        sessions  = list_sessions(diff_slug)
        if not sessions:
            print(f"Nenhuma sessão encontrada em genomas/{diff_slug}/")
            sys.exit(1)

        session       = args.session or sessions[0]
        genomes_list  = list_genomes_in_session(diff_slug, session)
        available_gens = {g: (p, r) for g, p, r in genomes_list}

        if args.gen not in available_gens:
            closest = min(available_gens.keys(), key=lambda g: abs(g - args.gen))
            print(f"Gen {args.gen} não encontrada. Usando gen {closest}.")
            gen = closest
        else:
            gen = args.gen

        path, _ = available_gens[gen]
        with open(path, "rb") as f:
            genome = pickle.load(f)

        log_data = load_log_for_session(diff_slug, session)
        gen_info = {"gen": gen}
        if log_data:
            entries = {e["gen"]: e for e in log_data.get("generations", [])}
            if gen in entries:
                gen_info = entries[gen]

        root = tk.Tk()
        ReplayWindow(root, genome, gen_info, args.diff)
        root.mainloop()

    else:
        root = tk.Tk()
        SelectorWindow(root)
        root.mainloop()


if __name__ == "__main__":
    main()