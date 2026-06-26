# report_generator.py
"""
ReportGenerator: gera gráficos de análise e salva histórico em JSON.

Responsabilidades:
  - Receber um dict de resultados brutos (do SimulationRunner)
  - Salvar histórico em results/<solver>/<dificuldade>/history.json
  - Gerar e exibir janelas de relatório (Raw e Filtrado)
  - Salvar imagens .png por run

NÃO conhece tkinter nem a lógica do jogo.
"""

import os
import json
import datetime
import tkinter as tk

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from config import DIFFICULTY_SETTINGS


class ReportGenerator:
    """
    Gera os relatórios de simulação.

    Parâmetros:
      root — janela Tkinter pai (necessária para criar Toplevel)
    """

    BASE_DIR = "results"

    def __init__(self, root: tk.Tk):
        self.root = root

    # ------------------------------------------------------------------
    # Ponto de Entrada
    # ------------------------------------------------------------------

    def generate(
        self,
        results: dict[str, list],
        solver_name: str,
        difficulty: str,
    ) -> None:
        """
        Processa os resultados brutos: salva histórico e exibe/salva gráficos.

        Args:
          results     — {'success': [...], 'accuracy': [...], 'time': [...]}
          solver_name — nome legível do solver (ex: "Heurística Básica")
          difficulty  — chave de dificuldade (ex: "Fácil")
        """
        df        = pd.DataFrame(results)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        r, c, m   = DIFFICULTY_SETTINGS[difficulty]
        grid_cfg  = {"rows": r, "cols": c, "mines": m}

        safe_name  = solver_name.replace(":", "").replace("/", "-").replace("\\", "-")
        solver_dir = os.path.join(self.BASE_DIR, safe_name)
        run_dir    = os.path.join(solver_dir, difficulty, timestamp)
        os.makedirs(run_dir, exist_ok=True)

        # 1. Persistência
        self._save_history(df, solver_dir, solver_name, difficulty, grid_cfg, timestamp)

        # 2. Relatório Bruto (Raw)
        self._plot(
            df,
            title_main   = f"{solver_name} (Bruto)",
            window_title = "Relatório Geral (Raw)",
            geometry     = self._window_geometry(0),
            difficulty   = difficulty,
            save_path    = os.path.join(run_dir, "raw.png"),
        )

        # 3. Relatório Filtrado (apenas runs com alguma flag correta)
        df_filtered = df[df['accuracy'] > 0.0]
        if not df_filtered.empty and len(df_filtered) < len(df):
            self._plot(
                df_filtered,
                title_main   = f"{solver_name} (Filtrado)",
                window_title = "Relatório Filtrado",
                geometry     = self._window_geometry(1),
                difficulty   = difficulty,
                is_filtered  = True,
                save_path    = os.path.join(run_dir, "filtered.png"),
            )

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    def _save_history(
        self,
        df: pd.DataFrame,
        folder:      str,
        solver_name: str,
        difficulty:  str,
        grid_cfg:    dict,
        timestamp:   str,
    ) -> None:
        """Adiciona a entrada atual ao history.json do solver."""
        path = os.path.join(folder, "history.json")

        entry = {
            "timestamp":     timestamp,
            "solver_method": solver_name,
            "difficulty":    difficulty,
            "grid_config":   grid_cfg,
            "metrics": {
                "total_runs":   len(df),
                "success_rate": round(float(df['success'].mean()), 4),
                "avg_accuracy": round(float(df['accuracy'].mean()), 4),
                "avg_time_ms":  round(float(df['time'].mean() * 1000), 4),
                "max_accuracy": round(float(df['accuracy'].max()), 4),
                "min_accuracy": round(float(df['accuracy'].min()), 4),
            },
        }

        history: list = []
        if os.path.exists(path):
            try:
                with open(path, encoding='utf-8') as f:
                    history = json.load(f)
            except (json.JSONDecodeError, OSError):
                history = []

        history.append(entry)

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=4, ensure_ascii=False)

        print(f"[ReportGenerator] Histórico salvo em: {path}")

    # ------------------------------------------------------------------
    # Visualização
    # ------------------------------------------------------------------

    def _plot(
        self,
        df:           pd.DataFrame,
        title_main:   str,
        window_title: str,
        geometry:     str,
        difficulty:   str,
        is_filtered:  bool = False,
        save_path:    str | None = None,
    ) -> None:
        """Cria janela Toplevel com gráficos e opcionalmente salva PNG."""
        win = tk.Toplevel(self.root)
        win.title(window_title)
        win.geometry(geometry)

        # --- Estatísticas ---
        success_rate = df['success'].mean() * 100
        avg_acc      = df['accuracy'].mean() * 100
        std_acc      = df['accuracy'].std()  * 100
        avg_time_ms  = df['time'].mean()     * 1000
        total        = len(df)
        wins         = int(df['success'].sum())
        losses       = total - wins

        header_color = '#2196F3' if is_filtered else '#404040'

        # --- Figure ---
        fig = plt.Figure(figsize=(10, 8), dpi=100)
        gs  = fig.add_gridspec(3, 2, height_ratios=[4, 4, 2])
        fig.suptitle(
            f"{title_main}\nRuns: {total} | Dificuldade: {difficulty}",
            fontsize=14, fontweight='bold', y=0.96,
        )

        # Gráfico 1: Pizza (taxa de sucesso)
        ax_pie = fig.add_subplot(gs[0:2, 0])
        counts = df['success'].value_counts().sort_index(ascending=False)
        pie_colors = [
            {True: '#2ca02c', False: '#d62728'}.get(k, 'gray')
            for k in counts.index
        ]
        if not counts.empty:
            wedges, _, autotexts = ax_pie.pie(
                counts, autopct='%1.1f%%', colors=pie_colors, startangle=90,
            )
            ax_pie.legend(wedges, ['Vitória', 'Derrota'], loc="lower left", fontsize='small')
            plt.setp(autotexts, size=10, weight="bold", color="white")
        ax_pie.set_title('Taxa de Sucesso', fontsize=12, weight='bold')

        # Gráfico 2: Box Plot (consistência de acurácia)
        ax_box = fig.add_subplot(gs[0:2, 1])
        box = ax_box.boxplot(df['accuracy'] * 100, patch_artist=True, notch=True)
        for patch  in box['boxes']:   patch.set_facecolor('#1f77b4')
        for median in box['medians']: median.set(color='red', linewidth=2)
        ax_box.set_title('Consistência (Box Plot)', fontsize=12, weight='bold')
        ax_box.set_ylabel('Acurácia (%)')
        ax_box.grid(axis='y', linestyle='--', alpha=0.7)
        ax_box.text(1.1, avg_acc, f'Média: {avg_acc:.1f}%', color='blue', fontweight='bold')

        # Gráfico 3: Tabela de métricas
        ax_tbl = fig.add_subplot(gs[2, :])
        ax_tbl.axis('off')
        table_data = [
            ["Métrica",       "Valor",                        "Descrição"],
            ["Taxa de Sucesso", f"{success_rate:.1f}%",       f"{wins} Vit / {losses} Der"],
            ["Acurácia Média",  f"{avg_acc:.2f}%",            f"DP: ±{std_acc:.2f}%"],
            ["Tempo Médio",     f"{avg_time_ms:.2f} ms",      "Por partida"],
            ["Range Acurácia",  f"{df['accuracy'].min()*100:.1f}% "
                                f"– {df['accuracy'].max()*100:.1f}%", "Min – Max"],
        ]
        tbl = ax_tbl.table(cellText=table_data, loc='center', cellLoc='center')
        tbl.scale(1, 1.5)
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        for (i, j), cell in tbl.get_celld().items():
            if i == 0:
                cell.set_text_props(weight='bold', color='white')
                cell.set_facecolor(header_color)
            elif i % 2 == 0:
                cell.set_facecolor('#f0f0f0')

        fig.tight_layout(rect=[0, 0, 1, 0.95])

        # --- Salvar PNG ---
        if save_path:
            try:
                fig.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"[ReportGenerator] Imagem salva em: {save_path}")
            except OSError as e:
                print(f"[ReportGenerator] Erro ao salvar imagem: {e}")

        # --- Exibir na janela ---
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # Utilitário de Layout
    # ------------------------------------------------------------------

    def _window_geometry(self, index: int) -> str:
        """Calcula geometria para posicionar janelas lado a lado na tela."""
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        ww, wh = 900, 700
        margin = 20
        total  = ww * 2 + margin
        sx     = (sw - total) // 2
        sy     = (sh - wh)  // 2
        px     = sx + index * (ww + margin)
        return f"{ww}x{wh}+{int(px)}+{int(sy)}"
