# main.py
"""
Entry point do Campo Minado — Ambiente de Simulação (TCC).

Responsabilidades:
  - Detectar quais solvers opcionais estão disponíveis
  - Construir o dicionário de métodos e passar ao GameUI
  - Inicializar e rodar a janela Tkinter
"""

import tkinter as tk
from game_ui import GameUI


# ------------------------------------------------------------------
# Detecção de solvers opcionais (importação condicional)
# ------------------------------------------------------------------

def _try_import(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


def build_solver_methods() -> dict[str, str | None]:
    """
    Retorna o dicionário de métodos disponíveis.
    Chave = nome legível exibido na UI.
    Valor = chave interna usada pelo GameUI para resolver a classe.
    """
    methods: dict[str, str | None] = {
        "Manual":            None,
        "Heurística Básica": "heuristic",
        "Probabilístico":    "probabilistic",
    }

    if _try_import("qlearning_solver"):
        methods["Q-Learning (IA)"]      = "qlearning"

    if _try_import("supervised_solver"):
        methods["Supervisionado (CNN)"] = "supervised"

    if _try_import("genetic_solver"):
        methods["Genético (Evolutivo)"] = "genetic"

    if _try_import("neuro_solver"):
        methods["Neuroevolução (CNN)"]  = "neuro"

    return methods


# ------------------------------------------------------------------
# Inicialização
# ------------------------------------------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Campo Minado — Ambiente de Simulação (TCC)")

    solver_methods = build_solver_methods()
    app = GameUI(root, solver_methods)

    root.mainloop()
