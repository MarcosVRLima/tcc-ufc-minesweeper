# config.py
# Todas as constantes globais do projeto em um único lugar.

SIMULATION_COUNT    = 10_000
VISUAL_SOLVER_DELAY = 500     # ms entre cada passo visual do solver
UI_FONT             = ("MS Sans Serif", 10, "bold")

DIFFICULTY_SETTINGS = {
    "Fácil":   (9,  9,  10),
    "Médio":   (16, 16, 40),
    "Difícil": (16, 30, 99),
}

# Cores dos números revelados no tabuleiro
NUMBER_COLORS = {
    1: "blue", 2: "green", 3: "red",     4: "purple",
    5: "maroon", 6: "turquoise", 7: "black", 8: "gray",
}

DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    ( 0, -1),           (0, 1),
    ( 1, -1), ( 1, 0), ( 1, 1),
]
