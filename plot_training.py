"""
plot_training.py — Gera gráfico do treino a partir do log JSON.

Uso:
    python plot_training.py                          # usa o log mais recente
    python plot_training.py training_log_Médio.json  # arquivo específico
    python plot_training.py --all                    # todos os logs encontrados
"""

import sys
import json
import glob
import os

try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
except ImportError:
    print("ERRO: matplotlib não encontrado. Instale com: pip install matplotlib")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Cores por fase
# ---------------------------------------------------------------------------
PHASE_COLORS = {
    "Exploracao":   "#E67E22",
    "Convergencia": "#2980B9",
    "Refinamento":  "#27AE60",
    "Polimento":    "#8E44AD",
}


def load_log(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_log(data: dict, save_path: str | None = None) -> None:
    gens  = [e["gen"]  for e in data["generations"]]
    bests = [e["best"] for e in data["generations"]]
    avgs  = [e["avg"]  for e in data["generations"]]
    times = [e["elapsed"] for e in data["generations"]]

    difficulty  = data.get("difficulty", "?")
    genome_size = data.get("genome_size", "?")
    total_gens  = len(gens)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(
        f"Neuroevolução — {difficulty}  |  {total_gens} gerações  |  {genome_size} pesos",
        fontsize=14, fontweight="bold"
    )

    ax = axes[0]

    # Faixas de fase como fundo
    phase_spans = []
    current_phase = None
    span_start    = None
    for entry in data["generations"]:
        p = entry["phase"]
        if p != current_phase:
            if current_phase is not None:
                phase_spans.append((current_phase, span_start, entry["gen"] - 1))
            current_phase = p
            span_start    = entry["gen"]
    if current_phase:
        phase_spans.append((current_phase, span_start, gens[-1]))

    legend_phases = set()
    for phase, g0, g1 in phase_spans:
        color = PHASE_COLORS.get(phase, "#CCCCCC")
        label = phase if phase not in legend_phases else None
        ax.axvspan(g0 - 0.5, g1 + 0.5, alpha=0.10, color=color, label=label)
        legend_phases.add(phase)

    # Linhas principais
    ax.plot(gens, bests, color="#27AE60", linewidth=1.8, label="Melhor da geração", zorder=3)
    ax.plot(gens, avgs,  color="#2980B9", linewidth=1.2, linestyle="--",
            alpha=0.8, label="Média da população", zorder=3)

    # Recordes
    record_gens  = [e["gen"]  for e in data["generations"] if e.get("record")]
    record_bests = [e["best"] for e in data["generations"] if e.get("record")]
    if record_gens:
        ax.scatter(record_gens, record_bests, color="#E74C3C", zorder=5,
                   s=60, label=f"Recordes ({len(record_gens)})", marker="*")

    # Anotação do melhor absoluto
    best_abs = max(bests)
    best_gen = gens[bests.index(best_abs)]
    ax.annotate(
        f"  {best_abs:.1f}",
        xy=(best_gen, best_abs),
        fontsize=9, color="#E74C3C", fontweight="bold",
        xytext=(best_gen + total_gens * 0.01, best_abs)
    )

    ax.set_ylabel("Fitness", fontsize=11)
    ax.set_xlabel("")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=15))

    # Painel de tempo por geração
    ax2 = axes[1]
    ax2.bar(gens, times, color="#7F8C8D", alpha=0.7, width=0.8)
    avg_time = sum(times) / len(times)
    ax2.axhline(avg_time, color="#E74C3C", linestyle="--", linewidth=1,
                label=f"Média: {avg_time:.1f}s")
    ax2.set_ylabel("Tempo (s)", fontsize=10)
    ax2.set_xlabel("Geração", fontsize=11)
    ax2.legend(fontsize=9, loc="upper right")
    ax2.grid(True, alpha=0.2, axis="y")
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=15))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Gráfico salvo em: {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = sys.argv[1:]

    if "--all" in args:
        logs = sorted(glob.glob("training_log_*.json"))
        if not logs:
            print("Nenhum training_log_*.json encontrado.")
            sys.exit(1)
        for path in logs:
            print(f"Plotando: {path}")
            data      = load_log(path)
            save_path = path.replace(".json", ".png")
            plot_log(data, save_path=save_path)
        print(f"\n{len(logs)} gráfico(s) gerado(s).")

    elif args and args[0].endswith(".json"):
        path = args[0]
        if not os.path.exists(path):
            print(f"Arquivo não encontrado: {path}")
            sys.exit(1)
        plot_log(load_log(path))

    else:
        # Usa o log mais recente
        logs = sorted(glob.glob("training_log_*.json"))
        if not logs:
            print("Nenhum training_log_*.json encontrado.")
            print("Execute train_neuro.py primeiro para gerar o log.")
            sys.exit(1)
        path = logs[-1]
        print(f"Carregando: {path}")
        plot_log(load_log(path))
