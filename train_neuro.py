import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import time
import json
import random
import pickle
import numpy as np
from datetime import datetime
from multiprocessing import Pool, cpu_count

try:
    from game_engine import GameEngine
    from neuro_solver import NeuroSolver, HybridNet
except ImportError as e:
    print(f"\nERRO CRÍTICO: {e}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# CONFIGURAÇÕES
# ---------------------------------------------------------------------------
POPULATION_SIZE    = 60
GENERATIONS        = 300
GAMES_PER_EVAL     = 300    # Dobrado: reduz variância do fitness (~±10 pts vs ±30 antes)
RECORD_CONFIRM     = 600    # Jogos extras para confirmar um recorde genuíno
ELITISM            = 4
DIFFICULTY      = "Médio"
N_WORKERS       = max(1, cpu_count() - 3)

# Modo de treinamento: "GA" (padrão) ou "CMAES" (requer pip install cma)
TRAINING_MODE   = "GA"

SCORE_REVEAL_SAFE  = 2.0
SCORE_FLAG_WRONG   = -25.0  # Ligeiramente menos punitivo: menos variância no fitness
SCORE_VICTORY      = 500.0

MILESTONES = [
    (0.15,  20),
    (0.30,  40),
    (0.50,  80),
    (0.75, 150),
]

# ---------------------------------------------------------------------------
# AVALIAÇÃO DE FITNESS  (igual à versão anterior — boa, não mexemos aqui)
# ---------------------------------------------------------------------------
def evaluate_genome(genome: np.ndarray) -> float:
    total_score = 0.0
    safe_cells  = None

    for _ in range(GAMES_PER_EVAL):
        game   = GameEngine.from_difficulty(DIFFICULTY)
        solver = NeuroSolver(game)
        solver.set_weights(genome)

        if safe_cells is None:
            safe_cells = game.rows * game.cols - game.num_bombs

        start = game.get_safe_start()
        if start:
            game.reveal(*start)

        score          = 0.0
        game_lost      = False
        prev_flags     = set()
        milestones_hit = set()

        for _ in range(500):
            prev_flags    = game.flags.copy()
            prev_revealed = game.cells_revealed

            move_made = solver.make_move()
            if not move_made:
                break

            new_flags  = game.flags - prev_flags
            flag_fatal = False
            for f_pos in new_flags:
                if f_pos not in game.bomb_positions:
                    score += SCORE_FLAG_WRONG
                    flag_fatal = True

            if flag_fatal:
                game_lost = True
                break

            diff = game.cells_revealed - prev_revealed
            if diff > 0:
                score += diff * SCORE_REVEAL_SAFE

            progress = game.cells_revealed / safe_cells
            for threshold, bonus in MILESTONES:
                if threshold not in milestones_hit and progress >= threshold:
                    score += bonus
                    milestones_hit.add(threshold)

            if game.game_over_flag:
                if game.won:
                    score += SCORE_VICTORY
                else:
                    game_lost = True
                break

        if game_lost:
            hidden = game.rows * game.cols - game.cells_revealed
            score += -50.0 - (hidden * 0.5)

        total_score += max(-300.0, score)

    return total_score / GAMES_PER_EVAL


# ---------------------------------------------------------------------------
# UTILITÁRIO: LIMITES POR UNIDADE (filtro / neurônio)
# ---------------------------------------------------------------------------
def get_unit_boundaries(genome_size: int) -> list[tuple[int, int]]:
    """
    Retorna os intervalos [start, end) de cada UNIDADE funcional da HybridNet.

    PROBLEMA DA VERSÃO ANTERIOR (crossover por camada):
      A HybridNet tem 10 tensores, mas a camada Linear(806→64) sozinha tem
      51.584 pesos — 86% do genoma inteiro. Com crossover por tensor, 86%
      do filho vinha de UM pai só. Não era crossover, era clonagem com 14%
      de contribuição do segundo pai.

    SOLUÇÃO — crossover por UNIDADE:
      - Conv2d  weight (out, in, kH, kW): uma unidade = um filtro de saída
        → shape[0] unidades, cada uma com in*kH*kW pesos
      - Linear  weight (out, in):         uma unidade = um neurônio de saída
        → shape[0] unidades, cada uma com in pesos
      - Bias / 1-D:                       uma unidade = um escalar

    Para a Linear(806→64) isso gera 64 unidades de 806 pesos cada —
    granularidade proporcional à largura da camada, não ao tamanho absoluto.
    """
    net        = HybridNet()
    boundaries = []
    offset     = 0

    for param in net.parameters():
        shape   = param.data.shape
        n_total = int(np.prod(shape))

        if len(shape) >= 2:
            # Matrizes: divide por linhas (dim 0 = unidades de saída)
            n_units   = shape[0]
            unit_size = n_total // n_units
            for i in range(n_units):
                boundaries.append((offset + i * unit_size,
                                   offset + (i + 1) * unit_size))
        else:
            # Vetores (bias, etc.): um intervalo por escalar
            for i in range(n_total):
                boundaries.append((offset + i, offset + i + 1))

        offset += n_total

    assert offset == genome_size, \
        f"Tamanho de genoma inconsistente: {offset} != {genome_size}"
    return boundaries


# ---------------------------------------------------------------------------
# CROSSOVER POR UNIDADE
# ---------------------------------------------------------------------------
def unit_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    boundaries: list[tuple[int, int]],
) -> np.ndarray:
    """
    Crossover uniforme por UNIDADE FUNCIONAL (filtro ou neurônio).

    Cada unidade é herdada inteira de p1 ou p2 com 50% de chance.
    O número de pontos de corte é proporcional ao número de neurônios/filtros
    — nem tão fino (gene-a-gene destrói estrutura interna) nem tão grosso
    (camada inteira ignora 86% do genoma).

    HybridNet — distribuição de unidades:
      Conv1  16  filtros  ×  108 pesos  =  1728
      Conv2  32  filtros  ×  144 pesos  =  4608
      Linear 64  neurônios × 806 pesos  = 51584  ← agora tem 64 pontos de corte
      Linear 32  neurônios ×  64 pesos  =  2048
      Linear  1  neurônio  ×  32 pesos  =    32
      (+ biases)
    """
    child = np.empty_like(p1)
    for start, end in boundaries:
        if random.random() < 0.5:
            child[start:end] = p1[start:end]
        else:
            child[start:end] = p2[start:end]
    return child


# ---------------------------------------------------------------------------
# SELEÇÃO POR TORNEIO COM PRESSÃO AJUSTÁVEL
# ---------------------------------------------------------------------------
def tournament_select(
    population: list[np.ndarray],
    fitness: list[float],
    k: int = 4,
) -> np.ndarray:
    """
    Torneio de tamanho k. k=4 dá pressão seletiva moderada —
    maior que k=3 sem matar diversidade como k=7 faria.
    """
    indices = random.sample(range(len(population)), k)
    winner  = max(indices, key=lambda i: fitness[i])
    return population[winner]


# ---------------------------------------------------------------------------
# DETECÇÃO E RECUPERAÇÃO DE ESTAGNAÇÃO  ← SEGUNDA MELHORIA PRINCIPAL
# ---------------------------------------------------------------------------
class StagnationGuard:
    """
    Monitora o melhor fitness das últimas N gerações.
    Se não houver melhora significativa, injeta diversidade na população.

    Por que a versão anterior estagnava:
      Com elitismo forte e crossover que destrói estrutura, a população
      convergia rapidamente para variações do mesmo indivíduo. Os 5 elites
      tinham fitness ~820 e toda a população orbitava em torno deles.
      Sem novas estruturas genéticas, não há como sair do ótimo local.

    Solução: detectar estagnação e substituir 40% da população por:
      a) Mutações fortes dos melhores (exploração local)
      b) Indivíduos completamente aleatórios (exploração global)
    """

    def __init__(self, patience: int = 30, min_delta: float = 15.0):
        self.patience   = patience   # 30 gens: tempo suficiente para convergir pós-injeção
        self.min_delta  = min_delta  # 15 pts: ignora oscilações de ruído (±10 pts típico)
        self.best       = -float('inf')
        self.stale      = 0

    def update(self, current_best: float) -> bool:
        """Retorna True se estagnação foi detectada."""
        if current_best > self.best + self.min_delta:
            self.best  = current_best
            self.stale = 0
            return False
        self.stale += 1
        return self.stale >= self.patience

    def inject_diversity(
        self,
        population: list[np.ndarray],
        fitness: list[float],
        genome_size: int,
        elite_count: int,
    ) -> list[np.ndarray]:
        """
        Substitui 40% da população mantendo os melhores intactos.
        20% → mutação forte dos elites (Cauchy, σ grande)
        20% → completamente aleatório (Kaiming)
        """
        combined = sorted(zip(population, fitness), key=lambda x: x[1], reverse=True)
        elites   = [g.copy() for g, _ in combined[:elite_count]]

        n_replace   = int(len(population) * 0.40)
        n_strong    = n_replace // 2
        n_random    = n_replace - n_strong

        injected = []

        # Mutação forte com distribuição de Cauchy (caudas pesadas = saltos maiores)
        for i in range(n_strong):
            base  = elites[i % len(elites)].copy()
            # Cauchy: mais provável de fazer saltos grandes que Gaussiana
            noise = np.random.standard_cauchy(genome_size) * 0.05
            noise = np.clip(noise, -0.5, 0.5)  # limita os outliers extremos
            injected.append(base + noise)

        # Indivíduos completamente novos (evita ficar preso na mesma bacia)
        for _ in range(n_random):
            injected.append(np.random.randn(genome_size) * 0.5)

        # Monta nova população: elites + sobreviventes + injetados
        survivors = [g.copy() for g, _ in combined[elite_count: len(population) - n_replace]]
        new_pop   = elites + survivors + injected

        self.stale = 0
        return new_pop


# ---------------------------------------------------------------------------
# TREINO GA MELHORADO
# ---------------------------------------------------------------------------
def train_ga(genome_size: int, boundaries: list[tuple[int, int]]):
    print(
        f"\n{'='*60}\n"
        f"  NEUROEVOLUÇÃO (GA Melhorado) — Dificuldade: {DIFFICULTY}\n"
        f"  Pop: {POPULATION_SIZE} | Gens: {GENERATIONS} | Eval: {GAMES_PER_EVAL} jogos\n"
        f"  Workers: {N_WORKERS} | Crossover: POR UNIDADE (filtro/neurônio)\n"
        f"  Confirmação de recorde: {RECORD_CONFIRM} jogos extras\n"
        f"{'='*60}\n",
        flush=True
    )

    timestamp   = datetime.now().strftime("%Y-%m-%d_%H-%M")
    diff_slug   = DIFFICULTY.replace(" ", "_")
    log_dir     = os.path.join("logs",    diff_slug, timestamp)
    genomes_dir = os.path.join("genomas", diff_slug, timestamp)
    os.makedirs(log_dir,     exist_ok=True)
    os.makedirs(genomes_dir, exist_ok=True)
    log_path    = os.path.join(log_dir, "training_log.json")

    log_data = {
        "mode":           "GA_melhorado",
        "difficulty":     DIFFICULTY,
        "population":     POPULATION_SIZE,
        "games_per_eval": GAMES_PER_EVAL,
        "genome_size":    genome_size,
        "timestamp":      timestamp,
        "generations":    []
    }

    population    = [np.random.randn(genome_size) * 0.5 for _ in range(POPULATION_SIZE)]
    best_all_time = -float('inf')
    stag_guard    = StagnationGuard(patience=30, min_delta=15.0)

    for gen in range(1, GENERATIONS + 1):

        # Cronograma de mutação adaptativo
        progress = gen / GENERATIONS
        if progress < 0.20:
            mut_rate, mut_power, phase = 0.08, 0.12, "Exploração  "
        elif progress < 0.60:
            mut_rate, mut_power, phase = 0.05, 0.08, "Convergência"
        elif progress < 0.85:
            mut_rate, mut_power, phase = 0.03, 0.05, "Refinamento "
        else:
            mut_rate, mut_power, phase = 0.02, 0.03, "Polimento   "

        t0 = time.time()

        # Avaliação paralela
        with Pool(processes=N_WORKERS) as pool:
            fitness_values = pool.map(evaluate_genome, population)

        fitness_results = list(zip(population, fitness_values))
        fitness_results.sort(key=lambda x: x[1], reverse=True)

        best_gen_score = fitness_results[0][1]
        avg_score      = sum(f for _, f in fitness_results) / POPULATION_SIZE
        elapsed        = time.time() - t0

        # Salva melhor de todos os tempos — com confirmação anti-ruído
        record_marker = ""
        if best_gen_score > best_all_time:
            # Re-avalia o candidato com RECORD_CONFIRM jogos antes de aceitar.
            # Evita gravar um genoma mediano que teve uma avaliação sortuda.
            if RECORD_CONFIRM > 0:
                best_genome   = fitness_results[0][0]
                confirm_score = evaluate_genome_n(best_genome, RECORD_CONFIRM)
                # Aceita o recorde só se a confirmação também superar o anterior
                if confirm_score > best_all_time:
                    best_all_time       = confirm_score
                    stag_guard.best     = best_gen_score   # reseta baseline com score real
                    stag_guard.stale    = 0                # zera contagem de estagnação
                    with open("neuro_winner.pkl", "wb") as f:
                        pickle.dump(best_genome, f)
                    record_marker = f" ★ RECORDE (conf: {confirm_score:.1f})"
            else:
                best_all_time = best_gen_score
                with open("neuro_winner.pkl", "wb") as f:
                    pickle.dump(fitness_results[0][0], f)
                record_marker = " ★ RECORDE"

        # Detecta e trata estagnação
        stagnated = stag_guard.update(best_gen_score)
        stag_str  = ""
        if stagnated:
            pop_fitness = [f for _, f in fitness_results]
            population  = stag_guard.inject_diversity(
                [g for g, _ in fitness_results],
                pop_fitness,
                genome_size,
                ELITISM,
            )
            stag_str = f" [DIVERSIDADE INJETADA — {stag_guard.patience} gens sem melhora]"

        print(
            f"Gen {gen:4d}/{GENERATIONS} [{phase}] "
            f"Melhor: {best_gen_score:7.1f} | "
            f"Média: {avg_score:7.1f} | "
            f"{elapsed:.1f}s"
            f"{record_marker}{stag_str}",
            flush=True
        )

        is_record   = record_marker != ""
        is_interval = (gen % 10 == 0)

        log_data["generations"].append({
            "gen":       gen,
            "best":      round(best_gen_score, 2),
            "avg":       round(avg_score, 2),
            "phase":     phase.strip(),
            "elapsed":   round(elapsed, 1),
            "record":    is_record,
            "stagnated": stagnated,
        })
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)

        if (is_record or is_interval) and not stagnated:
            suffix   = "_recorde" if is_record else ""
            pkl_path = os.path.join(genomes_dir, f"gen_{gen:04d}{suffix}.pkl")
            with open(pkl_path, "wb") as f:
                pickle.dump(fitness_results[0][0].copy(), f)

        if stagnated:
            # Pula reprodução normal — a pop já foi renovada acima
            continue

        # ── REPRODUÇÃO ──────────────────────────────────────────────────────
        sorted_pop     = [g for g, _ in fitness_results]
        sorted_fitness = [f for _, f in fitness_results]
        new_pop        = []

        # Elitismo: os melhores passam intactos
        for i in range(ELITISM):
            new_pop.append(sorted_pop[i].copy())

        while len(new_pop) < POPULATION_SIZE:
            use_cross = random.random() < 0.70

            if use_cross:
                # ── Crossover POR UNIDADE (filtro/neurônio) ──
                p1    = tournament_select(sorted_pop, sorted_fitness, k=4)
                p2    = tournament_select(sorted_pop, sorted_fitness, k=4)
                child = unit_crossover(p1, p2, boundaries)
            else:
                # Clonagem com mutação mais forte (exploração local)
                child = tournament_select(sorted_pop, sorted_fitness, k=4).copy()

            # Mutação Gaussiana padrão
            mut_mask = np.random.rand(genome_size) < mut_rate
            if mut_mask.any():
                child[mut_mask] += np.random.randn(mut_mask.sum()) * mut_power

            new_pop.append(child)

        population = new_pop

    print(f"\nTreino concluído. Melhor modelo em 'neuro_winner.pkl'", flush=True)


# ---------------------------------------------------------------------------
# TREINO CMA-ES  (alternativa superior para alta dimensionalidade)
# ---------------------------------------------------------------------------
def train_cmaes(genome_size: int):
    """
    CMA-ES (Covariance Matrix Adaptation Evolution Strategy).

    Por que CMA-ES é melhor que GA para 60k pesos:
      O GA trata cada gene como independente. O CMA-ES aprende a correlação
      entre pesos durante o treino e adapta a distribuição de busca para
      explorar direções promissoras no espaço de parâmetros.

      É o algoritmo evolutivo estado-da-arte para otimização contínua de
      alta dimensão — exatamente o nosso problema.

    Limitação: o CMA-ES vanilla não paraleliza tão bem quanto o GA.
    Usamos popsize grande para compensar.

    Requer: pip install cma
    """
    try:
        import cma  # type: ignore[import]
    except ImportError:
        print("ERRO: CMA-ES requer 'pip install cma'. Alternativa: use TRAINING_MODE='GA'")
        sys.exit(1)

    print(
        f"\n{'='*60}\n"
        f"  NEUROEVOLUÇÃO (CMA-ES) — Dificuldade: {DIFFICULTY}\n"
        f"  Dimensão: {genome_size} | Eval: {GAMES_PER_EVAL} jogos/indivíduo\n"
        f"  Workers: {N_WORKERS}\n"
        f"{'='*60}\n",
        flush=True
    )

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    diff_slug = DIFFICULTY.replace(" ", "_")
    log_dir   = os.path.join("logs", diff_slug, f"cmaes_{timestamp}")
    os.makedirs(log_dir, exist_ok=True)
    log_path  = os.path.join(log_dir, "training_log.json")

    log_data = {
        "mode":       "CMAES",
        "difficulty": DIFFICULTY,
        "timestamp":  timestamp,
        "iterations": []
    }

    # sigma0=0.3: passo inicial — o CMA vai ajustar sozinho depois
    x0    = np.zeros(genome_size)
    sigma = 0.3

    # popsize = 4 + floor(3 * ln(N)) é o default do CMA-ES
    # Para 60k dimensões isso dá ~37 — aumentamos um pouco
    popsize = max(50, 4 + int(3 * np.log(genome_size)))

    es = cma.CMAEvolutionStrategy(
        x0,
        sigma,
        {
            "popsize":       popsize,
            "maxiter":       GENERATIONS,
            "tolx":          1e-8,
            "tolfun":        1e-8,
            "verbose":       -9,    # silencia o output interno do cma
        },
    )

    best_all_time = -float('inf')
    gen           = 0

    while not es.stop():
        gen      += 1
        solutions = es.ask()    # lista de candidatos desta geração

        t0 = time.time()
        with Pool(processes=N_WORKERS) as pool:
            # CMA-ES minimiza — invertemos o sinal do fitness
            neg_fitness = pool.map(
                _neg_evaluate,
                [(np.array(s),) for s in solutions]
            )
        elapsed = time.time() - t0

        es.tell(solutions, neg_fitness)

        best_neg  = min(neg_fitness)
        best_score = -best_neg
        avg_score  = -sum(neg_fitness) / len(neg_fitness)

        record_marker = ""
        if best_score > best_all_time:
            best_all_time = best_score
            best_idx      = neg_fitness.index(best_neg)
            with open("neuro_winner.pkl", "wb") as f:
                pickle.dump(np.array(solutions[best_idx]), f)
            record_marker = " ★ RECORDE"

        print(
            f"Gen {gen:4d} [CMA-ES] "
            f"Melhor: {best_score:7.1f} | "
            f"Média: {avg_score:7.1f} | "
            f"σ: {es.sigma:.4f} | "
            f"{elapsed:.1f}s{record_marker}",
            flush=True
        )

        log_data["iterations"].append({
            "gen":     gen,
            "best":    round(best_score, 2),
            "avg":     round(avg_score, 2),
            "sigma":   round(es.sigma, 5),
            "elapsed": round(elapsed, 1),
            "record":  record_marker != "",
        })
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)

    print(f"\nCMA-ES concluído. Melhor modelo em 'neuro_winner.pkl'", flush=True)


def evaluate_genome_n(genome: np.ndarray, n: int) -> float:
    """
    Avalia um genoma com n jogos em vez de GAMES_PER_EVAL.
    Usado para confirmar recordes antes de salvar.
    """
    original = globals()['GAMES_PER_EVAL']
    # Roda diretamente sem alterar a global — replica a lógica de evaluate_genome
    total_score = 0.0
    safe_cells  = None
    for _ in range(n):
        game   = GameEngine.from_difficulty(DIFFICULTY)
        solver = NeuroSolver(game)
        solver.set_weights(genome)
        if safe_cells is None:
            safe_cells = game.rows * game.cols - game.num_bombs
        start = game.get_safe_start()
        if start:
            game.reveal(*start)
        score          = 0.0
        game_lost      = False
        milestones_hit = set()
        for _ in range(500):
            prev_flags    = game.flags.copy()
            prev_revealed = game.cells_revealed
            if not solver.make_move():
                break
            new_flags = game.flags - prev_flags
            flag_fatal = any(f not in game.bomb_positions for f in new_flags)
            if flag_fatal:
                score    += SCORE_FLAG_WRONG * len(new_flags)
                game_lost = True
                break
            diff = game.cells_revealed - prev_revealed
            if diff > 0:
                score += diff * SCORE_REVEAL_SAFE
            progress = game.cells_revealed / safe_cells
            for threshold, bonus in MILESTONES:
                if threshold not in milestones_hit and progress >= threshold:
                    score += bonus
                    milestones_hit.add(threshold)
            if game.game_over_flag:
                score += SCORE_VICTORY if game.won else 0
                if not game.won:
                    game_lost = True
                break
        if game_lost:
            hidden = game.rows * game.cols - game.cells_revealed
            score += -50.0 - (hidden * 0.5)
        total_score += max(-300.0, score)
    return total_score / n


def _neg_evaluate(args: tuple) -> float:
    """Wrapper que inverte o sinal do fitness para o CMA-ES (que minimiza)."""
    genome = args[0]
    return -evaluate_genome(genome)


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _tmp        = NeuroSolver(GameEngine.from_difficulty(DIFFICULTY))
    genome_size = len(_tmp.get_weights())
    boundaries  = get_unit_boundaries(genome_size)

    print(f"Genoma: {genome_size} pesos | {len(boundaries)} unidades de crossover", flush=True)
    print(
        f"  (antes: 10 pontos de corte por camada → agora: {len(boundaries)} por unidade)",
        flush=True
    )

    if TRAINING_MODE == "CMAES":
        train_cmaes(genome_size)
    else:
        train_ga(genome_size, boundaries)