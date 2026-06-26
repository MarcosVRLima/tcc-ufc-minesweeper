import json
import matplotlib.pyplot as plt
import seaborn as sns

def plot_training_history(json_filepath):
    # 1. Carregar os dados do JSON
    try:
        with open(json_filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Erro: O arquivo '{json_filepath}' não foi encontrado.")
        return
    
    history = data.get("history", [])
    if not history:
        print("Nenhum histórico encontrado no JSON.")
        return

    # Extrair as métricas
    epochs = [item["epoch"] for item in history]
    losses = [item["loss"] for item in history]
    lrs = [item["lr"] for item in history]
    
    # Encontrar o melhor modelo geral (menor Loss)
    best_loss = min(losses)
    best_epoch = epochs[losses.index(best_loss)]

    # 2. Configurar o estilo visual (estilo artigo acadêmico)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Título principal pegando a dificuldade direto do JSON
    dificuldade = data.get('difficulty', 'Desconhecida')
    fig.suptitle(f"Histórico de Treinamento - CNN Supervisionada ({dificuldade})", 
                 fontsize=16, fontweight='bold', y=0.95)

    # --- PAINEL 1: Loss vs Época ---
    ax1.plot(epochs, losses, color='#2ca02c', linewidth=2, label='Training Loss')
    
    # Destacar o ponto de Early Stopping (Melhor Modelo)
    ax1.scatter(best_epoch, best_loss, color='red', s=100, zorder=5, 
                label=f'Melhor Modelo (Época {best_epoch})')
    
    # Anotação de texto no ponto ótimo
    ax1.annotate(f'Loss: {best_loss:.4f}', 
                 xy=(best_epoch, best_loss), 
                 xytext=(best_epoch + 5, best_loss + 0.015),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6),
                 fontsize=10, fontweight='bold')

    ax1.set_ylabel('BCE Loss', fontweight='bold')
    ax1.set_title('Evolução do Erro (Loss)', fontweight='bold')
    ax1.legend(loc="upper right")
    
    # Destacar a piora progressiva dos fundos (Overfitting)
    # Pegando os fundos de cada ciclo (aproximadamente a cada 20 épocas)
    ciclos_fundos = [ep for ep in epochs if ep % 20 == 2 and ep > 2]
    for ep in ciclos_fundos:
        if ep in epochs:
            idx = epochs.index(ep)
            ax1.scatter(ep, losses[idx], color='orange', s=40, zorder=4, alpha=0.9)

    # --- PAINEL 2: Learning Rate vs Época ---
    ax2.plot(epochs, lrs, color='#1f77b4', linewidth=2, label='Learning Rate')
    ax2.fill_between(epochs, lrs, color='#1f77b4', alpha=0.1)
    
    ax2.set_xlabel('Épocas', fontweight='bold')
    ax2.set_ylabel('Taxa de Aprendizado (LR)', fontweight='bold')
    ax2.set_title('Comportamento do Scheduler (Cosine Annealing com Restarts)', fontweight='bold')
    ax2.ticklabel_format(axis='y', style='sci', scilimits=(0,0)) # Formato científico no eixo Y
    
    # Linha vertical cruzando os dois gráficos para marcar a época ótima
    ax1.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5)
    ax2.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5)

    # Ajustes finais e salvar
    plt.tight_layout()
    plt.subplots_adjust(top=0.90)
    
    # Salva a imagem em alta resolução (ideal para LaTeX ou Word)
    output_filename = "training_curve.png"
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Gráfico gerado com sucesso e salvo como '{output_filename}'")
    
    plt.show()

# Executa a função passando o nome exato do seu arquivo
plot_training_history("training_log.json")