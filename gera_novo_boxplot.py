import matplotlib.pyplot as plt
import json
import numpy as np

# 1. Carregar as listas de acurácias dos seus logs (exemplo de estrutura)
# Substitua pelas rotinas reais que lêem os seus arquivos JSON filtrados do modo Difícil
def carregar_dados_acuracia(caminho_json):
    # Essa função deve retornar a lista com os 10.000 valores de acurácia de cada run
    with open(caminho_json, 'r', encoding='utf-8') as f:
        dados = json.load(f)
    # Supondo que seu JSON guarde a lista de acurácias de cada partida
    return dados["lista_de_acuracias_filtradas"] 

# Se você não quiser ler dos arquivos agora, pode simular com as métricas reais dos seus logs:
# (Para o boxplot real, use as listas de 10.000 números que geraram as médias de 61.6%, 38.3%, 60.3% e 31.5%)
acuracias_heuristica = carregar_dados_acuracia("logs/heuristico_dificil_filtered.json")
acuracias_probabilistico = carregar_dados_acuracia("logs/probabilistico_dificil_filtered.json")
acuracias_supervisionado = carregar_dados_acuracia("logs/supervisionado_dificil_filtered.json")
acuracias_neuroevolucao = carregar_dados_acuracia("logs/neuroevo_dificil_filtered.json")

# 2. Agrupar os dados e definir os rótulos do eixo X
dados_combinados = [
    acuracias_heuristica, 
    acuracias_probabilistico, 
    acuracias_supervisionado, 
    acuracias_neuroevolucao
]

labels = [
    "Heurística Básica", 
    "Probabilístico", 
    "Supervisionado (CNN)", 
    "Neuroevolução"
]

# 3. Configurar a figura do Matplotlib
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

# Criar os boxplots com entalhe (notch) para destacar a confiança da mediana
box = ax.boxplot(dados_combinados, labels=labels, notch=True, patch_artist=True,
                 medianprops=dict(color="red", linewidth=2),
                 flierprops=dict(marker='o', markersize=3, alpha=0.3))

# 4. Customizar as cores das caixas para combinarem com os slides
# Cores: Grafite/Azul/Verde/Laranja
cores = ["#1a252c", "#4a90e2", "#009688", "#e67e22"]
for patch, color in zip(box['boxes'], cores):
    patch.set_facecolor(color)
    patch.set_alpha(0.85)

# 5. Adicionar os valores das médias textuais no gráfico para auxiliar a banca
medias = [61.62, 38.38, 60.30, 31.54]
for i, media in enumerate(medias):
    ax.text(i + 1.2, media, f"Média: {media}%", 
            color="blue", weight="bold", va="center")

# 6. Ajustes finos de layout acadêmico
ax.set_title("Consistência da Acurácia no Nível Difícil (Filtrado)", fontsize=14, pad=15, weight="bold")
ax.set_ylabel("Acurácia (%)", fontsize=12)
ax.set_ylim(-5, 105)
ax.grid(axis='y', linestyle='--', alpha=0.7)

# Remover bordas desnecessárias
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 7. Salvar diretamente na pasta do seu projeto TCC
plt.tight_layout()
plt.savefig("figuras/boxplots-comportamento.png", bbox_inches='tight')
plt.show()