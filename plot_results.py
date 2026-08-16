import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import glob
import os

# Load all experiment CSVs
files = glob.glob('results/hybrid_*.csv')
dfs = []
for f in files:
    df = pd.read_csv(f)
    dfs.append(df)

all_results = pd.concat(dfs, ignore_index=True)

# Average by model
summary = all_results.groupby('model').agg(
    avg_llm=('llm_s', 'mean'),
    avg_total=('total_s', 'mean'),
    avg_embed=('embed_ms', 'mean'),
    avg_retrieve=('retrieve_ms', 'mean')
).reset_index()

# Define order and quality scores (manual eval)
model_order = ['Q4', 'PHI3', 'TINY']
quality = {'Q4': 9, 'PHI3': 7, 'TINY': 5}
labels = {'Q4': 'Mistral 7B Q4', 'PHI3': 'Phi-3 Mini Q4', 'TINY': 'TinyLlama Q4'}
colors = {'Q4': '#2563EB', 'PHI3': '#16A34A', 'TINY': '#DC2626'}

summary = summary.set_index('model').loc[model_order].reset_index()

os.makedirs('results/charts', exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('RAG Performance Study — Model Comparison\n(Hybrid BM25+FAISS Retrieval, k=3, α=0.7)',
             fontsize=13, fontweight='bold', y=1.02)

# Chart 1 — LLM Inference Time
ax1 = axes[0]
bars = ax1.bar([labels[m] for m in summary['model']],
               summary['avg_llm'],
               color=[colors[m] for m in summary['model']],
               width=0.5, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, summary['avg_llm']):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{val:.1f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax1.set_title('Avg LLM Inference Time', fontsize=11, fontweight='bold')
ax1.set_ylabel('Seconds')
ax1.set_ylim(0, max(summary['avg_llm']) * 1.2)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.tick_params(axis='x', rotation=15)

# Chart 2 — Speedup vs Q4 baseline
ax2 = axes[1]
baseline = summary[summary['model'] == 'Q4']['avg_llm'].values[0]
speedups = [baseline / v for v in summary['avg_llm']]
bars2 = ax2.bar([labels[m] for m in summary['model']],
                speedups,
                color=[colors[m] for m in summary['model']],
                width=0.5, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars2, speedups):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
             f'{val:.1f}×', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax2.axhline(y=1, color='gray', linestyle='--', alpha=0.5, label='baseline')
ax2.set_title('Speedup vs Mistral 7B Baseline', fontsize=11, fontweight='bold')
ax2.set_ylabel('Speedup (×)')
ax2.set_ylim(0, max(speedups) * 1.2)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.tick_params(axis='x', rotation=15)

# Chart 3 — Speed vs Quality tradeoff
ax3 = axes[2]
for m in model_order:
    row = summary[summary['model'] == m].iloc[0]
    ax3.scatter(row['avg_llm'], quality[m],
                color=colors[m], s=200, zorder=5, label=labels[m])
    ax3.annotate(labels[m],
                 (row['avg_llm'], quality[m]),
                 textcoords='offset points', xytext=(8, 0),
                 fontsize=9, color=colors[m])

ax3.set_xlabel('Avg LLM Time (s) →  slower', fontsize=10)
ax3.set_ylabel('Answer Quality (/ 10) →  better', fontsize=10)
ax3.set_title('Speed vs Quality Tradeoff', fontsize=11, fontweight='bold')
ax3.set_xlim(0, max(summary['avg_llm']) * 1.15)
ax3.set_ylim(0, 11)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/charts/model_comparison.png', dpi=150, bbox_inches='tight')
print("Chart saved → results/charts/model_comparison.png")

# Print summary table
print("\nFinal Results Table:")
print(f"{'Model':<20} {'Avg LLM':>10} {'Speedup':>10} {'Quality':>10}")
print("-" * 52)
for m in model_order:
    row = summary[summary['model'] == m].iloc[0]
    spd = baseline / row['avg_llm']
    print(f"{labels[m]:<20} {row['avg_llm']:>9.1f}s {spd:>9.1f}× {quality[m]:>9}/10")
