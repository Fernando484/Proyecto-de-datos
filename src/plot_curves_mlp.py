"""
plot_curves_mlp.py - Curvas de aprendizaje del MLP sobre Word2Vec.

Lee los historiales que guarda mlp_w2v.py (results/mlp_w2v_history_nivel{1,2}.json)
y dibuja, sin reentrenar nada:
    - pérdida de entrenamiento y de validación por época
    - macro-F1 de validación por época
con una línea vertical en la mejor época (la que se usa como modelo final).

Salida: figures/mlp_w2v_curvas_nivel{1,2}.png

Uso (desde la raíz del repo o desde src/):
    python src/plot_curves_mlp.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no necesita pantalla
import matplotlib.pyplot as plt

from config import RESULTS_DIR, FIGURES_DIR


def plot_history(nivel, results_dir=RESULTS_DIR, figures_dir=FIGURES_DIR):
    path = Path(results_dir) / f"mlp_w2v_history_nivel{nivel}.json"
    if not path.exists():
        print(f"Nivel {nivel}: no existe {path}, se omite "
              f"(ejecuta antes: python src/mlp_w2v.py --nivel {nivel})")
        return None

    with open(path, encoding="utf-8") as f:
        h = json.load(f)

    epocas = list(range(1, len(h["train_loss"]) + 1))
    best = h["best_epoch"]               # época con mejor macro-F1 de validación (1 = primera)
    best_f1 = h["val_macro_f1"][best - 1]
    cfg = h.get("cfg", {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # --- pérdida ---
    ax1.plot(epocas, h["train_loss"], label="entrenamiento")
    ax1.plot(epocas, h["val_loss"], label="validación")
    ax1.axvline(best, color="gray", linestyle="--", label=f"mejor época ({best})")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Pérdida (entropía cruzada)")
    ax1.set_title("Curva de aprendizaje: pérdida")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # --- macro-F1 de validación ---
    ax2.plot(epocas, h["val_macro_f1"], color="tab:green", label="validación")
    ax2.axvline(best, color="gray", linestyle="--", label=f"mejor época ({best})")
    ax2.scatter([best], [best_f1], color="gray", zorder=3)
    ax2.set_xlabel("Época")
    ax2.set_ylabel("macro-F1")
    ax2.set_title(f"macro-F1 de validación (máx. {best_f1:.4f})")
    ax2.legend()
    ax2.grid(alpha=0.3)

    titulo = f"MLP sobre Word2Vec (GloVe-300), nivel {nivel}"
    if cfg:
        titulo += (f"\nhidden={tuple(cfg['hidden'])}, dropout={cfg['dropout']}, "
                   f"lr={cfg['lr']}, weight_decay={cfg['weight_decay']}, "
                   f"batch={cfg['batch_size']}")
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"mlp_w2v_curvas_nivel{nivel}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Nivel {nivel}: figura guardada en {out}  "
          f"(épocas entrenadas: {len(epocas)}, mejor época: {best})")
    return out


if __name__ == "__main__":
    for nivel in (2, 1):
        plot_history(nivel)
