"""
English (IMDb) vs Korean (NSMC) 결과 비교 시각화
- 같은 train_size=20k, 같은 모델 구조
- SVO(영어) vs SOV(한국어) 어순 효과 확인
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams.update({"font.size": 12, "figure.dpi": 130})

# ── 실험 결과 (직접 입력) ─────────────────────────────────
configs = ["last hidden", "mean pooling", "mean+bidir"]

# IMDb (English, train=20k, test=10k)
imdb_acc  = [0.8064, 0.8664, 0.8746]

# NSMC (Korean, train=20k, exp_c 결과)
nsmc_acc  = [0.7600, 0.7549, 0.7631]

x = np.arange(len(configs))
width = 0.35
colors_en = ["#4C72B0", "#4C72B0", "#4C72B0"]
colors_ko = ["#DD8452", "#DD8452", "#DD8452"]
alphas = [0.5, 0.75, 1.0]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)

# ── 왼쪽: 나란히 bar chart ───────────────────────────────
ax = axes[0]
bars_en = ax.bar(x - width/2, imdb_acc, width, label="English (IMDb)",
                 color="#4C72B0", alpha=0.85, edgecolor="white")
bars_ko = ax.bar(x + width/2, nsmc_acc, width, label="Korean (NSMC)",
                 color="#DD8452", alpha=0.85, edgecolor="white")

for bar, v in zip(bars_en, imdb_acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{v:.3f}", ha="center", va="bottom", fontsize=10)
for bar, v in zip(bars_ko, nsmc_acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{v:.3f}", ha="center", va="bottom", fontsize=10)

ax.set_xticks(x)
ax.set_xticklabels(configs, rotation=10, ha="right")
ax.set_ylabel("Test Accuracy")
ax.set_title("English vs Korean: Test Accuracy\n(train=20k, LSTM)")
ax.set_ylim(0.70, 0.91)
ax.legend()
ax.grid(True, alpha=0.3, axis="y")

# ── 오른쪽: 순위 변화 (bump chart) ──────────────────────
ax2 = axes[1]
ranks_en = [3, 2, 1]   # last=3위, mean=2위, bidir=1위
ranks_ko = [1, 3, 2]   # last=1위, mean=3위, bidir=2위

ko_colors = ["#E74C3C", "#E67E22", "#27AE60"]

for i, (config, re, rk, c) in enumerate(zip(configs, ranks_en, ranks_ko, ko_colors)):
    ax2.plot([0, 1], [re, rk], "-o", color=c, linewidth=2.5, markersize=10, label=config)
    ax2.text(-0.08, re, f"{config}\n(rank {re})", ha="right", va="center", fontsize=9, color=c)
    ax2.text(1.08, rk, f"rank {rk}", ha="left", va="center", fontsize=9, color=c)

ax2.set_xlim(-0.5, 1.5)
ax2.set_ylim(0.5, 3.5)
ax2.set_yticks([1, 2, 3])
ax2.set_yticklabels(["1위", "2위", "3위"])
ax2.invert_yaxis()
ax2.set_xticks([0, 1])
ax2.set_xticklabels(["영어 (SVO)", "한국어 (SOV)"], fontsize=12)
ax2.set_title("순위 변화: SVO vs SOV 어순 효과")
ax2.grid(True, alpha=0.2, axis="y")
ax2.legend(loc="upper right", fontsize=9)

plt.tight_layout()
plt.savefig("plot_lang_compare.png", bbox_inches="tight")
print("저장 완료: plot_lang_compare.png")
