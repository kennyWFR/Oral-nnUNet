# -*- coding: utf-8 -*-
"""Generate educational explanation figures for the technical scheme document."""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Ellipse
import numpy as np

OUT = Path(__file__).resolve().parent / "tech_scheme_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def save(fig, name):
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print("saved", path.name)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.set_title("定稿技术流程（讲解用）", fontsize=14, pad=10)

    boxes = [
        (0.2, "CT\n分割/点", "#E8F1F8"),
        (2.0, "几何24\n+组学1316", "#E8F1F8"),
        (3.8, "折内\nSpearman\ntop100", "#FFF4E0"),
        (5.6, "mRMR-FCQ\nk=12", "#FFF4E0"),
        (7.4, "BalancedRF", "#E8F5E9"),
        (9.2, "4折OOF\n指标", "#F3E5F5"),
        (10.8, "SHAP\n解释", "#FCE4EC"),
    ]
    for x, text, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.9), 1.5, 1.4, boxstyle="round,pad=0.04,rounding_size=0.15",
                                    facecolor=c, edgecolor="#555", linewidth=1.2))
        ax.text(x + 0.75, 1.6, text, ha="center", va="center", fontsize=9)

    for i in range(len(boxes) - 1):
        x0 = boxes[i][0] + 1.5
        x1 = boxes[i + 1][0]
        ax.annotate("", xy=(x1, 1.6), xytext=(x0, 1.6),
                    arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))

    ax.text(6, 0.35, "黄色=防泄漏的特征筛选；绿色=分类器；紫色=诚实评估；粉色=事后解释",
            ha="center", fontsize=9, color="#444")
    save(fig, "01_pipeline.png")


def fig_oof():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: 4-fold
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)
    ax.axis("off")
    ax.set_title("分层 4 折交叉验证", fontsize=12)

    colors = {"train": "#90CAF9", "test": "#EF9A9A"}
    fold_layout = [
        ["test", "train", "train", "train"],
        ["train", "test", "train", "train"],
        ["train", "train", "test", "train"],
        ["train", "train", "train", "test"],
    ]
    for fi, row in enumerate(fold_layout):
        y = 4.2 - fi * 1.0
        ax.text(0.3, y + 0.25, f"折{fi+1}", fontsize=10, va="center")
        for j, kind in enumerate(row):
            x = 1.5 + j * 1.9
            ax.add_patch(FancyBboxPatch((x, y), 1.7, 0.7, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor=colors[kind], edgecolor="#444"))
            ax.text(x + 0.85, y + 0.35, "测试" if kind == "test" else "训练",
                    ha="center", va="center", fontsize=9)

    ax.add_patch(Rectangle((1.5, 0.35), 0.5, 0.35, facecolor=colors["train"], edgecolor="#444"))
    ax.text(2.2, 0.5, "训练（可见标签，可学）", va="center", fontsize=9)
    ax.add_patch(Rectangle((5.5, 0.35), 0.5, 0.35, facecolor=colors["test"], edgecolor="#444"))
    ax.text(6.2, 0.5, "测试（本折不参与训练）", va="center", fontsize=9)

    # Right: OOF assemble
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)
    ax.axis("off")
    ax.set_title("拼成 OOF：每人恰好预测一次", fontsize=12)

    ax.text(5, 5.0, "全队列 53 例", ha="center", fontsize=11, fontweight="bold")
    for i, (lab, y) in enumerate([("折1测试预测", 3.8), ("折2测试预测", 2.9),
                                   ("折3测试预测", 2.0), ("折4测试预测", 1.1)]):
        ax.add_patch(FancyBboxPatch((1.5, y), 7, 0.7, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor="#FFECB3", edgecolor="#444"))
        ax.text(5, y + 0.35, lab, ha="center", va="center", fontsize=10)

    ax.annotate("", xy=(5, 0.55), xytext=(5, 1.1),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))
    ax.text(5, 0.25, "拼接 → OOF 预测向量 → 算 QWK / Acc …", ha="center", fontsize=10, color="#333")

    fig.suptitle("OOF（Out-of-Fold）基本原理", fontsize=14, y=1.02)
    save(fig, "02_oof.png")


def fig_spearman():
    rng = np.random.default_rng(0)
    # Simulate: feature values and ordinal labels with monotonic trend + noise
    n = 12
    y = np.array([1, 1, 1, 2, 2, 2, 4, 4, 5, 5, 5, 5])
    x = y + rng.normal(0, 0.8, size=n)
    # ranks
    def rankdata(a):
        order = np.argsort(a)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(a) + 1)
        return ranks

    rx, ry = rankdata(x), rankdata(y)
    # Pearson on ranks = Spearman
    rx_c, ry_c = rx - rx.mean(), ry - ry.mean()
    rho = np.sum(rx_c * ry_c) / np.sqrt(np.sum(rx_c**2) * np.sum(ry_c**2))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    ax = axes[0]
    ax.scatter(x, y, s=60, c="#1976D2", zorder=3)
    for i in range(n):
        ax.annotate(f"{i+1}", (x[i], y[i]), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("特征值 x（如某组学）")
    ax.set_ylabel("难度标签 y（1–5）")
    ax.set_title("原始数值散点（可非线性、可有序）")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.scatter(rx, ry, s=60, c="#C62828", zorder=3)
    # fit line for illustration
    coef = np.polyfit(rx, ry, 1)
    xs = np.linspace(1, n, 50)
    ax.plot(xs, coef[0] * xs + coef[1], "--", color="#888", lw=1.5)
    ax.set_xlabel("x 的秩次 rank(x)")
    ax.set_ylabel("y 的秩次 rank(y)")
    ax.set_title(f"改成秩次后再算相关 → Spearman ρ ≈ {rho:.2f}")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Spearman 相关：先排序成名次，再看名次是否一起升/降", fontsize=13, y=1.02)
    fig.text(0.5, -0.02,
             r"公式：$\rho = \mathrm{Pearson}\!\left(\mathrm{rank}(x),\ \mathrm{rank}(y)\right)$"
             "　｜　本课题：对每个组学与难度算 |ρ|，取 top-100 预筛",
             ha="center", fontsize=10)
    save(fig, "03_spearman.png")


def fig_mrmr():
    fig = plt.figure(figsize=(11, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.25)

    # Left: greedy process
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("mRMR-FCQ 逐步挑选（示意）", fontsize=12)

    # pool
    ax.add_patch(FancyBboxPatch((0.3, 6.5), 4.2, 3.0, boxstyle="round,pad=0.05,rounding_size=0.15",
                                facecolor="#ECEFF1", edgecolor="#555"))
    ax.text(2.4, 9.1, "候选池（Spearman top-100）", ha="center", fontsize=10, fontweight="bold")
    for i, name in enumerate(["f1", "f2", "f3", "f4", "f5", "…"]):
        ax.add_patch(Circle((0.9 + (i % 3) * 1.2, 8.2 - (i // 3) * 1.0), 0.35,
                            facecolor="#BBDEFB", edgecolor="#1565C0"))
        ax.text(0.9 + (i % 3) * 1.2, 8.2 - (i // 3) * 1.0, name, ha="center", va="center", fontsize=8)

    # selected
    ax.add_patch(FancyBboxPatch((5.5, 6.5), 4.0, 3.0, boxstyle="round,pad=0.05,rounding_size=0.15",
                                facecolor="#E8F5E9", edgecolor="#2E7D32"))
    ax.text(7.5, 9.1, "已选集合 S（目标 k=12）", ha="center", fontsize=10, fontweight="bold")
    for i, name in enumerate(["fA", "fB"]):
        ax.add_patch(Circle((6.3 + i * 1.3, 7.7), 0.4, facecolor="#A5D6A7", edgecolor="#2E7D32"))
        ax.text(6.3 + i * 1.3, 7.7, name, ha="center", va="center", fontsize=9)

    ax.annotate("每轮选使 FCQ 最大的特征加入 S",
                xy=(5.5, 7.7), xytext=(2.4, 5.8),
                fontsize=9, ha="center",
                arrowprops=dict(arrowstyle="->", color="#333"))

    # steps
    steps = [
        "① 相关：特征与难度标签 y 的相关越大越好（Relevance）",
        "② 冗余：候选特征与已选 S 中特征的平均相关越小越好（Redundancy）",
        "③ FCQ 分数 = 相关 / 平均冗余（商式）；取分数最高者加入 S",
        "④ 重复直到 |S|=12",
    ]
    for i, t in enumerate(steps):
        ax.text(0.4, 4.6 - i * 0.85, t, fontsize=9, va="center")

    # Right: formula panel
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("FCQ 打分在比什么", fontsize=12)

    ax.add_patch(FancyBboxPatch((0.5, 5.5), 9, 3.8, boxstyle="round,pad=0.08,rounding_size=0.2",
                                facecolor="#FFF8E1", edgecolor="#F9A825"))
    ax.text(5, 8.8, "FCQ（F-test / Correlation Quotient 类准则）", ha="center", fontsize=10, fontweight="bold")
    ax.text(5, 7.6, r"$\mathrm{score}(f) \;=\; \dfrac{I(f;\ y)}{\dfrac{1}{|S|}\sum_{s\in S} I(f;\ s)}$",
            ha="center", fontsize=13)
    ax.text(5, 6.3, "分子↑：与难度相关大　　分母↓：与已选特征重复少",
            ha="center", fontsize=9)
    ax.text(5, 5.85, "（实现中 I(·;·) 常用绝对相关 |corr| / 互信息等）",
            ha="center", fontsize=8, color="#666")

    ax.add_patch(FancyBboxPatch((0.5, 0.6), 9, 4.4, boxstyle="round,pad=0.08,rounding_size=0.2",
                                facecolor="#E3F2FD", edgecolor="#1565C0"))
    ax.text(5, 4.5, "为什么要「相关大、重复少」？", ha="center", fontsize=10, fontweight="bold")
    ax.text(5, 3.5, "只选相关：可能 12 个都是「体积」的换皮特征", ha="center", fontsize=9)
    ax.text(5, 2.7, "→ 信息重复，模型看似特征多，实际只有一维信息", ha="center", fontsize=9)
    ax.text(5, 1.8, "加上最小冗余：强迫选出不同侧面（位置/纹理/强度）", ha="center", fontsize=9)
    ax.text(5, 1.0, "本课题：仅组学走 mRMR；几何 24 维临床先验全保留", ha="center", fontsize=9, color="#1565C0")

    fig.suptitle("mRMR-FCQ：最小冗余 + 最大相关", fontsize=14, y=0.98)
    save(fig, "04_mrmr_fcq.png")


def fig_l1():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # Left: soft-threshold intuition
    ax = axes[0]
    w = np.linspace(-3, 3, 400)
    lam = 1.0
    # soft threshold
    soft = np.sign(w) * np.maximum(np.abs(w) - lam, 0)
    ax.plot(w, w, "--", color="#999", label="无惩罚：系数保持原值")
    ax.plot(w, soft, color="#C62828", lw=2, label=r"L1：软阈值（$|\beta|<\lambda$ 压成 0）")
    ax.axhline(0, color="#333", lw=0.6)
    ax.axvline(0, color="#333", lw=0.6)
    ax.set_xlabel("普通最小二乘会得到的系数")
    ax.set_ylabel("加 L1 惩罚后的系数")
    ax.set_title("L1 如何「把系数变成 0」")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    # Right: diamond constraint
    ax = axes[1]
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    # L1 diamond
    diamond = np.array([[0, 1], [1, 0], [0, -1], [-1, 0], [0, 1]])
    ax.plot(diamond[:, 0], diamond[:, 1], color="#C62828", lw=2, label="L1 约束（菱形）")
    ax.fill(diamond[:, 0], diamond[:, 1], color="#FFCDD2", alpha=0.5)
    # L2 circle
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color="#1565C0", lw=2, label="L2 约束（圆）")
    # loss contours (ellipses) and contact points
    for s in [0.55, 0.85, 1.15]:
        e = Ellipse((1.35, 0.85), width=2.2 * s, height=1.3 * s, angle=35,
                    fill=False, edgecolor="#666", lw=1, alpha=0.7)
        ax.add_patch(e)
    ax.scatter([0], [1], s=80, c="#C62828", zorder=5)
    ax.annotate("L1 常撞在坐标轴上\n→ 某个系数为 0\n→ 特征被剔除",
                xy=(0, 1), xytext=(-1.9, 1.5), fontsize=8,
                arrowprops=dict(arrowstyle="->", color="#C62828"))
    ax.scatter([0.7], [0.7], s=50, c="#1565C0", zorder=5)
    ax.annotate("L2 更常缩一起\n但很少正好为 0",
                xy=(0.7, 0.7), xytext=(0.9, -1.7), fontsize=8,
                arrowprops=dict(arrowstyle="->", color="#1565C0"))
    ax.set_xlabel(r"系数 $\beta_1$")
    ax.set_ylabel(r"系数 $\beta_2$")
    ax.set_title("几何直觉：菱形尖角落在轴上")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)

    fig.suptitle("LASSO 的 L1 惩罚：既缩小系数，又做特征选择", fontsize=13, y=1.02)
    fig.text(0.5, -0.04,
             r"目标函数示意：$\min_{\beta}\ \mathrm{Loss}(y, X\beta) + \lambda \sum_j |\beta_j|$"
             "　｜　λ 越大，越多特征被压成 0",
             ha="center", fontsize=10)
    save(fig, "05_l1_lasso.png")


def fig_trees():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0))

    # RF
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("RandomForest\n并行很多树 → 投票", fontsize=11)
    for i, (x, y) in enumerate([(2, 7), (5, 7.5), (8, 7), (3.5, 4.5), (6.5, 4.5)]):
        ax.add_patch(FancyBboxPatch((x - 1, y - 0.8), 2, 1.5, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    facecolor="#BBDEFB", edgecolor="#1565C0"))
        ax.text(x, y, f"树{i+1}", ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(5, 2.2), xytext=(5, 3.5),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.5))
    ax.add_patch(FancyBboxPatch((3, 0.6), 4, 1.4, boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor="#E8F5E9", edgecolor="#2E7D32"))
    ax.text(5, 1.3, "多数表决\n最终类别", ha="center", va="center", fontsize=9)

    # BalancedRF
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("BalancedRF（定稿）\n每棵树平衡采样", fontsize=11)
    # class bars
    ax.text(5, 9.2, "原始：类1很多，类5很少", ha="center", fontsize=9)
    ax.barh([7.5], [8], height=0.5, color="#90CAF9", left=1)
    ax.barh([6.7], [2], height=0.5, color="#EF9A9A", left=1)
    ax.text(9.2, 7.5, "类1", va="center", fontsize=8)
    ax.text(3.2, 6.7, "类5", va="center", fontsize=8)
    ax.annotate("", xy=(5, 5.5), xytext=(5, 6.3),
                arrowprops=dict(arrowstyle="->", color="#333"))
    ax.text(5, 5.1, "平衡采样后喂给每棵树", ha="center", fontsize=9, color="#C62828")
    ax.barh([3.8], [4.5], height=0.5, color="#90CAF9", left=2.5)
    ax.barh([3.0], [4.5], height=0.5, color="#EF9A9A", left=2.5)
    ax.text(5, 2.0, "少数难例在训练中\n被「看见」的次数↑", ha="center", fontsize=9)

    # Boosting
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("XGBoost / HistGBDT\n串行纠错（提升）", fontsize=11)
    ys = [8, 6, 4]
    for i, y in enumerate(ys):
        ax.add_patch(FancyBboxPatch((2, y - 0.6), 6, 1.2, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    facecolor="#FFE0B2", edgecolor="#EF6C00"))
        ax.text(5, y, f"树{i+1}：专攻前序残差/错分", ha="center", va="center", fontsize=9)
        if i < 2:
            ax.annotate("", xy=(5, ys[i + 1] + 0.6), xytext=(5, y - 0.6),
                        arrowprops=dict(arrowstyle="->", color="#333", lw=1.3))
    ax.text(5, 2.0, "最终 = 各树加权求和", ha="center", fontsize=9)
    ax.text(5, 1.0, "HistGBDT：特征先分桶再分裂（更快）", ha="center", fontsize=8, color="#666")

    fig.suptitle("树模型家族：组合方式不同", fontsize=13, y=1.02)
    save(fig, "06_tree_models.png")


def fig_metrics():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Confusion + QWK weights
    ax = axes[0]
    labels = ["1", "2", "4", "5"]
    # weight matrix for ordinal {1,2,4,5} mapped to positions 0..3 with true distances
    true_levels = np.array([1, 2, 4, 5])
    W = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            W[i, j] = ((true_levels[i] - true_levels[j]) / (true_levels.max() - true_levels.min())) ** 2
    im = ax.imshow(W, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("预测等级")
    ax.set_ylabel("真实等级")
    ax.set_title("QWK 的「二次权重」：错得越远罚越重")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if W[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="惩罚权重 w")

    # Acc / Macro-F1 / MAE cartoon
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("四个指标各回答什么问题", fontsize=12)

    items = [
        (8.2, "Accuracy", "完全猜对的比例\n（不问错远错近）", "#E3F2FD"),
        (6.0, "Macro-F1", "每一类表现先算 F1，再平等平均\n（少数类也有话语权）", "#E8F5E9"),
        (3.8, "QWK（主）", "一致性 − 碰巧一致；\n远错（1↔5）远重于近错（1↔2）", "#FFF3E0"),
        (1.6, "MAE", "平均 |预测−真实|\n（把等级当数字看偏了几级）", "#F3E5F5"),
    ]
    for y, title, desc, c in items:
        ax.add_patch(FancyBboxPatch((0.4, y - 0.85), 9.2, 1.7, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor=c, edgecolor="#555"))
        ax.text(0.7, y + 0.35, title, fontsize=11, fontweight="bold", va="center")
        ax.text(0.7, y - 0.35, desc, fontsize=9, va="center")

    fig.suptitle("评价指标：有序多分类该怎么打分", fontsize=13, y=1.02)
    save(fig, "07_metrics_qwk.png")


def fig_shap():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Additive explanation
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("一次预测的「分账」示意", fontsize=12)

    base = 2.5
    deltas = [("基线 E[f]", 0.0, "#90A4AE"),
              ("+ 位置特征", +1.2, "#EF9A9A"),
              ("+ 最大强度", +0.8, "#FFCC80"),
              ("− 某纹理", -0.4, "#A5D6A7"),
              ("= 最终输出", 0.0, "#CE93D8")]
    x = 1.0
    levels = [base]
    ax.barh([4.5], [base], left=0.8, height=0.7, color="#90A4AE", edgecolor="#333")
    ax.text(0.8 + base / 2, 4.5, f"基线 {base:.1f}", ha="center", va="center", fontsize=9)

    cursor = base
    y = 3.3
    for name, d, c in deltas[1:-1]:
        ax.barh([y], [abs(d)], left=cursor if d > 0 else cursor + d, height=0.65,
                color=c, edgecolor="#333")
        ax.text(5.5, y, f"{name}  {d:+.1f}", va="center", fontsize=9)
        cursor += d
        levels.append(cursor)
        y -= 1.0

    ax.barh([0.6], [cursor], left=0.8, height=0.7, color="#CE93D8", edgecolor="#333")
    ax.text(0.8 + cursor / 2, 0.6, f"预测 {cursor:.1f}", ha="center", va="center", fontsize=9)
    ax.text(5, 5.5, "SHAP：f(x) ≈ 基线 + Σ φ_i", ha="center", fontsize=10, fontweight="bold")

    # mean |SHAP|
    ax = axes[1]
    names = ["foot_to_right_mm", "LoG Maximum", "volume_mm3", "wavelet MCC", "…"]
    vals = [0.42, 0.35, 0.22, 0.18, 0.10]
    ypos = np.arange(len(names))
    ax.barh(ypos, vals, color="#5C6BC0", edgecolor="#333")
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("mean(|SHAP|)（示意数值）")
    ax.set_title("总体重要性：平均绝对贡献")
    ax.grid(True, axis="x", alpha=0.3)

    fig.suptitle("SHAP：把模型预测归因到各个特征", fontsize=13, y=1.02)
    fig.text(0.5, -0.03,
             "本课题用 TreeSHAP；SHAP 解释「模型怎么用特征」，不替代折内 mRMR 选特征",
             ha="center", fontsize=9)
    save(fig, "08_shap.png")


def fig_dice():
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Dice：两个区域重叠得怎么样", fontsize=13)

    # Two overlapping ellipses
    e1 = Ellipse((4.0, 3.2), 3.6, 2.8, facecolor="#90CAF9", edgecolor="#1565C0",
                 alpha=0.55, lw=2, label="A：金标准")
    e2 = Ellipse((5.6, 3.2), 3.6, 2.8, facecolor="#EF9A9A", edgecolor="#C62828",
                 alpha=0.55, lw=2, label="B：自动分割")
    ax.add_patch(e1)
    ax.add_patch(e2)
    ax.text(3.0, 3.2, "仅A", ha="center", fontsize=10)
    ax.text(6.6, 3.2, "仅B", ha="center", fontsize=10)
    ax.text(4.8, 3.2, "A∩B", ha="center", fontsize=11, fontweight="bold")

    ax.text(5, 1.1,
            r"$\mathrm{Dice}=\dfrac{2|A\cap B|}{|A|+|B|}$"
            "　　1=完全重合　0=完全不重叠",
            ha="center", fontsize=12)
    ax.text(5, 0.4, "本课题：结石/腺体分割质量监控（上游），不是难度分类主指标",
            ha="center", fontsize=9, color="#555")
    ax.legend(loc="upper right", fontsize=9)
    save(fig, "09_dice.png")


def fig_leakage():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("错误：全数据先选特征再交叉验证（泄漏）", fontsize=11, color="#C62828")
    ax.add_patch(FancyBboxPatch((0.5, 3.2), 9, 1.2, boxstyle="round,pad=0.04,rounding_size=0.1",
                                facecolor="#FFCDD2", edgecolor="#C62828"))
    ax.text(5, 3.8, "全部 53 例一起做 mRMR → 选出的 12 维已「看过」未来测试病人",
            ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(5, 2.4), xytext=(5, 3.2), arrowprops=dict(arrowstyle="->", color="#333"))
    ax.add_patch(FancyBboxPatch((0.5, 1.0), 9, 1.2, boxstyle="round,pad=0.04,rounding_size=0.1",
                                facecolor="#FFECB3", edgecolor="#F9A825"))
    ax.text(5, 1.6, "再做 4 折 CV → 测试折分数偏乐观（虚高）",
            ha="center", va="center", fontsize=9)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("正确（本课题）：每折训练集内重新筛选", fontsize=11, color="#2E7D32")
    ax.add_patch(FancyBboxPatch((0.5, 3.2), 9, 1.2, boxstyle="round,pad=0.04,rounding_size=0.1",
                                facecolor="#C8E6C9", edgecolor="#2E7D32"))
    ax.text(5, 3.8, "只用本折训练病人 → Spearman + mRMR → 得到本折 12 维",
            ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(5, 2.4), xytext=(5, 3.2), arrowprops=dict(arrowstyle="->", color="#333"))
    ax.add_patch(FancyBboxPatch((0.5, 1.0), 9, 1.2, boxstyle="round,pad=0.04,rounding_size=0.1",
                                facecolor="#E3F2FD", edgecolor="#1565C0"))
    ax.text(5, 1.6, "用该 12 维训练 → 预测本折测试病人（测试未参与选特征）",
            ha="center", va="center", fontsize=9)

    fig.suptitle("信息泄漏：为什么必须「折内」做 mRMR", fontsize=13, y=1.05)
    save(fig, "10_leakage.png")


def main():
    fig_pipeline()
    fig_oof()
    fig_spearman()
    fig_mrmr()
    fig_l1()
    fig_trees()
    fig_metrics()
    fig_shap()
    fig_dice()
    fig_leakage()
    print("done →", OUT)


if __name__ == "__main__":
    main()
