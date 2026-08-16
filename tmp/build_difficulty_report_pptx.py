# -*- coding: utf-8 -*-
"""生成「颌下腺结石术式难度」材料方法与主要结果专业汇报 PPT。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

PROJECT = Path(r"C:\Users\Junbo\PycharmProjects\nnUNet")
ASSETS = PROJECT / "test" / "difficulty_model_trial" / "ppt_assets"
OUT_PPT = Path(r"C:\Users\Junbo\Desktop\颌下腺结石术式难度_材料方法与主要结果.pptx")
METRICS = json.loads((ASSETS / "upstream_metrics_recomputed.json").read_text(encoding="utf-8"))

SLIDE_W, SLIDE_H = 12192000, 6858000
NAV_BG = RGBColor(0x1F, 0x4E, 0x79)
NAV_ACTIVE = RGBColor(0x2E, 0x75, 0xB6)
ACCENT = RGBColor(0x2E, 0x75, 0xB6)
TITLE = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x2F, 0x2F, 0x2F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xDE, 0xEB, 0xF7)
LIGHT2 = RGBColor(0xF2, 0xF2, 0xF2)
GREEN = RGBColor(0xE2, 0xEF, 0xDA)
ORANGE = RGBColor(0xC6, 0x59, 0x11)
MUTED = RGBColor(0x66, 0x66, 0x66)


def set_run_font(run, size=14, bold=False, color=DARK, name="微软雅黑"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", name)


def add_text(slide, left, top, width, height, text, size=14, bold=False, color=DARK,
             align=PP_ALIGN.LEFT, anchor="t"):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    try:
        tf._txBody.bodyPr.set("anchor", {"t": "t", "ctr": "ctr", "b": "b"}[anchor])
    except Exception:
        pass
    lines = text.split("\n") if isinstance(text, str) else list(text)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        set_run_font(run, size=size, bold=bold, color=color)
    return box


def add_rect(slide, left, top, width, height, fill, text="", size=12, bold=True,
             font_color=WHITE, align=PP_ALIGN.CENTER):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    if text:
        tf = sh.text_frame
        tf.word_wrap = True
        try:
            tf._txBody.bodyPr.set("anchor", "ctr")
        except Exception:
            pass
        for i, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            run = p.add_run()
            run.text = line
            set_run_font(run, size=size, bold=bold, color=font_color)
    return sh


def add_round(slide, left, top, width, height, fill, text="", size=12, bold=False,
              font_color=DARK, align=PP_ALIGN.LEFT):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = ACCENT
    sh.line.width = Pt(1.0)
    if text:
        tf = sh.text_frame
        tf.word_wrap = True
        try:
            tf._txBody.bodyPr.set("anchor", "ctr" if align == PP_ALIGN.CENTER else "t")
        except Exception:
            pass
        for i, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            run = p.add_run()
            run.text = line
            set_run_font(run, size=size, bold=bold, color=font_color)
    return sh


def draw_nav(slide, active="材料与方法"):
    add_rect(slide, 0, 0, SLIDE_W, Emu(520000), NAV_BG)
    add_rect(slide, 0, Emu(520000), SLIDE_W, Emu(45000), ACCENT)
    items = [
        (Emu(1600000), Emu(1200000), "研究背景"),
        (Emu(3600000), Emu(1600000), "材料与方法"),
        (Emu(6200000), Emu(1400000), "主要结果"),
        (Emu(8800000), Emu(900000), "讨论"),
    ]
    for left, w, lab in items:
        fill = NAV_ACTIVE if lab == active else NAV_BG
        add_rect(slide, left, Emu(90000), w, Emu(360000), fill, lab, size=13, bold=True)


def page_title(slide, title: str):
    add_text(slide, Emu(450000), Emu(620000), Emu(11000000), Emu(420000), title,
             size=26, bold=True, color=TITLE)


def new_slide(prs, section="材料与方法"):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    draw_nav(s, active=section)
    return s


def add_picture(slide, path: Path, left, top, width=None, height=None):
    if not path.exists():
        add_text(slide, left, top, Emu(4000000), Emu(400000), f"[缺图] {path.name}",
                 size=12, color=ORANGE)
        return None
    if width and height:
        return slide.shapes.add_picture(str(path), left, top, width=width, height=height)
    if width:
        return slide.shapes.add_picture(str(path), left, top, width=width)
    return slide.shapes.add_picture(str(path), left, top, height=height)


def section_divider(prs, no: str, en: str, zh: str, section="材料与方法"):
    s = new_slide(prs, section)
    add_text(s, Emu(1200000), Emu(2200000), Emu(9000000), Emu(600000), en,
             size=20, bold=False, color=MUTED, align=PP_ALIGN.CENTER)
    add_text(s, Emu(1200000), Emu(2800000), Emu(9000000), Emu(900000), f"{no}  {zh}",
             size=40, bold=True, color=TITLE, align=PP_ALIGN.CENTER)
    return s


def bullets(slide, left, top, width, height, lines, size=14):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = ("• " if not line.startswith("•") else "") + line.lstrip("• ").lstrip("· ")
        set_run_font(run, size=size, bold=False, color=DARK)
    return box


def build():
    tree = pd.read_csv(PROJECT / "test/difficulty_model_trial/compare_tree_family_foldselect_strat4_summary.csv")
    brf = tree[tree["model"] == "BalancedRF"].iloc[0]
    sel = pd.read_csv(PROJECT / "test/difficulty_model_trial/compare_rad_select_mrmr_lasso_strat4_summary.csv")
    geoab = pd.read_csv(PROJECT / "test/difficulty_model_trial/ppt_geo_vs_georad_summary.csv")
    geo_only = geoab[geoab["mode"] == "geo_only"].iloc[0]
    geo_rad = geoab[geoab["mode"] == "geo_rad"].iloc[0]

    dice_s = METRICS["segmentation"]["Dice_stone_mean"]
    dice_g = METRICS["segmentation"]["Dice_gland_mean"]
    ea = METRICS["landmark"]["err_A_mm_mean"]
    eb = METRICS["landmark"]["err_B_mm_mean"]
    ec = METRICS["landmark"]["err_C_mm_mean"]

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # ========== Cover ==========
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(s, 0, 0, SLIDE_W, SLIDE_H, RGBColor(0xF7, 0xF9, 0xFC))
    add_rect(s, 0, 0, SLIDE_W, Emu(900000), NAV_BG)
    add_text(s, Emu(800000), Emu(2200000), Emu(10500000), Emu(700000),
             "基于 CT 的颌下腺结石术式难度预测", size=32, bold=True, color=TITLE,
             align=PP_ALIGN.CENTER)
    add_text(s, Emu(800000), Emu(3000000), Emu(10500000), Emu(500000),
             "材料与方法 · 主要结果", size=22, bold=False, color=ACCENT,
             align=PP_ALIGN.CENTER)
    add_text(s, Emu(800000), Emu(3900000), Emu(10500000), Emu(800000),
             "单中心回顾性研究｜非增强颌面 CT｜北京大学口腔医院\n"
             "主模型：BalancedRF + 几何特征 + 折内筛选影像组学",
             size=15, color=MUTED, align=PP_ALIGN.CENTER)
    add_text(s, Emu(800000), Emu(5600000), Emu(10500000), Emu(400000),
             "（本汇报聚焦难度/术式预测模块；校准曲线、DCA、诺模图因多分类小样本暂不报告）",
             size=12, color=ORANGE, align=PP_ALIGN.CENTER)

    # ========== Methods divider ==========
    section_divider(prs, "02", "Materials and Methods", "材料与方法", "材料与方法")

    # 研究对象
    s = new_slide(prs)
    page_title(s, "研究对象与研究设计")
    add_round(s, Emu(400000), Emu(1200000), Emu(5600000), Emu(4800000), LIGHT,
              "研究设计\n\n"
              "• 类型：单中心、回顾性观察性研究\n"
              "• 机构：北京大学口腔医院（待补：伦理批件号）\n"
              "• 影像：非增强颌面 CT\n"
              "• 机型/参数：待补\n"
              "• 时间窗：待补\n"
              "• 终点：术式难度等级（1–5）\n\n"
              "说明：本部分仅报告难度预测模块；\n"
              "分割与 Landmark 作为特征提取上游。",
              size=14, align=PP_ALIGN.LEFT)
    add_round(s, Emu(6300000), Emu(1200000), Emu(5400000), Emu(4800000), GREEN,
              "入选与排除（难度建模队列）\n\n"
              "入选：\n"
              "① 有可用 CT 与分割标签\n"
              "② 单结石（label=1 连通域数=1）\n"
              "③ 可提取几何特征（含 Landmark）\n"
              "④ 结石组学提取成功\n"
              "⑤ 有术式/难度标签\n\n"
              "排除：\n"
              "① 多发结石\n"
              "② Landmark 缺失导致几何失败\n"
              "③ 组学提取失败\n"
              "④ 无难度评分\n\n"
              "最终入模：n = 53",
              size=14, align=PP_ALIGN.LEFT)

    # 标签定义
    s = new_slide(prs)
    page_title(s, "终点定义：术式难度标签")
    rows = [
        ("1", "直接口内切开", "26"),
        ("2", "内镜辅助口内切口", "17"),
        ("3", "内镜+网篮（含辅助小切口）", "≈0（单结石队列几乎未纳入）"),
        ("4", "碎石", "4"),
        ("5", "口外切口 / 未取出", "6"),
    ]
    y0 = Emu(1300000)
    add_rect(s, Emu(800000), y0, Emu(1500000), Emu(450000), ACCENT, "等级", size=14)
    add_rect(s, Emu(2300000), y0, Emu(5500000), Emu(450000), ACCENT, "临床含义", size=14)
    add_rect(s, Emu(7800000), y0, Emu(3000000), Emu(450000), ACCENT, "入模例数", size=14)
    for i, (a, b, c) in enumerate(rows):
        y = y0 + Emu(450000) * (i + 1)
        fill = LIGHT if i % 2 == 0 else LIGHT2
        add_round(s, Emu(800000), y, Emu(1500000), Emu(420000), fill, a, size=16, bold=True, align=PP_ALIGN.CENTER)
        add_round(s, Emu(2300000), y, Emu(5500000), Emu(420000), fill, b, size=14, align=PP_ALIGN.CENTER)
        add_round(s, Emu(7800000), y, Emu(3000000), Emu(420000), fill, c, size=13, align=PP_ALIGN.CENTER)
    add_text(s, Emu(800000), Emu(5200000), Emu(10000000), Emu(900000),
             "注：标签视为有序临床难度梯度；评估时除 Accuracy 外，报告二次加权 Kappa（QWK）。\n"
             "类别 3 在当前单结石有评分队列中近乎缺失，主分析实际类别为 {1,2,4,5}。",
             size=13, color=MUTED)

    # 技术路线
    s = new_slide(prs)
    page_title(s, "技术路线（难度预测模块）")
    cols = [
        (Emu(300000), "数据准备", "非增强 CT\nnnU-Net 分割\nLandmark\n腺体清洗"),
        (Emu(2550000), "队列形成", "单结石筛选\n难度标签对齐\nn = 53"),
        (Emu(4800000), "特征工程", "几何 ~24 维\n结石组学\n折内筛选 5–10"),
        (Emu(7050000), "建模", "扁平多分类\nBalancedRF\n多模型对照"),
        (Emu(9300000), "验证", "分层 4 折\nOOF 预测\nQWK / Acc / F1"),
    ]
    for left, h, body in cols:
        add_rect(s, left, Emu(1400000), Emu(2000000), Emu(420000), ACCENT, h, size=14)
        add_round(s, left, Emu(1950000), Emu(2000000), Emu(3200000), LIGHT, body,
                  size=14, bold=False, align=PP_ALIGN.CENTER)
    for x in [Emu(2370000), Emu(4620000), Emu(6870000), Emu(9120000)]:
        sh = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, Emu(3300000), Emu(160000), Emu(220000))
        sh.fill.solid()
        sh.fill.fore_color.rgb = ACCENT
        sh.line.fill.background()
    add_text(s, Emu(400000), Emu(5600000), Emu(11200000), Emu(700000),
             "关键防泄漏原则：影像组学特征仅在训练折内筛选；验证折不参与特征选择。\n"
             "试点表明：折内 mRMR / LASSO 未优于 Spearman + 去相关，故主方案维持后者。",
             size=13, color=ORANGE)

    # 上游分割
    s = new_slide(prs)
    page_title(s, "上游：语义分割（特征提取基础）")
    bullets(s, Emu(400000), Emu(1200000), Emu(5200000), Emu(2800000), [
        "框架：nnU-Net v2，3D full-resolution",
        "数据集：Dataset001_XXY（结石=1，腺体=2 等）",
        "用途：为几何与组学提供 3D ROI",
        "验证：fold_0 官方 validation summary 重算",
        f"结石 Dice = {dice_s:.3f}（n={METRICS['segmentation']['n_val_cases']}）",
        f"腺体 Dice = {dice_g:.3f}",
    ], size=15)
    add_picture(s, ASSETS / "fig_dice_validation.png", Emu(5600000), Emu(1200000), width=Emu(6200000))
    add_text(s, Emu(400000), Emu(5200000), Emu(11000000), Emu(900000),
             "说明：难度模型入模特征基于清洗后标签与成功提取的病例；分割性能在此作为上游质量说明，"
             "不替代难度预测主终点。",
             size=13, color=MUTED)

    # Landmark
    s = new_slide(prs)
    page_title(s, "上游：解剖 Landmark（几何关系特征）")
    bullets(s, Emu(400000), Emu(1200000), Emu(5200000), Emu(3000000), [
        "点位：左下颌角 (A)、右下颌角 (B)、颏点 (C)",
        "颏棘：算法辅助检测，系统验证待补",
        "工具：Medical-Detection3d-Toolkit",
        "后处理：strategy2（peak_cc_centroid）",
        f"验证集 n = {METRICS['landmark']['n_val_cases']}",
        f"平均误差：A {ea:.2f} mm，B {eb:.2f} mm，C {ec:.2f} mm",
    ], size=15)
    add_picture(s, ASSETS / "fig_landmark_errors.png", Emu(5600000), Emu(1300000), width=Emu(6000000))
    add_text(s, Emu(400000), Emu(5400000), Emu(11000000), Emu(700000),
             "用途：计算结石相对下颌骨标志的垂直距离、左右角连线距离及足点偏移比等可解释几何特征。",
             size=13, color=MUTED)

    # 预处理与队列
    s = new_slide(prs)
    page_title(s, "预处理、质量控制与入模队列")
    add_round(s, Emu(400000), Emu(1200000), Emu(5600000), Emu(4300000), LIGHT,
              "标签清洗与单结石定义\n\n"
              "1. 腺体（label=2）连通域体素数 ≤10000 → 置 0\n"
              "2. 结石不做体积过滤\n"
              "3. 单结石：label=1 连通域数 = 1\n"
              "4. 与难度评分表、Landmark 表按病历号对齐\n"
              "5. 组学状态 radiomics_status = ok\n\n"
              "输出名单：\n"
              "single_stone_with_difficulty.csv（入模）\n"
              "single_stone_without_difficulty.csv（待补标签）",
              size=14, align=PP_ALIGN.LEFT)
    add_picture(s, ASSETS / "fig_label_distribution.png", Emu(6200000), Emu(1300000), width=Emu(5600000))

    # 几何特征
    s = new_slide(prs)
    page_title(s, "特征提取 I：几何与解剖关系特征")
    add_round(s, Emu(400000), Emu(1200000), Emu(3700000), Emu(4500000), LIGHT,
              "结石本体形态（示例）\n\n"
              "• 体积 / 表面积\n"
              "• 最大 Feret 径\n"
              "• 等效直径\n"
              "• 长/短轴及轴比\n"
              "• 包围盒尺寸\n"
              "• 球形度 / 紧密度\n"
              "• 质心坐标",
              size=14, align=PP_ALIGN.LEFT)
    add_round(s, Emu(4300000), Emu(1200000), Emu(3700000), Emu(4500000), GREEN,
              "与腺体关系\n\n"
              "• relation：inner /\n  intersect / separate\n"
              "• 取出相关距离\n"
              "• 最短/最大表面距离\n"
              "  （体素 EDT）",
              size=14, align=PP_ALIGN.LEFT)
    add_round(s, Emu(8200000), Emu(1200000), Emu(3500000), Emu(4500000), LIGHT2,
              "Landmark 相对位置\n\n"
              "• 垂直距离\n"
              "• 左右下颌角连线距离\n"
              "• 足点至左/右侧距离\n"
              "• 足点中线偏移比\n\n"
              "合计约 24 维\n可解释几何特征",
              size=14, align=PP_ALIGN.LEFT)

    # 组学
    s = new_slide(prs)
    page_title(s, "特征提取 II：结石影像组学")
    bullets(s, Emu(500000), Emu(1300000), Emu(11000000), Emu(4500000), [
        "标准取向：IBSI（Imaging Biomarker Standardisation Initiative）",
        "工具：PyRadiomics（专用环境 pyrad39）",
        "ROI：单结石 3D mask（label=1）",
        "图像派生：Original + Wavelet + LoG 等（以实际提取配置为准）",
        "原始组学列数量级：约 1300+（含诊断列，建模前剔除元数据）",
        "与几何特征按 case_id / stone_id 内连接后入模",
        "主分析不纳入临床变量（年龄、性别等：待补后可扩展）",
    ], size=16)

    # 特征筛选
    s = new_slide(prs)
    page_title(s, "特征筛选策略")
    add_round(s, Emu(400000), Emu(1200000), Emu(5600000), Emu(4200000), GREEN,
              "主方案（定稿）\n\n"
              "折内 Spearman 相关排序\n"
              "→ |ρ| > 0.95 去相关\n"
              "→ 保留 5–10 个组学特征\n"
              "→ 几何特征默认全保留\n\n"
              "仅在训练折执行；每折独立。",
              size=15, align=PP_ALIGN.LEFT)
    add_round(s, Emu(6300000), Emu(1200000), Emu(5400000), Emu(4200000), LIGHT,
              "试点对照（同协议）\n\n"
              "• mRMR\n"
              "• LASSO（L1 多项 LR）\n"
              "• Spearman→去相关→mRMR\n"
              "• Spearman→去相关→LASSO\n\n"
              "结果：均未超过主方案 OOF QWK\n"
              "（详见结果部分）",
              size=15, align=PP_ALIGN.LEFT)

    # 模型
    s = new_slide(prs)
    page_title(s, "模型构建")
    add_round(s, Emu(400000), Emu(1200000), Emu(3700000), Emu(4300000), GREEN,
              "主模型\n\n"
              "BalancedRandomForest\n"
              "（类别不平衡友好）\n\n"
              "n_estimators = 500\n"
              "max_features = sqrt\n"
              "sampling_strategy = all\n\n"
              "任务：扁平多分类\n"
              "标签 ∈ {1,2,4,5}",
              size=14, align=PP_ALIGN.CENTER, bold=False)
    add_round(s, Emu(4300000), Emu(1200000), Emu(7200000), Emu(4300000), LIGHT,
              "对照模型（同特征、同折划分）\n\n"
              "随机森林（RF，class_weight=balanced）\n"
              "ExtraTrees\n"
              "XGBoost（浅树 + L1/L2 + sample_weight）\n"
              "HistGradientBoosting\n"
              "LightGBM（强正则）\n\n"
              "基线：多数类分类器（全预测为 1）≈ 49.1%\n\n"
              "本汇报不将 1vs2 专用模型 / 级联模型作为主结果。",
              size=14, align=PP_ALIGN.LEFT)

    # 验证与指标
    s = new_slide(prs)
    page_title(s, "验证设计与评价指标")
    add_round(s, Emu(400000), Emu(1200000), Emu(5600000), Emu(4000000), LIGHT,
              "验证\n\n"
              "• Stratified 4-fold CV\n"
              "• 报告 out-of-fold（OOF）预测\n"
              "• 随机种子固定（random_state=42）\n"
              "• 每例恰好被验证一次",
              size=15, align=PP_ALIGN.LEFT)
    add_round(s, Emu(6300000), Emu(1200000), Emu(5400000), Emu(4000000), GREEN,
              "指标\n\n"
              "主要：QWK（二次加权 Kappa）\n"
              "次要：Accuracy、Macro-F1、MAE\n"
              "补充：各类 Recall、混淆矩阵\n\n"
              "未报告：ROC/校准/HL/DCA/诺模图\n"
              "（多分类、小样本，暂不报告）",
              size=15, align=PP_ALIGN.LEFT)

    # 统计与软件
    s = new_slide(prs)
    page_title(s, "统计分析与软件环境")
    bullets(s, Emu(500000), Emu(1300000), Emu(11000000), Emu(4500000), [
        "描述性统计：例数、构成比；连续指标报告均值±标准差 / 中位数",
        "模型比较：同一 OOF 协议下比较 QWK 与 Accuracy",
        "特征筛选试点：mRMR、LASSO 与 Spearman+去相关对照",
        "软件：Python；nnU-Net / PyTorch；PyRadiomics；scikit-learn；imbalanced-learn；XGBoost；LightGBM",
        "图示：matplotlib / seaborn（色盲友好配色）",
        "版本细节：待补（可在投稿时锁定 environment.yml）",
    ], size=15)

    # ========== Results divider ==========
    section_divider(prs, "03", "Main Results", "主要结果", "主要结果")

    # 队列结果
    s = new_slide(prs, "主要结果")
    page_title(s, "入模队列与标签分布")
    add_picture(s, ASSETS / "fig_label_distribution.png", Emu(700000), Emu(1200000), width=Emu(7000000))
    add_round(s, Emu(8000000), Emu(1400000), Emu(3600000), Emu(3800000), LIGHT,
              "关键数字\n\n"
              "入模 n = 53\n"
              "1：26（49.1%）\n"
              "2：17（32.1%）\n"
              "4：4（7.5%）\n"
              "5：6（11.3%）\n"
              "3：未纳入主分析\n\n"
              "多数类基线 Acc\n≈ 49.1%",
              size=15, align=PP_ALIGN.LEFT)

    # 上游分割结果
    s = new_slide(prs, "主要结果")
    page_title(s, "上游分割性能（重算）")
    add_picture(s, ASSETS / "fig_dice_validation.png", Emu(400000), Emu(1200000), width=Emu(7500000))
    add_round(s, Emu(8200000), Emu(1600000), Emu(3400000), Emu(3500000), GREEN,
              f"验证集 n = {METRICS['segmentation']['n_val_cases']}\n\n"
              f"结石 Dice\n{dice_s:.3f} ± {METRICS['segmentation']['Dice_stone_std']:.3f}\n\n"
              f"腺体 Dice\n{dice_g:.3f} ± {METRICS['segmentation']['Dice_gland_std']:.3f}\n\n"
              "来源：nnU-Net\nfold_0 validation",
              size=14, align=PP_ALIGN.CENTER)

    # Landmark 结果
    s = new_slide(prs, "主要结果")
    page_title(s, "Landmark 定位误差（重算）")
    add_picture(s, ASSETS / "fig_landmark_errors.png", Emu(500000), Emu(1200000), width=Emu(7000000))
    add_round(s, Emu(7800000), Emu(1500000), Emu(3800000), Emu(3800000), LIGHT,
              f"strategy2\nn = {METRICS['landmark']['n_val_cases']}\n\n"
              f"左下颌角 A\n{ea:.2f} ± {METRICS['landmark']['err_A_mm_std']:.2f} mm\n\n"
              f"右下颌角 B\n{eb:.2f} ± {METRICS['landmark']['err_B_mm_std']:.2f} mm\n\n"
              f"颏点 C\n{ec:.2f} ± {METRICS['landmark']['err_C_mm_std']:.2f} mm\n\n"
              "颏棘：待补",
              size=14, align=PP_ALIGN.CENTER)

    # 筛选策略结果
    s = new_slide(prs, "主要结果")
    page_title(s, "结果：折内组学筛选策略对照")
    add_picture(s, ASSETS / "fig_feature_selection_compare.png", Emu(400000), Emu(1100000), width=Emu(7800000))
    best = sel.sort_values("oof_qwk", ascending=False).iloc[0]
    add_round(s, Emu(8200000), Emu(1400000), Emu(3500000), Emu(4000000), GREEN,
              "结论\n\n"
              f"最佳：{best['method']}\n"
              f"OOF QWK = {best['oof_qwk']:.3f}\n\n"
              "mRMR / LASSO\n均未超越现方案\n\n"
              "故主分析维持\nSpearman + 去相关",
              size=14, align=PP_ALIGN.CENTER)

    # 模型比较
    s = new_slide(prs, "主要结果")
    page_title(s, "结果：多模型 OOF 比较")
    add_picture(s, ASSETS / "fig_model_comparison.png", Emu(300000), Emu(1100000), width=Emu(7800000))
    add_round(s, Emu(8300000), Emu(1400000), Emu(3400000), Emu(4000000), GREEN,
              "最优\nBalancedRF\n\n"
              f"Acc  {brf['oof_accuracy']:.3f}\n"
              f"QWK  {brf['oof_qwk']:.3f}\n"
              f"Macro-F1  {brf['oof_macro_f1']:.3f}\n"
              f"MAE  {brf['oof_mae']:.3f}\n\n"
              "显著高于多数类\n基线（0.491）",
              size=14, align=PP_ALIGN.CENTER)

    # 主模型细节表
    s = new_slide(prs, "主要结果")
    page_title(s, "主模型详细指标与各类召回")
    add_picture(s, ASSETS / "fig_confusion_balancedrf.png", Emu(300000), Emu(1100000), width=Emu(5200000))
    add_picture(s, ASSETS / "fig_class_recall.png", Emu(5600000), Emu(1300000), width=Emu(6000000))
    add_text(s, Emu(400000), Emu(5600000), Emu(11000000), Emu(600000),
             f"召回：1 = {brf['recall_1']:.2f}；2 = {brf['recall_2']:.2f}；"
             f"4 = {brf['recall_4']:.2f}；5 = {brf['recall_5']:.2f}。"
             "碎石类（4）样本少，召回估计不稳定，需扩大样本后复核。",
             size=13, color=MUTED)

    # 消融
    s = new_slide(prs, "主要结果")
    page_title(s, "消融：仅几何 vs 几何+折内组学")
    add_picture(s, ASSETS / "fig_geo_vs_georad.png", Emu(600000), Emu(1300000), width=Emu(7000000))
    add_round(s, Emu(8000000), Emu(1500000), Emu(3600000), Emu(3800000), LIGHT,
              "解读\n\n"
              f"仅几何\nAcc {geo_only['acc']:.3f}\nQWK {geo_only['qwk']:.3f}\n\n"
              f"几何+组学\nAcc {geo_rad['acc']:.3f}\nQWK {geo_rad['qwk']:.3f}\n\n"
              "组学提升 Accuracy\n与 Macro-F1；\nQWK 两者接近。\n"
              "主报告仍采用\n几何+折内组学\n（与既定协议一致）。",
              size=13, align=PP_ALIGN.LEFT)

    # 折稳定性
    s = new_slide(prs, "主要结果")
    page_title(s, "折间稳定性")
    add_picture(s, ASSETS / "fig_fold_stability.png", Emu(1500000), Emu(1300000), width=Emu(9000000))
    add_text(s, Emu(800000), Emu(5200000), Emu(10500000), Emu(800000),
             f"BalancedRF 折均 Acc = {brf['mean_fold_acc']:.3f} ± {brf['std_fold_acc']:.3f}；"
             f"折均 QWK = {brf['mean_fold_qwk']:.3f}。\n"
             "折间波动反映小样本与类别不平衡；解释结果时需谨慎，优先报告 OOF 汇总而非单折峰值。",
             size=14, color=MUTED)

    # 汇总
    s = new_slide(prs, "主要结果")
    page_title(s, "主要结果汇总")
    add_round(s, Emu(500000), Emu(1200000), Emu(11000000), Emu(4500000), LIGHT,
              "① 在单中心单结石队列（n=53）中，基于 CT 几何特征与折内筛选结石组学，"
              "可对术式难度（1/2/4/5）进行分层 4 折 OOF 预测。\n\n"
              f"② 主模型 BalancedRF：Accuracy = {brf['oof_accuracy']:.1%}，"
              f"QWK = {brf['oof_qwk']:.3f}，Macro-F1 = {brf['oof_macro_f1']:.3f}，"
              "优于多数类基线（49.1%）及其他对照树模型。\n\n"
              "③ 折内 Spearman+去相关优于试点中的 mRMR / LASSO，作为特征筛选定稿。\n\n"
              f"④ 上游质量：结石/腺体 Dice 约 {dice_s:.3f}/{dice_g:.3f}；"
              f"Landmark 平均误差约 A {ea:.2f} / B {eb:.2f} / C {ec:.2f} mm。\n\n"
              "⑤ 校准曲线、DCA、诺模图：多分类小样本条件下暂不报告。",
              size=15, align=PP_ALIGN.LEFT)

    # 局限
    s = new_slide(prs, "主要结果")
    page_title(s, "结果解读边界与局限（汇报用）")
    bullets(s, Emu(500000), Emu(1200000), Emu(11000000), Emu(4800000), [
        "单中心、回顾性、样本量有限（n=53），外部通用性未知",
        "类别严重不平衡；类别 3 缺失；类别 4 仅 4 例，相关估计不稳定",
        "无独立外院测试集；当前为内部分层交叉验证",
        "未纳入系统临床变量（年龄、性别、症状等：待补）",
        "CT 扫描参数与入组时间窗：待补",
        "颏棘 Landmark 系统误差评估：待补",
        "多分类场景暂不报告校准曲线、DCA 与诺模图",
        "下一步优先：扩大稀有术式样本、补临床变量、开展时间/外部验证",
    ], size=15)

    # 致谢/结束
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(s, 0, 0, SLIDE_W, SLIDE_H, RGBColor(0xF7, 0xF9, 0xFC))
    add_rect(s, 0, 0, SLIDE_W, Emu(900000), NAV_BG)
    add_text(s, Emu(1000000), Emu(2600000), Emu(10000000), Emu(800000),
             "谢谢", size=44, bold=True, color=TITLE, align=PP_ALIGN.CENTER)
    add_text(s, Emu(1000000), Emu(3600000), Emu(10000000), Emu(600000),
             "数据与图示均可追溯至项目内验证输出与重算脚本",
             size=14, color=MUTED, align=PP_ALIGN.CENTER)

    prs.save(str(OUT_PPT))
    print("saved", OUT_PPT, "slides", len(prs.slides))


if __name__ == "__main__":
    build()
