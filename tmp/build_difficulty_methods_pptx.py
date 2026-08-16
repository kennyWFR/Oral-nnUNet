# -*- coding: utf-8 -*-
"""生成「颌下腺结石术式难度」材料与方法 PPT（仿照 基于CT.pptx 第17–25页结构）。"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import nsmap
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

OUT = Path(r"C:\Users\Junbo\Desktop\颌下腺结石术式难度_材料与方法.pptx")

# 与参考稿一致的宽屏尺寸
SLIDE_W = 12192000
SLIDE_H = 6858000

NAV_BG = RGBColor(0x1F, 0x4E, 0x79)
NAV_ACTIVE = RGBColor(0x2E, 0x75, 0xB6)
ACCENT = RGBColor(0x2E, 0x75, 0xB6)
BOX_FILL = RGBColor(0xDE, 0xEB, 0xF7)
BOX_FILL2 = RGBColor(0xF2, 0xF2, 0xF2)
BOX_FILL3 = RGBColor(0xE2, 0xEF, 0xDA)
TITLE_BLUE = RGBColor(0x1F, 0x4E, 0x79)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x33, 0x33, 0x33)
ORANGE = RGBColor(0xC6, 0x59, 0x11)
GREEN = RGBColor(0x54, 0x8B, 0x54)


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


def add_textbox(slide, left, top, width, height, text, size=14, bold=False, color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    try:
        tf._txBody.bodyPr.set("anchor", {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr", MSO_ANCHOR.BOTTOM: "b"}[anchor])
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


def add_rounded_rect(slide, left, top, width, height, fill, text="", size=12, bold=True, font_color=DARK, align=PP_ALIGN.CENTER):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = ACCENT
    shape.line.width = Pt(1.25)
    if text:
        tf = shape.text_frame
        tf.word_wrap = True
        try:
            tf._txBody.bodyPr.set("anchor", "ctr")
        except Exception:
            pass
        lines = text.split("\n")
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            run = p.add_run()
            run.text = line
            set_run_font(run, size=size, bold=bold, color=font_color)
    return shape


def add_rect(slide, left, top, width, height, fill, text="", size=12, bold=True, font_color=WHITE, align=PP_ALIGN.CENTER):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    if text:
        tf = shape.text_frame
        tf.word_wrap = True
        try:
            tf._txBody.bodyPr.set("anchor", "ctr")
        except Exception:
            pass
        lines = text.split("\n")
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            run = p.add_run()
            run.text = line
            set_run_font(run, size=size, bold=bold, color=font_color)
    return shape


def add_arrow_right(slide, left, top, width, height):
    shape = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = ACCENT
    shape.line.fill.background()
    return shape


def add_arrow_down(slide, left, top, width, height, text=""):
    shape = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = ACCENT
    shape.line.fill.background()
    if text:
        tf = shape.text_frame
        try:
            tf._txBody.bodyPr.set("anchor", "ctr")
        except Exception:
            pass
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = text
        set_run_font(run, size=10, bold=True, color=WHITE)
    return shape


def draw_nav(slide, active="材料与方法"):
    add_rect(slide, 0, 0, SLIDE_W, Emu(558800), NAV_BG)
    add_rect(slide, 0, Emu(558800), SLIDE_W, Emu(54000), ACCENT)
    items = [
        (Emu(1760894), "研究背景"),
        (Emu(4029842), "材料与方法"),
        (Emu(6796127), "主要结果"),
        (Emu(9533098), "讨论"),
    ]
    for left, label in items:
        fill = NAV_ACTIVE if label == active else NAV_BG
        w = Emu(1467068) if label == "材料与方法" else (Emu(697627) if label == "讨论" else Emu(1210588))
        add_rect(slide, left, Emu(98591), w, Emu(400110), fill, label, size=14, bold=True, font_color=WHITE)


def page_title(slide, title: str):
    add_textbox(slide, Emu(4800000), Emu(720000), Emu(5400000), Emu(450000), title, size=28, bold=True, color=TITLE_BLUE, align=PP_ALIGN.LEFT)


def new_slide(prs):
    blank = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank)
    draw_nav(slide)
    return slide


def slide_tech_route(prs):
    s = new_slide(prs)
    page_title(s, "技术路线")
    cols = [
        (Emu(350000), "影像与分割", ["非增强颌面CT", "nnU-Net 结石/腺体", "四点 Landmark", "腺体小连通域清洗"]),
        (Emu(2550000), "队列入选", ["单结石病例", "术式标签 1–5", "有难度分 n=53", "类别 1/2/4/5"]),
        (Emu(4750000), "特征提取", ["几何特征 ~24 维", "结石–腺体关系", "Landmark 相对位置", "PyRadiomics 组学"]),
        (Emu(6950000), "特征筛选", ["折内 Spearman", "去相关 |ρ|>0.9", "保留 5–10 组学", "防泄漏"]),
        (Emu(9150000), "建模与评估", ["扁平多分类", "BalancedRF 主路径", "分层 4 折 OOF", "Acc / QWK / F1"]),
    ]
    for left, head, items in cols:
        add_rect(s, left, Emu(1450000), Emu(1900000), Emu(380000), ACCENT, head, size=14)
        add_rounded_rect(s, left, Emu(1900000), Emu(1900000), Emu(4200000), BOX_FILL, "\n\n".join(items), size=13, bold=False)
    for x in [Emu(2320000), Emu(4520000), Emu(6720000), Emu(8920000)]:
        add_arrow_right(s, x, Emu(3800000), Emu(200000), Emu(280000))
    add_textbox(
        s,
        Emu(350000),
        Emu(6250000),
        Emu(11500000),
        Emu(400000),
        "终点：术前 CT 预测颌下腺结石取出术式难度（1 直接口内切开 → 5 口外切口/未取出）",
        size=13,
        bold=False,
        color=ORANGE,
    )


def slide_segmentation(prs):
    s = new_slide(prs)
    page_title(s, "影像获取、分割与入选队列")
    add_rect(s, Emu(400000), Emu(1400000), Emu(2200000), Emu(380000), ACCENT, "数据与标注", size=14)
    add_rounded_rect(
        s,
        Emu(400000),
        Emu(1850000),
        Emu(2200000),
        Emu(4200000),
        BOX_FILL,
        "来源：北大口腔\n非增强颌面 CT\n\n标注：结石=1\n腺体=2\n\nLandmark：\n左/右下颌角\n颏点、颏棘\n\n工具：ITK-SNAP\n+ nnU-Net 推理",
        size=13,
        bold=False,
    )
    add_arrow_right(s, Emu(2750000), Emu(3700000), Emu(350000), Emu(280000))

    add_rect(s, Emu(3250000), Emu(1400000), Emu(4000000), Emu(380000), ACCENT, "预处理与质量控制", size=14)
    add_rounded_rect(
        s,
        Emu(3250000),
        Emu(1850000),
        Emu(4000000),
        Emu(2000000),
        BOX_FILL2,
        "① 腺体连通域体素数 ≤10000 → 置 0（去碎屑）\n② 结石不做体积过滤\n③ 单结石定义：label=1 连通域数 = 1\n④ 与「难度评分」表、Landmark 表按病历号对齐",
        size=14,
        bold=False,
        align=PP_ALIGN.LEFT,
    )
    add_rounded_rect(
        s,
        Emu(3250000),
        Emu(4050000),
        Emu(4000000),
        Emu(2000000),
        BOX_FILL3,
        "入模队列（当前）\nn = 53 单结石有难度分\n标签分布：1=26，2=17，4=4，5=6\n（类别 3 几乎未入单结石队列）",
        size=14,
        bold=False,
        align=PP_ALIGN.LEFT,
    )
    add_arrow_right(s, Emu(7400000), Emu(3700000), Emu(350000), Emu(280000))

    add_rect(s, Emu(7900000), Emu(1400000), Emu(3800000), Emu(380000), ACCENT, "术式 / 难度标签", size=14)
    add_rounded_rect(
        s,
        Emu(7900000),
        Emu(1850000),
        Emu(3800000),
        Emu(4200000),
        BOX_FILL,
        "1  直接口内切开\n\n2  内镜辅助口内切口\n\n3  内镜+网篮\n（含辅助小切口）\n\n4  碎石\n\n5  口外切口 / 未取出",
        size=14,
        bold=False,
        align=PP_ALIGN.LEFT,
    )


def slide_features(prs):
    s = new_slide(prs)
    page_title(s, "特征提取")
    add_rect(s, Emu(400000), Emu(1400000), Emu(3600000), Emu(380000), ACCENT, "几何与解剖关系特征", size=14)
    add_rounded_rect(
        s,
        Emu(400000),
        Emu(1850000),
        Emu(3600000),
        Emu(4300000),
        BOX_FILL,
        "结石本体：体积、最大径、等效直径、\n表面积、长短轴比、球形度、紧密度等\n\n与腺体关系：inner / intersect / separate\n最短表面距离、取出相关距离等\n\nLandmark 相对位置：\n垂直距离、左右下颌角连线距离、\n足点至左右侧偏移比等\n\n合计约 24 维可解释几何特征",
        size=13,
        bold=False,
        align=PP_ALIGN.LEFT,
    )
    add_arrow_right(s, Emu(4200000), Emu(3700000), Emu(400000), Emu(280000))
    add_rect(s, Emu(4750000), Emu(1400000), Emu(3600000), Emu(380000), ACCENT, "影像组学特征", size=14)
    add_rounded_rect(
        s,
        Emu(4750000),
        Emu(1850000),
        Emu(3600000),
        Emu(4300000),
        BOX_FILL2,
        "工具：PyRadiomics（IBSI 取向）\nROI：单结石 3D mask（label=1）\n\n图像：原始强度 + 常用滤波派生\n（一阶统计、形状、纹理等）\n\n当前提取后约 1300+ 原始组学列\n（含诊断/非特征列需剔除）\n\n与几何特征按 case_id 合并入模",
        size=13,
        bold=False,
        align=PP_ALIGN.LEFT,
    )
    add_arrow_right(s, Emu(8550000), Emu(3700000), Emu(400000), Emu(280000))
    add_rect(s, Emu(9100000), Emu(1400000), Emu(2600000), Emu(380000), ORANGE, "特征融合", size=14)
    add_rounded_rect(
        s,
        Emu(9100000),
        Emu(1850000),
        Emu(2600000),
        Emu(4300000),
        BOX_FILL3,
        "主方案：\n几何全量\n+\n折内筛选组学\n\n备选：\n仅几何\n\n探索：\n1 vs 2 二元\n级联分类",
        size=14,
        bold=False,
    )


def slide_selection(prs):
    s = new_slide(prs)
    page_title(s, "特征筛选（折内，防泄漏）")
    add_rect(s, Emu(500000), Emu(1400000), Emu(1800000), Emu(380000), ACCENT, "特征筛选", size=14)
    steps = [
        (Emu(1600000), "① 折内相关性\nSpearman vs 标签", "高维组学 → 候选子集"),
        (Emu(2900000), "② 去冗余\n|ρ| > 0.9 删其一", "降低共线性"),
        (Emu(4200000), "③ 数量约束\n保留约 5–10 个", "适配小样本 n≈53"),
        (Emu(5500000), "④ 仅训练折筛选\n验证折不参与", "避免信息泄漏"),
    ]
    y0 = Emu(1950000)
    for i, (top, title, note) in enumerate(steps):
        add_rounded_rect(s, Emu(500000), top, Emu(1800000), Emu(1000000), BOX_FILL, title, size=13)
        add_rounded_rect(s, Emu(2800000), top + Emu(150000), Emu(4200000), Emu(700000), BOX_FILL2, note, size=14, bold=False)
        add_rounded_rect(
            s,
            Emu(7400000),
            top + Emu(150000),
            Emu(4000000),
            Emu(700000),
            BOX_FILL3 if i == 0 else RGBColor(0xFC, 0xE4, 0xD6) if i == 3 else BOX_FILL2,
            ["组学全集", "去相关后", "入模组学", "每折独立"][i],
            size=14,
        )
        if i < 3:
            add_arrow_down(s, Emu(1250000), top + Emu(1020000), Emu(200000), Emu(220000))
    add_textbox(
        s,
        Emu(500000),
        Emu(6200000),
        Emu(11000000),
        Emu(400000),
        "原则：几何特征默认保留；组学必须「折内筛选」。全数据先筛再 CV 会偏乐观，不作主报告。",
        size=13,
        color=ORANGE,
    )


def slide_model_main(prs):
    s = new_slide(prs)
    page_title(s, "模型构建（主路径）")
    add_rect(s, Emu(400000), Emu(1350000), Emu(2200000), Emu(380000), ACCENT, "模型构建", size=14)
    add_rounded_rect(
        s,
        Emu(400000),
        Emu(1800000),
        Emu(2200000),
        Emu(4200000),
        BOX_FILL,
        "任务类型：\n扁平多分类\n标签 ∈ {1,2,4,5}\n\n特征：\n几何 + 折内组学\n\n验证：\n分层 4 折 OOF\n\n基线：\n多数类≈49.1%",
        size=13,
        bold=False,
        align=PP_ALIGN.LEFT,
    )
    models = [
        (Emu(2900000), "BalancedRF\n（主推荐）", BOX_FILL3),
        (Emu(5100000), "XGBoost", BOX_FILL2),
        (Emu(7300000), "随机森林 RF", BOX_FILL2),
        (Emu(9500000), "HistGBDT /\nLightGBM", BOX_FILL2),
    ]
    for left, name, fill in models:
        add_rounded_rect(s, left, Emu(1800000), Emu(2000000), Emu(1600000), fill, name, size=15)
    add_rounded_rect(
        s,
        Emu(2900000),
        Emu(3700000),
        Emu(8600000),
        Emu(2300000),
        BOX_FILL,
        "主模型结果（OOF）：BalancedRF + 几何 + 折内组学\n"
        "Accuracy ≈ 69.8%　|　QWK ≈ 0.651　|　Macro-F1 ≈ 0.689\n"
        "召回：类别1≈0.62　类别2≈0.76　类别4=1.00　类别5≈0.67\n"
        "设定：n_estimators=500，max_features=sqrt；类别不平衡用 BalancedRF",
        size=15,
        bold=False,
        align=PP_ALIGN.LEFT,
    )


def slide_model_compare(prs):
    s = new_slide(prs)
    page_title(s, "模型比较与超参数要点")
    # table-like boxes
    headers = ["模型", "OOF Acc", "OOF QWK", "Macro-F1", "备注"]
    rows = [
        ["BalancedRF", "0.698", "0.651", "0.689", "主推荐"],
        ["XGBoost", "0.623", "0.590", "0.642", "次优"],
        ["RF", "0.623", "0.498", "0.587", "普通 RF"],
        ["HistGBDT", "0.585", "0.613", "0.615", "—"],
        ["LightGBM", "0.566", "0.603", "0.570", "—"],
        ["多数类基线", "0.491", "—", "—", "全猜 1"],
    ]
    col_w = [Emu(2200000), Emu(1600000), Emu(1600000), Emu(1600000), Emu(2800000)]
    x0, y0 = Emu(900000), Emu(1600000)
    x = x0
    for w, h in zip(col_w, headers):
        add_rect(s, x, y0, w, Emu(450000), ACCENT, h, size=13)
        x += w
    for ri, row in enumerate(rows):
        x = x0
        y = y0 + Emu(450000) + ri * Emu(650000)
        fill = BOX_FILL3 if ri == 0 else (BOX_FILL2 if ri % 2 == 0 else WHITE)
        for ci, (w, cell) in enumerate(zip(col_w, row)):
            add_rounded_rect(s, x, y, w, Emu(600000), fill, cell, size=13, bold=(ri == 0 or ci == 0))
            x += w
    add_textbox(
        s,
        Emu(900000),
        Emu(6100000),
        Emu(10500000),
        Emu(450000),
        "同协议对照：折内组学筛选 + 分层 4 折；几何特征始终进入模型。",
        size=13,
        color=DARK,
    )


def slide_explore(prs):
    s = new_slide(prs)
    page_title(s, "探索路径：1 vs 2 与级联")
    add_rect(s, Emu(400000), Emu(1400000), Emu(5500000), Emu(380000), ACCENT, "二元：直接切开 vs 内镜辅助口内切口", size=13)
    add_rounded_rect(
        s,
        Emu(400000),
        Emu(1850000),
        Emu(5500000),
        Emu(4000000),
        BOX_FILL,
        "子集：仅标签 1 与 2（n=43；26 vs 17）\n验证：分层 5 折 OOF\n\n最佳：二元 Logistic 回归 + 几何 + 折内组学\nAUC ≈ 0.81　Accuracy ≈ 74%\n\n仅几何版：LR AUC ≈ 0.76（更弱）\n\n用途：解释「易混淆两档」的可分性；\n不替代扁平多分类主报告。",
        size=14,
        bold=False,
        align=PP_ALIGN.LEFT,
    )
    add_rect(s, Emu(6200000), Emu(1400000), Emu(5500000), Emu(380000), ORANGE, "级联：先粗分再细分（备选）", size=13)
    add_rounded_rect(
        s,
        Emu(6200000),
        Emu(1850000),
        Emu(5500000),
        Emu(4000000),
        RGBColor(0xFC, 0xE4, 0xD6),
        "Step1：T={1,2} vs 其余（或等价粗分）\nStep2：在 T 内用 LR 区分 1 vs 2\n\n正式同折级联整体弱于扁平 BalancedRF\n（误差串联）\n\n仅几何级联常优于几何+组学级联\n\n现状：备选探索，不作主定稿",
        size=14,
        bold=False,
        align=PP_ALIGN.LEFT,
    )


def slide_evaluation(prs):
    s = new_slide(prs)
    page_title(s, "评估指标与验证设计")
    add_rect(s, Emu(400000), Emu(1400000), Emu(2200000), Emu(380000), ACCENT, "验证与指标", size=14)
    add_rounded_rect(
        s,
        Emu(400000),
        Emu(1850000),
        Emu(2200000),
        Emu(4000000),
        BOX_FILL,
        "分层 K 折\nout-of-fold\n\n报告：\nAccuracy\nQWK\nMacro-F1\nMAE\n各类 Recall\n\n对照：\n多数类基线",
        size=14,
        bold=False,
    )
    boxes = [
        (Emu(3000000), "受试者工作特征\n（1 vs 2 任务：AUC）", BOX_FILL2),
        (Emu(5600000), "混淆矩阵 /\n错分病例复核", BOX_FILL2),
        (Emu(8200000), "特征重要性\n（树模型）", BOX_FILL3),
    ]
    for left, text, fill in boxes:
        add_rounded_rect(s, left, Emu(1850000), Emu(2300000), Emu(1400000), fill, text, size=14)
    add_rounded_rect(
        s,
        Emu(3000000),
        Emu(3500000),
        Emu(7500000),
        Emu(2350000),
        BOX_FILL,
        "临床解读取向（对应参考稿「临床应用分析」位置）\n"
        "• 多分类以 QWK 反映有序术式跨度（邻近错分惩罚低于跨档错分）\n"
        "• 1 vs 2 用 AUC 评估「是否需内镜辅助」这一关键分界\n"
        "• 后续可补充校准曲线 / DCA（需更大样本与概率校准）",
        size=14,
        bold=False,
        align=PP_ALIGN.LEFT,
    )


def slide_stats_software(prs):
    s = new_slide(prs)
    page_title(s, "统计分析与软件环境")
    add_rounded_rect(
        s,
        Emu(400000),
        Emu(1500000),
        Emu(5600000),
        Emu(4500000),
        BOX_FILL,
        "统计分析要点\n\n"
        "• 分类性能：OOF Accuracy、Macro-F1、QWK、MAE\n"
        "• 二元任务：AUC、Balanced Accuracy、Kappa\n"
        "• 特征筛选：折内 Spearman + 去相关（|ρ|>0.9）\n"
        "• 类别不平衡：BalancedRF / class_weight\n"
        "• 基线对照：多数类分类器\n"
        "• 探索性分析与主分析分开报告，避免选择性报告",
        size=14,
        bold=False,
        align=PP_ALIGN.LEFT,
    )
    add_rect(s, Emu(6400000), Emu(1500000), Emu(5200000), Emu(380000), ACCENT, "软件与工具", size=14)
    tools = [
        (Emu(2000000), "Python\nnnU-Net / PyTorch"),
        (Emu(3000000), "PyRadiomics\n影像组学"),
        (Emu(4000000), "scikit-learn\n建模与 CV"),
        (Emu(5000000), "ITK-SNAP / Slicer\n标注与部署"),
    ]
    for top, text in tools:
        add_rounded_rect(s, Emu(6400000), top, Emu(5200000), Emu(850000), BOX_FILL2, text, size=14)
    add_textbox(
        s,
        Emu(400000),
        Emu(6200000),
        Emu(11200000),
        Emu(400000),
        "流水线脚本：scripts/难度评分全流程.py（清洗 → 入选 → 几何/组学 → 折内建模）",
        size=12,
        color=ORANGE,
    )


def main():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    slide_tech_route(prs)
    slide_segmentation(prs)
    slide_features(prs)
    slide_selection(prs)
    slide_model_main(prs)
    slide_model_compare(prs)
    slide_explore(prs)
    slide_evaluation(prs)
    slide_stats_software(prs)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"saved: {OUT}")
    print(f"slides: {len(prs.slides)}")


if __name__ == "__main__":
    main()
