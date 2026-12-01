"""In-app introduction to the analysis method (Chinese)."""
from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout

METHOD_HTML = """
<h2>分类方法介绍：隐马尔可夫模型（HMM）</h2>

<p>本软件把每只动物的 motion index 看作一段随时间变化的信号，假设动物在任一时刻处于少数几种
<b>看不见的行为状态</b>之一（如僵直、低活动、中等活动、高活动），每种状态产生特征不同的运动量，
状态之间按一定概率相互切换。隐马尔可夫模型（Hidden Markov Model, HMM）就是描述这种过程的统计模型：
它从数据中<b>无监督地</b>学出各状态的运动量分布和状态之间的转换概率，再推断每只动物每一秒处于哪个状态。
与传统“低于阈值且持续 ≥ 1 秒 = 僵直”的方法相比，HMM 不需要人为设定阈值，而且同时利用了运动量的大小和时间上的连续性。</p>

<h3>1. 数据预处理</h3>
<ul>
<li><b>分箱</b>：按帧率（默认 30 Hz）把逐帧数据按时间窗（默认 1 秒）求平均，1 个时间窗 = HMM 的 1 个时间步。</li>
<li><b>去量化</b>：motion index 是整数，僵直时大量为 0。每个时间窗加上 [0, 1) 的均匀随机数（随机种子固定，结果可重复），
避免大量完全相同的 0 让某个状态的方差塌缩为 0。</li>
<li><b>变换</b>：默认 log1p，即 log(1 + x)。运动量分布右偏严重，取对数后各状态更接近正态分布。也可选 sqrt 或不变换。</li>
</ul>

<h3>2. 模型</h3>
<ul>
<li><b>隐状态</b>：共 K 个。每个状态的观测（变换后的运动量）服从一个正态分布（均值、方差由模型学习），
即<b>高斯 HMM</b>。</li>
<li><b>转换矩阵</b>：P(下一秒处于状态 j | 当前处于状态 i)。对角线 P(停留) 即“状态稳定性”，越大说明该状态越持久。</li>
<li><b>所有动物共用一个模型</b>（多个实验日也共用一个模型），因此同一个状态在所有动物、所有实验日中含义相同，可以直接比较。</li>
<li><b>拟合</b>：用 Baum-Welch（EM）算法最大化似然。EM 可能停在局部最优，因此每个 K 做多次随机初始化
（“随机初始化次数”，默认 10），保留似然最高的结果。方差加了很弱的先验，防止退化。</li>
<li><b>状态命名</b>：按各状态的平均运动量从低到高排序：最低者为 Freezing（僵直），最高者为 High activity。
K = 4 时依次为 Freezing / Low / Moderate / High activity。</li>
<li><b>解码</b>：用 Viterbi 算法求每只动物最可能的状态序列（状态栅格图），并用前向-后向算法给出每一秒属于各状态的后验概率
（导出表中的 P(freezing)）。</li>
</ul>

<h3>3. 状态数 K 的选择</h3>
<p>默认 <b>K = 4</b>（僵直 / 低活动 / 中等活动 / 高活动），这是在示例数据上比较 K = 3 和 K = 4 后选定的，
便于不同实验之间使用相同的状态定义。也可以勾选“自动选择 K（无监督）”，在给定范围内（默认 2–8）每个 K 各拟合一次，按信息准则选择：</p>
<ul>
<li><b>BIC</b> = −2 · log L + p · ln(n)，其中 L 为似然，p 为自由参数数，n 为时间步总数。
BIC 越小越好，它在“拟合得更好”和“参数更多”之间折中。</li>
<li><b>AIC</b> = −2 · log L + 2p，对参数数的惩罚较轻，倾向于选更多状态。</li>
<li><b>bic_elbow（默认）</b>：数据有成千上万个时间步时，BIC 往往随 K 增大持续缓慢下降，多出的状态只是把已有状态再细分。
bic_elbow 取“BIC 已经降到总降幅的 95% 以内”的最小 K，即曲线变平的拐点。</li>
</ul>
<p>建议：先用自动选择看看 BIC 曲线和各状态的运动量分布（“状态分布”页），再决定固定使用哪个 K；
比较不同组或不同实验时请使用相同的 K 和参数。</p>

<h3>4. 输出指标</h3>
<ul>
<li><b>时间占比</b>：处于该状态的时间比例（僵直占比可与传统 freezing % 对照）。</li>
<li><b>平均持续时长</b>：每次进入该状态后连续停留的平均秒数；<b>Bout 数</b>：进入该状态的次数。</li>
<li><b>状态稳定性 P(停留)</b>与<b>转换概率 P(A→B)</b>：由每只动物解码出的状态序列计算。</li>
<li>以上指标既按整段记录计算，也按你在 Protocol 页设定的每个时间段计算。</li>
</ul>

<h3>5. 组间比较</h3>
<p>两组用 Mann-Whitney U 检验，多组用 Kruskal-Wallis 检验（均为非参数检验，不要求正态）。
同一时间段内对所有指标做 Benjamini-Hochberg FDR 校正。</p>

<h3>6. PCA / UMAP 可视化</h3>
<ul>
<li><b>时间点视图</b>：每个点是一只动物的一秒。用该秒前后几秒（“上下文窗口”）的运动量作为特征，
降到二维后按 HMM 状态着色。若各颜色各自成团、边界清楚，说明状态划分与数据结构吻合；若某两种颜色大量混在一起，
可考虑减少 K。</li>
<li><b>动物视图</b>：每个点是一只动物（或一只动物的一个时间段），特征为它的各状态时间占比、平均持续时长、稳定性和转换概率
（标准化后），按分组或自定义列着色，用来观察动物是否按组聚集。</li>
<li><b>PCA</b>（主成分分析）是线性方法，坐标轴有明确含义（括号内为解释的方差比例），距离可以直接比较。
<b>UMAP</b> 是非线性方法，更善于展示局部的聚类结构，但图中簇之间的距离和簇的大小没有定量意义，
且结果受随机种子和参数影响。两者都只用于直观展示，不替代统计检验。</li>
</ul>

<h3>7. 由视频计算运动指数（背景差分）</h3>
<ul>
<li><b>用途</b>：没有 VideoFreeze 运动指数，或想用视频独立核对时，可在“导入原始数据文件夹”中把运动指数来源选为
“由视频计算（背景差分）”，或用“从视频导入（背景差分）”直接导入视频文件。之后的 HMM 分析流程完全相同。</li>
<li><b>背景</b>：在整段视频中均匀抽取约 400 帧，每个像素取 97% 分位（亮箱体中较亮的值），得到不含小鼠的空箱图像。</li>
<li><b>分割小鼠</b>：比背景暗出“检测阈值”（默认 35 个灰度级）的像素视为小鼠；忽略画面底部（默认 20%，栅格和托盘），
用 5 像素开运算去掉噪点，取最大的连通块。</li>
<li><b>运动指数</b>：每帧统计前后两帧小鼠区域内灰度变化超过“变化阈值”（默认 25）的像素数。
与 VideoFreeze 的思路相同，但只计小鼠身上的变化，不受灯光闪烁、栅格反光等影响。也可改用轮廓变化像素数。</li>
<li><b>局限</b>：如果小鼠几乎整段视频都不动，它会被当成背景的一部分而检测不到（软件会提示检测率偏低）；
小鼠颜色与箱体接近、或有强阴影时，请在“参数与预览”中调整阈值和忽略区域并检查橙色区域是否正好盖住小鼠。</li>
</ul>

<h3>参考文献</h3>
<ul>
<li>Rabiner LR (1989). A tutorial on hidden Markov models and selected applications in speech recognition. <i>Proc IEEE</i> 77:257–286.</li>
<li>Schwarz G (1978). Estimating the dimension of a model. <i>Ann Stat</i> 6:461–464.（BIC）</li>
<li>McInnes L, Healy J, Melville J (2018). UMAP: Uniform Manifold Approximation and Projection for dimension reduction. arXiv:1802.03426.</li>
</ul>
"""


class MethodDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("分类方法介绍")
        self.resize(760, 680)
        lay = QVBoxLayout(self)
        view = QTextBrowser()
        view.setOpenExternalLinks(True)
        view.setHtml(METHOD_HTML)
        lay.addWidget(view)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
