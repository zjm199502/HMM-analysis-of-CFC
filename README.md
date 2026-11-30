# HMM analysis of CFC

用隐马尔可夫模型（HMM）分析 Med Associates 条件恐惧箱（VideoFreeze）的 motion index 数据。

当前进度：**第 1 步，分析核心（命令行版）**。GUI 和 Windows/Mac 安装包是后续步骤。

## 方法

1. **读取**：Excel 或 CSV，每列一只动物，每行一帧（30 Hz）。有无表头均可，没有表头时自动命名为 `Mouse_01`、`Mouse_02`……
2. **预处理**：按时间分箱（默认 1 秒，取帧均值），每个箱加上 U(0,1) 去量化噪声（motion index 是整数，冻结时大量为 0；不加噪声时，高斯 HMM 会把一个状态压缩到 0 上，方差趋近于 0，状态数选择就会失效），再做 `log(1+x)` 变换。
3. **状态数**：默认固定为 **K = 4**（冻结 / 低活动 / 中等活动 / 高活动；基于 20210901 数据的比较确定）。加 `--auto-k` 可改为无监督选择：对 K = 2…8 分别拟合一维高斯 HMM，每个 K 随机初始化 10 次，取似然最高的一次。默认用 **BIC 拐点规则**（`bic_elbow`）：取 BIC 落在"最小值 + 5% × 总下降幅度"以内的最小 K。数据点上千时，BIC 往往会随着状态拆分一直缓慢下降，这条规则选的是曲线变平的位置。也可以改用 `bic`（BIC 最小值）或 `aic`。
4. **状态命名**：按平均运动量从低到高排序，最低的是 `Freezing`，最高的是 `High activity`。
5. **解码与指标**：用 Viterbi 算法得到每只动物的状态序列，计算每只动物在各状态的时间占比、平均停留时长（秒）、bout 数、每分钟转换次数，以及模型转移矩阵和经验转移矩阵。
6. **组间比较**：两组用 Mann-Whitney U 检验（附 rank-biserial 效应量），三组及以上用 Kruskal-Wallis 检验，各指标的 p 值做 BH-FDR 校正。

## 安装与使用

```bash
pip install -e .
hmm-cfc analyze "Motion index of 20210901.xlsx" --random-groups 2
```

常用参数：

| 参数 | 含义 | 默认 |
|---|---|---|
| `--fps` | 帧率 | 30 |
| `--bin` | 分箱宽度（秒） | 1 |
| `--start / --end` | 分析时间窗（秒） | 全程 |
| `--kmin / --kmax` | 状态数搜索范围 | 2 / 8 |
| `--criterion` | 配合 `--auto-k`：`bic_elbow` / `bic` / `aic` | `bic_elbow` |
| `--k` | 状态数 | 4 |
| `--auto-k` | 无监督选择状态数（在 kmin–kmax 中） | 关 |
| `--groups file.csv` | 分组表（两列：animal, group） | – |
| `--random-groups N` | 随机分成 N 组（仅用于验证流程） | – |
| `--seed` | 随机种子（结果可复现） | 0 |

## 输出

`<文件名>_results/` 文件夹包含：

- `hmm_results.xlsx`，包含以下工作表：Info、States（各状态参数和对应的典型 motion index）、Per-animal metrics、Group comparison、Model selection、两种转移矩阵、状态序列（编号和名称两种形式）、P(freezing) 后验概率、Time course（每 60 秒的状态占比）、Binned motion
- `figures/`：状态栅格图、发射分布、BIC 曲线、转移矩阵、分组占比和停留时长、冻结时间进程，每张图都有 PNG 和 PDF 两种格式
- `parameters.json`：本次分析使用的全部参数

## 开发

```bash
pip install -e ".[dev]"
pytest
```
