<img src="hmm_cfc/assets/icon.png" width="96" align="right" alt="HMM-CFC logo">

# HMM analysis of CFC

用隐马尔可夫模型（HMM）分析 Med Associates 条件恐惧箱（VideoFreeze）的 motion index 数据。

当前版本：**1.0.0**。Windows 与 Mac（Apple 芯片）安装包在 [Releases](https://github.com/zjm199502/HMM-analysis-of-CFC/releases) 页面下载。

## 桌面软件（GUI）

```bash
pip install -e ".[gui]"
hmm-cfc-gui
```

- **导入原始数据文件夹**（推荐）：直接选 VideoFreeze 的输出文件夹（每个实验日一个子文件夹，每次记录有同名的 `.raw`、`.txt` 和视频）。软件自动识别：
  - 实验日（子文件夹，按日期排序，名称去掉日期前缀）；
  - 每个 box 的 motion index（从 `.raw` 读取，帧率、阈值也从文件读取）；
  - protocol（Tone / Shock 的开始和时长，嵌在 `.raw` 里，不需要另外导入）；
  - 动物 ID（报告里的 Animal 字段，或实验名称中的 `1-3&3-1`、`1-1,1-2` 等，按顺序对应 Box #1、#2；文件名和实验名不一致时按文件名）；
  - 视频和画面（多 box 的 `.wmv` 每个 box 是一路画面，自动选对应的那一路；画面顺序与 box 相反，已自动处理，必要时可在视频同步页手动切换画面）；
  - 名称标签（如 `ctrl`、药物名），可勾选作为分组；VideoFreeze 冻结%（按 VideoFreeze 规则计算）加入动物表。
  导入前会列出识别结果，推测的、重复的、未识别的 ID 用颜色标出，可直接修改。也可以把文件夹拖进窗口。
- **项目管理**：所有内容保存在一个 `.hmmcfc` 项目文件里，包括数据副本、protocol、分析时间段、分组、参数、拟合结果和视频路径。重新打开后可以继续调整和可视化，不用重新拟合。
- **多个实验日**：一个项目里可以添加多个 motion index 文件（如训练 / 测试 / 消退，可多选或拖入），动物 ID 相同即视为同一只动物。所有实验日共用一个 HMM，状态定义一致；protocol 和时间段按实验日分别设置。没有设置时间段的实验日自动按整段统计。
- **时间段模板**：按 protocol 为每个 Tone（或其它事件）一键生成 pre / during / post 时间段；在"组间比较"里勾选"按类型合并"，即可对所有事件求平均。时间段边界可以直接在图上拖动，靠近事件边缘时会自动吸附。
- **图表联动**：点击状态栅格图的任意位置，会跳到该动物该时刻的视频；点击柱状图中的点，会显示是哪只动物，双击则跳到该动物在该时间段的视频。
- **Protocol 与时间段**：导入 protocol 表（列为：名称、开始秒、结束秒、类型），事件会显示在全体平均运动曲线上方。在曲线上按住鼠标拖动，就能框出分析时间段，可以同时设多个，也可以一键把 protocol 事件转成时间段。HMM 对整段数据只拟合一次，所以各时间段的状态定义一致，可以直接比较。
- **参数**：状态数 K 默认 4，可调；"自动选择 K"为可选项。
- **可视化**：状态栅格图、状态分布（emissions）；组间比较：各时间段的时间占比、平均持续时长、bout 数、状态稳定性柱状图，附统计表；各组状态转换概率矩阵（对角线即状态稳定性）。
- **视频同步**：为每只动物载入视频，可设置时间偏移；视频下方的曲线和状态色带随播放同步移动，点击曲线可以跳转；在片段列表里双击某个状态片段，可以直接跳到视频对应位置。
- 修改分组或时间段后，统计结果会立即更新，不需要重新运行分析。
- 导出：Excel（含各时间段的指标和组间比较）+ PNG/PDF 图。
- **动物与分组表**：可以添加自定义列（如性别、年龄、批次），保存在项目文件中；右键列标题可重命名、删除，或把某列直接用作分组。导入分组表时，第 3 列起带表头的列会自动成为自定义列。
- **PCA / UMAP**：时间点视图（每只动物的每一秒，按 HMM 状态着色，用于检查状态是否分得开）和动物视图（每只动物或每个时间段一个点，按状态指标降维，按分组或任意自定义列着色）。
- **帮助 → 分类方法介绍**：HMM、预处理、K 的选择（BIC / AIC / bic_elbow）、指标和统计方法的中文说明。

### 下载安装

在 [Releases](https://github.com/zjm199502/HMM-analysis-of-CFC/releases) 页面下载最新版本：

- **Windows 10/11（64 位）**：`HMM-CFC-…-Windows-x64-Setup.exe`，双击后一路"下一步"，无需管理员权限，自动创建开始菜单和桌面快捷方式。若出现"Windows 已保护你的电脑"，点"更多信息 → 仍要运行"。
- **macOS（M1–M4 芯片）**：`HMM-CFC-…-macOS-arm64.dmg`，打开后把 HMM-CFC 拖到"应用程序"。软件没有 Apple 签名，第一次打开时在"应用程序"里按住 Control 点按 HMM-CFC →"打开"；仍被拦截时到"系统设置 → 隐私与安全性"点"仍要打开"。

发布新版本：修改 `hmm_cfc/__init__.py` 和 `pyproject.toml` 里的版本号，在 `packaging/release_notes/vX.Y.Z.md` 写好说明，合并到 main 即可。`auto-release.yml` 发现新版本号后会自动构建两个安装包和更新补丁，并创建 `vX.Y.Z` 标签和 Release；已安装的软件下次启动时会提示更新。（手动在 GitHub 上发布 Release 或推送标签也仍然可以。）

### 自动更新

软件每次启动时在后台检查 GitHub Releases（离线时静默跳过；可在"帮助"菜单关闭），也可以手动"帮助 → 检查更新"。

- **补丁更新**：每个 Release 附带 `HMM-CFC-patch-<版本>.zip`（完整的 `hmm_cfc` 程序代码，约 100 KB）和 `update.json`（版本、运行环境代号、SHA-256）。补丁是完整代码而不是相对某个版本的差分，所以**任何旧版本都可以一步更新到最新版**。补丁下载并校验后解压到用户数据目录（Windows `%LOCALAPPDATA%\HMM-CFC\updates`，Mac `~/Library/Application Support/HMM-CFC/updates`），不改动已安装的程序本身（Mac 签名不受影响，Windows 不需要管理员权限），重启后生效；新补丁导入失败时自动退回安装版本，也可以在"帮助"菜单里手动撤销补丁。
- **完整安装包**：当依赖库、Python 版本或打包方式变化时，需在 `hmm_cfc/__init__.py` 里把 `RUNTIME` 加 1，此时旧版本会改为下载完整安装包。补丁中新用到的、此前从未导入过的标准库模块也需要提高 `RUNTIME`。

## 方法

1. **读取**：Excel 或 CSV，每列一只动物，每行一帧（30 Hz）。有无表头均可，没有表头时自动命名为 `Mouse_01`、`Mouse_02`……
2. **预处理**：按时间分箱（默认 1 秒，取帧均值），每个箱加上 U(0,1) 去量化噪声（motion index 是整数，冻结时大量为 0；不加噪声时，高斯 HMM 会把一个状态压缩到 0 上，方差趋近于 0，状态数选择就会失效），再做 `log(1+x)` 变换。
3. **状态数**：默认固定为 **K = 4**（冻结 / 低活动 / 中等活动 / 高活动；基于 20210901 数据的比较确定）。加 `--auto-k` 可改为无监督选择：对 K = 2…8 分别拟合一维高斯 HMM，每个 K 随机初始化 10 次，取似然最高的一次。默认用 **BIC 拐点规则**（`bic_elbow`）：取 BIC 落在"最小值 + 5% × 总下降幅度"以内的最小 K。数据点上千时，BIC 往往会随着状态拆分一直缓慢下降，这条规则选的是曲线变平的位置。也可以改用 `bic`（BIC 最小值）或 `aic`。
4. **状态命名**：按平均运动量从低到高排序，最低的是 `Freezing`，最高的是 `High activity`。
5. **解码与指标**：用 Viterbi 算法得到每只动物的状态序列，计算每只动物在各状态的时间占比、平均停留时长（秒）、bout 数、**状态稳定性**（下一个时间箱仍处于同一状态的概率）、**状态间转换概率** P(A→B)、每分钟转换次数，以及模型转移矩阵。设置了时间段时，每个时间段分别计算。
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
| `--windows file.csv` | 分析时间段 / protocol 表，按时间段分别统计 | – |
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
