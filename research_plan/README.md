# 柔性神经接口的三项理论预研

**最新状态（2026-12-07）**：[纯理论原始计划](纯理论与仿真计划_2026-12-07.md) 已逐项批判性复核；当前数值、修正及未解决输入见 [执行记录](批判性复核与执行_2026-12-07.md)。新版 [两页英文预览](Neuro_Research_Preview_v2_2026-12-07.pdf)、[一页推导](Neuro_Design_Rules_2026-12-07.pdf) 和 [一键重算入口](run_theory_stage.py) 已另存，原报告保留。

```sh
python -m pip install -r research_plan/requirements.txt
python -B research_plan/run_theory_stage.py --test --with-pdf
```

新增模块：[Q1/Q2 退距与姿态容差](../setback_design/README.md)、[Q3/Q4 损失与机制筛选](../design_screening/README.md)、[公开力学理论基准](../mechanics_benchmarks/README.md)、[Q5 三至四级局部导引](../inverse_design/README.md)。复审时从项目文件同步了四个早先模块：[branch_selection_contact](../branch_selection_contact/README.md)（230 例选支规则对接触求解全部一致，已在仓库内重跑复现）、[flow_loading](../flow_loading/README.md)、[viscoelastic_recovery](../viscoelastic_recovery/README.md)、[theory_roll_width](../theory_roll_width/README.md)。下文为此前三项研究的原有记录；新报告不使用 Fig. 2E 计数验证退距，也不把流动当作已证明可忽略。

计算考察预曲率、外加磁力矩和出口后溶胀如何改变分叉前的探针形状。比较对象是同一个明确给出尺寸的平面分岔算例。涉及两级分叉、事先指定路径或链式接触时，各模块给出了额外的几何假设。

- [两页英文研究预览](Neuro_Research_Preview_2026-12-05.pdf)
- [12 月 5 日原始计划](理论仿真预研计划_SOP_2026-12-05.md)
- [下一轮理论与仿真计划](下一轮理论仿真计划_2026-12-05.md)
- [12 月 6 日执行与条件复核](执行记录_2026-12-06.md)：一阶矩、噪声预算和磁标度已开始落地

## 入口与复现

在仓库根目录使用装有 NumPy、SciPy 和 Matplotlib 的 Python。生成 PDF 另需 ReportLab。以下命令各自重算本项 CSV 和图。

| 研究项 | 运行命令 | 说明 |
|---|---|---|
| 磁辅助选支 | `python -B -m magnetic_selection.study` | [分岔前接触、磁力矩和阈值](../magnetic_selection/README.md) |
| 多级反向设计 | `python -B -m inverse_design.run` | [两级几何、CMA-ES、独立抽样和接触复核](../inverse_design/README.md) |
| 变号规则 | `python -B -m inverse_design.switch_rule` | [一阶矩读法、变号窗口和曲率上限扫描](../inverse_design/README.md#变号规则结果的简化读法)，在反向设计之后运行 |
| 出口后溶胀 | `python -B -m swelling_shape.run` | [溶胀本构、动力学和相图](../swelling_shape/README.md) |
| 两页英文预览 | `python -B research_plan/build_preview.py` | 读取三项计算输出图，保存可打印的 PDF |
| 一阶矩与噪声预算 | `python -B -m first_moment.run` | [推导、首次分叉适用范围与误差分解](../first_moment/README.md) |
| 磁场标度核对 | `python -B -m magnetic_selection.scaling` | [有限磁层与出口噪声](../magnetic_selection/README.md) |

## 主要结果

- **磁辅助选支。** 居中、零退距时，20 mT 给 0.162 mm 外露段增加约 0.030° 的尖端转角。相同场在 1 mm 外露段增加约 1.14°，在若干接近分界的工况可翻转选支。固定材料和总剩磁预算时，将 T 的磁化集中到远端半段，使约 1 mm 工况的横向裕度增量从 6.72 增至 9.23 µm。[非线性复核与布局对照](../magnetic_selection/README.md)
- **多级反向设计。** 在当前两级几何和姿态情景下，尖端约 1.50–1.84 mm 内取曲率上限、其后反号的两参数规则给出约 97.5% 的快算到达率，与 CMA-ES 的 97.4% 接近；这不表示所有出口条件都必须变号。56 个独立场景中 CMA-ES 设计的接触与快算分类一致。规则的窗口、误差来源和均匀正曲率反例见 [变号规则与接触复核](../inverse_design/README.md#变号规则结果的简化读法)。
- **出口后溶胀。** 居中圆弧能沿前进方向到达嵴平面且越过 50 µm 偏置时，平衡半径上限为 0.287 mm。代表性 PVA 双层情景得到 22.1 mm。如果假设能做到 0.20 mm，临界溶胀数约为 0.785，超过该值时这组几何中推进过快。[参数及相图](../swelling_shape/README.md)

## 证据边界

40 件探针的数据来自对已发表补图的重读。制造误差的基线可追溯到 [逐件拟合](../figureS6/fits.csv)。计算几何、装夹姿态噪声、磁性层和溶胀双层参数是情景输入。到达比例是对所列抽样分布的条件估计，磁场和曲率阈值取决于几何、长度、材料和边界条件。台架标定模板和 36 次释放计划见[台架手册](../release_10x/台架操作手册.md)。

本地已含 PR #1 的提交历史和原 PR #2 的计划文档。原计划提到的 `branch_selection`、`flow_loading`、`viscoelastic_recovery` 和 `theory_roll_width` 历史模块当时未出现在已检查的 GitHub 分支或本地历史，本轮在 `branch_selection` 中建立了可复现的平面分岔和接触基线。复审时已从项目文件同步这四个模块；原 `branch_selection` 与本轮新建的同名包冲突，改名为 `branch_selection_contact`，代码与结果未改。黏弹性曲率损失范围在溶胀比较中作为情景输入；涉及流动和三维分岔的结论留待相应数据检验。
