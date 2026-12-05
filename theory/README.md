# 导槽出口姿态模型与台架功效分析

2026-12-04 写定，早于任何正式释放。对应理论方向 1（条带在有间隙的导槽或导管里如何出口）和方向 2（误差传播、功效分析、写定判据）。完整报告见 Claude 文档[《导槽出口姿态模型与台架判据》](https://claude.ai/artifact/SEQ6KnE355pag8D8w4VPbh)。

## 结论

- 预弯条带在有间隙的导槽里两端贴一侧壁、中段贴另一侧壁。槽够长（L ≥ 2√(6gR)）时出口朝弯曲一侧多倾 α_c = √(1.5g/R)，出口中心偏 +g/2，与推出长度和上游进给无关。g 为槽净宽减实测膜厚。
- 台架 g = 0.06 mm、L = 18 mm 时 T（R = 85 mm）多倾 1.86°，M（R = 185 mm）多倾 1.26°。原计划 ±1.5° 的反向 Δy 从 −0.206 mm 缩到 −0.101 mm；两组半径各比目标远 10% 时预测不再反转。
- 2000 次模拟中，±1.5° 的现象判定成立概率只有 0.49–0.71；±2.5° 在 0.96 以上，0.0115 mm/px 时模型判定也有 0.99。12-04 决定改为 ±2.5°，已写入 release_10x。
- 可选 `--subpixel-yaw` 细化出口角。用 1,200 张合成图逐帧比较两种读法，覆盖 −4° 至 +5°、0.10–0.15 mm 条带及清晰、模糊、低对比度三种成像条件。在 50 px/mm 下，出口角绝对误差的第 99 百分位由二值读法的 0.678–0.751° 降至 0.089–0.234°；在 87 px/mm 下由 0.297–0.484° 降至 0.030–0.100°。台架误差界用独立参考物和同一读法核定。[软件使用说明](../release_10x/软件使用.md)

## 运行

与 release_10x 相同的 Python 环境（NumPy、SciPy、Matplotlib、OpenCV）。在本目录运行：

```
python -B -m unittest -v test_guide_exit test_study_rules
python -B exit_pose_report.py     # 接触模型、验证、台架与器件结果和图，约 70 s
python -B raster_errors.py        # 合成图上 track_release 的误差
python -B thresholds.py           # 各比较可判定的误差界上限
python -B mc_power.py 2000        # 功效分析，约 15 min
```

## 正式试验中的两步

12-05，看任何释放之前，按实测槽宽、膜厚和槽长冻结间隙模型预测（输出文件夹非空时拒绝覆盖）：

```
python -B predict_exit_plan.py --runs ../release_10x/session_01/runs.csv --specimens ../release_10x/session_01/specimens.csv --clearance <g> --clearance-bound 0.01 --guide-length <L> --out ../release_10x/session_01/contact_plan
```

反向角取 runs.csv 里的标签。选“按条带补偿”时加 `--compensate`，每次释放的设定角在 contact_plan_runs.csv 的 setting_deg 列。

生成 `contact_plan` 后可按[软件使用说明](../release_10x/软件使用.md)在拍摄前检查预计效应是否可分辨。将命令中的 `session_01` 换成实际的实验目录名。

若要直接检验导槽附加倾角，再检查对齐工况预测的 T−M 倾角差是否可分辨。命令读取当天的 `yaw_bound_deg`（图像读取出口角的单次误差界）和 `setting_bound_deg`（转台实际设定角的单次误差界），并在终端输出 JSON。若省略后者，程序沿用方案中假定的 0.05°，实际判定应采用独立校准值。预检与试后判定读取同一误差文件。

```
python -B study_rules.py --tilt-preflight --bounds ../release_10x/session_01/bounds.json --contact-plan ../release_10x/session_01/contact_plan
```

记 w 为两个单次误差界之和的两倍。若预测区间下界大于 w，叠加误差后的可能读数均为正。若下界大于 2w，即使出现最不利的读数，正式判定区间的下界仍为正。例如 g=0.06±0.01 mm、L=18 mm、R_T=85±0.2 mm、R_M=185±0.2 mm 时，预测下界约 0.546°。若转台界为 0.05°，图像读角界需小于约 0.086° 才有后一重保证。这一步仅检查直接倾角检验的分辨能力。尖端排序和 G 的检验沿用各自的位置误差界。

12-08，`analyze_batch.py report` 之后运行全试验判定，结果写到 analysis/study_verdict.json：

```
python -B study_rules.py --analysis ../release_10x/session_01/analysis --specimens ../release_10x/session_01/specimens.csv --bounds ../release_10x/session_01/bounds.json --contact-plan ../release_10x/session_01/contact_plan
```

四个误差界由控制实验核定后填入 bounds.json。各误差界需要达到的门槛见报告“写定的判据”一节。

## 文件

| 文件 | 作用 |
|---|---|
| guide_exit.py | 出口姿态：闭式解、带不等式约束的离散梁、非线性弹性线、扁条在圆管里的间隙 |
| predict_exit_plan.py | 开测前冻结每次释放和每对配对的间隙模型预测 |
| study_rules.py | 全试验判定：现象、模型偏差、圆弧对直线、出口角 |
| mc_power.py | 36 次释放设计的蒙特卡洛，用未改动的 analyze_batch 与 study_rules 打分 |
| thresholds.py | 各比较在最坏情况下可判定的误差界上限 |
| raster_errors.py | 合成图上现有追踪软件与亚像素读法的误差 |
| exit_pose_report.py | 模型验证、台架与器件结果、三张图 |
| test_guide_exit.py、test_study_rules.py | 回归测试，14 项 |
| results/ | 上述脚本输出的 CSV、日志和图 |

本目录只读取 `../exit_geometry.py` 和 `../release_10x/` 中的代码，不修改它们。

## 模型假设

平面、准静态，槽壁刚性平直，条带曲率沿长度均匀，唇口不传弯矩。摩擦只算了唇口。槽内滚转、出平面变形、装管停留后的粘弹回复和流动都没有纳入；功效分析用“释放后曲率少 20%”代表这类偏差。栅格误差来自合成图，只是下限。
