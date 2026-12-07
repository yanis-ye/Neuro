# 预弯神经探针的出口姿态与释放轨迹

预弯探针刚离开导管时，出口偏角有多大，就足以抵消两种自由曲率带来的尖端位置差？本项目重读 Zhang 等人的 40 张探针自由形状图，计算首次触壁前的平面轨迹，并设计了一个十倍尺度的静水释放实验。仓库中的录像是软件验证用的合成数据，实物释放试验待完成。[原始论文](https://doi.org/10.1126/science.adh3916)

| 想做什么 | 从这里开始 |
|---|---|
| 看研究问题与数值结果 | [两页英文研究笔记](Preliminary_note_2026-12-03.pdf) · [中文预研计划](一周预研计划_出口姿态与预曲率_2026-12-03.md) |
| 检查 40 件样品的半径 | [逐件拟合方法和叠加图](figureS6/README.md) · [各样品数据](figureS6/fits.csv) |
| 搭建十倍释放台架 | [台架操作手册](release_10x/台架操作手册.md) · [可按原大打印的标定靶](release_10x/标定靶_原大打印.pdf) |
| 从录像检验轨迹反转 | [软件使用说明](release_10x/软件使用.md) · [四段合成录像及分析结果](release_10x/demo_synthetic/) |
| 开测前冻结预测，开测后判定 | [导槽出口姿态模型与判据](theory/README.md) |
| 带到实验室电脑 | [下载实验包 ZIP](十倍静水释放实验包.zip) |
| 看三项理论仿真 | [结果与复现命令](research_plan/README.md) · [两页英文研究预览](research_plan/Neuro_Research_Preview_2026-12-05.pdf) |
| 查看下一轮执行结果 | [12 月 6 日执行记录](research_plan/执行记录_2026-12-06.md) · [一阶矩与噪声预算](first_moment/README.md) |

## 运行合成录像测试

在仓库根目录、已激活的 Python 3.11–3.13 虚拟环境中运行：

```sh
python -m pip install -r release_10x/requirements.txt
python -m unittest discover -s release_10x -p "test_*.py" -v
python release_10x/test_pipeline.py --demo demo_replay
```

最后一条命令向新的空目录写入四段压缩录像，并用实际追踪程序检验对齐和反向偏角两种工况。

## 重算论文图像与力学预测

先从公开存档取得论文 Fig. 2、补充 PDF 和视频 S2。下载脚本会核对每个文件的大小和 SHA-256。离线时仍可查看仓库内的 CSV、叠加图和研究笔记。[补充材料存档](https://www.ebi.ac.uk/biostudies/studies/S-EPMC11412271)

```sh
python -m pip install -r release_10x/requirements.txt Pillow pypdf matplotlib
python fetch_sources.py
python figure2c/digitize.py
python figureS6/digitize.py
python -m unittest -v test_exit_geometry
python exit_geometry.py
python specimen_pairs.py
```
