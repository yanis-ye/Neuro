# 三个文献力学基准

这里复现公开理论的标准边界条件，并用独立求解路径检查现有代码。结果验证方程与数值实现；不验证实际探针材料、制造可行性、盐响应或分支成功率，也没有拟合论文实验点。

在仓库根目录运行：

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -B -m mechanics_benchmarks.run
python -B -m unittest -v mechanics_benchmarks.test_benchmarks
```

`--output` 可指定另一结果目录。一次运行生成 CSV、JSON 和[三联图](results/literature_benchmarks.png)。仅需现有 NumPy、SciPy、Matplotlib。

## Wang 硬磁悬臂

[Wang 等，Hard-magnetic elastica，JMPS 142 (2020) 104045](https://doi.org/10.1016/j.jmps.2020.104045) 的[作者公开 PDF](https://www.imechanica.org/sites/default/files/Hard-magnetic%20Elastica.pdf)，第 8 页式 (33)、第 9 页式 (45)–(46)、第 10 页式 (51)、第 11–12 页 Fig. 7，给出全长均匀轴向磁化、垂直均匀场下的夹持自由悬臂。取弧长坐标 ξ=s/L，夹端角度为零，末端弯矩为零：

\[
\theta''(\xi)=-\Lambda\cos\theta,\quad\theta(0)=0,\quad\theta'(1)=0,
\qquad\Lambda=\frac{MBA L^2}{EI}=4\frac{MB}{G}(L/C)^2.
\]

最后一个等号只适用于本基准的矩形全磁性截面和 E=3G。叠层探针应使用自己的复合 EI 和磁性截面积，不能直接套用 L/C。

- 重算 Fig. 7 的理论曲线：L/C=10、17.5、20.5、41，横轴 η=MB/G 从 0 到 0.02，共 204 点。高场部分使用边值问题求解，不借用原杆代码的 85° 角度上限。
- 在 Λ=0.05、0.2、1、2、5，用独立第一积分求积与边值问题相互核对。第一积分为 θ′²=2Λ(sin θ_tip−sin θ)，末端积分奇点经变量替换消除；最大横移比差约 1.37×10⁻¹⁰。
- 同一批点用现有 `solve_elastica` 的 32/64 单元计算，全部收敛且未触及角度上限。最大横移比误差由 6.06×10⁻⁵ 降至 1.52×10⁻⁵；64 单元最大角误差 0.00356°。另在 Λ=5、20、134.48 将 BVP 容差从 2×10⁻⁸ 收紧到 2×10⁻¹⁰，最大横移比变化约 1.2×10⁻¹²。

本文没有重新数字化 Fig. 7 的实验方点或 FEM 虚线。原文 p.10 所列 G=303 kPa、M=144 kA/m，与 p.11 正文及 p.12 图注的若干物理场强/η 数字未完全对应；因此本基准保留明确的无量纲横轴，不用这些换算推导材料规格。本文参数也不证明 5 µm 磁性涂层可制备。

## Timoshenko 双层曲率

[Timoshenko，Analysis of Bi-Metal Thermostats，JOSA 11 (1925) 233–255](https://doi.org/10.1364/JOSA.11.000233)，第 1 节 pp.234–235，由轴力和弯矩平衡得到自由双层的曲率。令 m=h_g/h_s、n=E_g/E_s、h=h_g+h_s，以活性层相对基底的自由应变差 Δε 代替热失配应变：

\[
\kappa=\frac{6\Delta\varepsilon(1+m)^2}
{h[3(1+m)^2+(1+mn)(m^2+1/(mn))]}.
\]

独立实现上述标量公式，对比现有 `laminate_response` 的矩阵力矩平衡。厚度比 0.1–10、模量比 10⁻⁴–100、正负失配应变的 40 个组合，最大相对差 1.98×10⁻¹³。等厚等模量时退化为 κ=3Δε/(2h)。这只核对小应变、理想粘接、均匀本征应变、自由梁假设，不验证凝胶的非均匀扩散、粘接强度或有限变形。原文[公开转录](https://studylib.net/doc/18068247/analysis-of-bi-metal-thermostats-the)可核查推导背景；计算公式还由独立力矩平衡直接验证。

## Hong / Flory–Rehner 自由溶胀

[Hong 等，JMPS 56 (2008) 1779–1793](https://doi.org/10.1016/j.jmps.2007.11.010) 的[作者公开 PDF](https://suo.seas.harvard.edu/sites/g/files/omnuum4271/files/suo/files/200.pdf)，式 (21)–(24) 给出网络弹性和混合自由能；第 5 节指定 Nv=0.001、χ=0.2，第 6 节 p.1788（PDF 第 10 页）报告纯溶剂、零应力下的自由伸长比 3.215。

令 J=λ³，在 kT/v 单位下使用

\[
W(J)=\frac{Nv}{2}(3J^{2/3}-3-2\ln J)+(J-1)\ln(1-1/J)+\chi(1-1/J).
\]

其中与原文相差的常数 χ 不影响驻值。独立求根、直接能量最小化、复步长能量导数，以及现有 `swelling_shape` 残差的无限链长极限互相核对。得到 λ=3.2150215、J=33.2316303，与论文舍入值相符，局部能量二阶导数为正。此例不包含盐、PVA 关联自由能、凝胶约束或时间演化，不是对项目盐响应参数的重新标定。

## 文件

`wang_fig7_theory.csv` 为理论曲线，`wang_independent_checks.csv` 为三条求解路径对照，`wang_tolerance_refinement.csv` 为高场 BVP 容差检查，`timoshenko_checks.csv` 为双层核对，`benchmark_summary.json` 保留来源、误差与证据范围。6 项单元测试覆盖零场、小场、非线性第一积分、双层、自由溶胀稳定性和输入边界。
