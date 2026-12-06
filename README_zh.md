# 二聚化 $\mathrm{H}_8$ 氢链的重整化密度矩阵下折叠：边缘自旋、有效模型层级与电子关联

**[简体中文](README_zh.md) | [English](README.md)**

本仓库归档复旦大学物理学系 2026 年秋季《凝聚态物理》课程论文的源代码、输入与分析脚本、处理后的完整数据集及论文正式矢量图件：

> **Renormalized Density Matrix Downfolding of Dimerized $\mathrm{H}_8$ Chains: Edge Spins, Effective Model Hierarchy, and Electronic Correlation**  
> （二聚化 $\mathrm{H}_8$ 氢链的重整化密度矩阵下折叠：边缘自旋、有效模型层级与电子关联）  
> 胡博涛（Botao Hu）、李语晨（Yuchen Li）、杨远青（Yuanqing Yang）*（按姓氏拼音首字母排序，等权贡献）*  
> 复旦大学物理学系，上海 200433（2026 年 12 月）

---

## 研究概述

本工作将重整化密度矩阵下折叠（RDMD）[Y. Chang, S. Joshi, and L. K. Wagner, [Phys. Rev. B **110**, 195103 (2024)](https://doi.org/10.1103/PhysRevB.110.195103)] 从等间距氢链推广至开边界键长交替（二聚化）$\mathrm{H}_8$ 链，围绕以下三个紧密衔接的层次展开系统研究并提供完整复现材料：

1. **拟合前的全电子多参考态能谱与自旋响应（正文第 II–III 节）**：复现等间距 $\mathrm{H}_8$ 基线，建立无相互作用有限长 Su–Schrieffer–Heeger（SSH）模型与局域自旋交替海森堡模型解析参照基准；沿固定 $\bar{r} = 3.0\,a_0$ 的二聚化扫描（$\delta$ 扫描，11 点）与固定 $\delta = +0.25\,a_0$ 的键长压缩扫描（$\bar{r}$ 扫描，8 点，共享锚点 G2，合计 18 个构型）完成反演对称 `400SA-CASSCF(8,8)` / `cc-pVTZ` 全活性空间计算，提取正交内禀原子轨道（IAO，保持局域原子特征的正交单粒子基）裸相互作用能标，并计算全 4900 态零温局域纵向自旋动力学响应谱 $S_j^{zz}(\omega)$。
2. **有效模型下折叠与算法对比（正文第 IV 节）**：构建基于六描述符的高斯混合模型与贝叶斯信息准则（GMM/BIC，自动区分低能自旋流形与高能电荷激发态的统计聚类判据）子空间筛选流程；在双耦合交替海森堡、纯跃迁 SSH 与三/四参数扩展 Hubbard–SSH 模型上系统对比对称扇区本征态配对 RDMD 与未重整化线性密度矩阵下折叠（DMD），利用 Hellmann–Feynman 算符锁定与二阶位力关系阐明缺相互作用模型在线性 DMD 下的“伪双 $J$”替代与本征态坍缩机制，并检验纵向电偶极光吸收谱。
3. **跨层级电子结构基准检验（正文第 V 节及附录 A）**：在全部 18 个开链几何构型上系统对比 RHF/ROHF、破缺对称 UHF、限制性/非限制性 CCSD 与 CCSD(T) 以及 400 根逐态强收缩二阶 $n$ 电子价态微扰论（`SC-NEVPT2`，计入活性空间外动态电子关联的多参考微扰方法），并在锚点构型 G2 上完成三维连续实空间共用 Jastrow 变分蒙特卡洛（`VMC`）采样验证。

---

## 论文图表与仓库文件对应表

| 论文模块 | 对应图表 | 处理后数据集路径 | 核心代码与绘图脚本 |
| :--- | :--- | :--- | :--- |
| **第 II 节**：等间距基线、二聚化几何与解析极限 | `Fig. 1` | `data/geometries.json`<br>`data/all_electron/uniform_baseline/`<br>`data/all_electron/analytical_limits/`<br>`data/all_electron/all18_pre_fitting_master.csv` | `scripts/all_electron/geometry_input.py`<br>`scripts/all_electron/a2_iao.py`<br>`scripts/all_electron/plot_fig1.py` |
| **第 III 节**：边缘四态流形、局域自旋谱 $S_j^{zz}(\omega)$ 与次端磁化 $m_2$ | `Figs. 2–4` | `data/all_electron/scan_delta_11pt.csv`<br>`data/all_electron/scan_rbar_8pt.csv`<br>`data/all_electron/descriptors_400/`<br>`data/all_electron/spin_spectra/` | `scripts/all_electron/a1_casscf.py`<br>`scripts/all_electron/a3_triplet.py`<br>`scripts/all_electron/plot_fig2.py` – `plot_fig4.py` |
| **第 IV.A–C 节**：低能子空间几何与有效模型层级 | `Figs. 5–6` | `data/downfolding/subspace_gmm_bic/`<br>`data/downfolding/heisenberg_and_hubbard_ssh/` | `scripts/downfolding/collect_six_features.py`<br>`scripts/downfolding/select_gmm.py`<br>`scripts/downfolding/fit_heisenberg_core.py`<br>`scripts/downfolding/fit_hubbard_ssh.py` |
| **第 IV.D 节**：线性 DMD 与 RDMD 对比、伪双 $J$ 坍缩与光学谱 | `Fig. 7`<br>`Tables I–II` | `data/downfolding/heisenberg_and_hubbard_ssh/`<br>`data/downfolding/optical_absorption/` | `scripts/downfolding/rdmd_match.py`<br>`scripts/downfolding/rdmd_match_holdout_checked.py`<br>`scripts/downfolding/optical_spectrum.py` |
| **第 V 节及附录 A**：HF、CC、400 根 SC-NEVPT2 与 G2 实空间 VMC | `Figs. 8–9`<br>`Tables III–VI` | `data/methods_hierarchy/geometry_summary.csv`<br>`data/methods_hierarchy/method_comparison.csv`<br>`data/methods_hierarchy/{hf,cc}_states.csv`<br>`data/methods_hierarchy/{neutral,cation}_7200.csv`<br>`data/methods_hierarchy/vmc_g2/` | `scripts/methods_hierarchy/nevpt_scan.py`<br>`scripts/methods_hierarchy/hf_cc_scan.py`<br>`scripts/methods_hierarchy/vmc.py`<br>`scripts/methods_hierarchy/analyze_vmc.py`<br>`scripts/methods_hierarchy/figures.py` |

---

## 目录结构

```text
dimerized-h8-rdmd/
├── README.md                              # 英文说明文档
├── README_zh.md                           # 中文说明文档
├── LICENSE                                # MIT 开源协议
├── requirements.txt                       # Python 依赖包列表
├── data/
│   ├── geometries.json                    # 全部 18 个开链几何的核坐标及 (r_bar, delta, r_A, r_B) 参数
│   ├── all_electron/                      # 第 II–III 节：400SA-CASSCF(8,8)、正交 IAO 参考能标与 4900 态自旋谱
│   │   ├── all18_pre_fitting_master.csv
│   │   ├── core7_master.csv
│   │   ├── scan_delta_11pt.csv
│   │   ├── scan_rbar_8pt.csv
│   │   ├── uniform_baseline/              # 等间距 H8 基准数据 (r = 2.4, 3.0, 3.6 a0)
│   │   ├── analytical_limits/             # 八格点有限长 SSH 与交替海森堡精确参考曲线
│   │   ├── descriptors_400/               # 全部 18 个构型的前 400 根局域关联描述符表
│   │   └── spin_spectra/                  # 4900 态离散极点、展宽谱线及 G2 实空间自旋密度
│   ├── downfolding/                       # 第 IV 节：GMM/BIC 聚类、RDMD 与线性 DMD 下折叠及光吸收谱
│   │   ├── subspace_gmm_bic/
│   │   ├── heisenberg_and_hubbard_ssh/
│   │   └── optical_absorption/
│   └── methods_hierarchy/                 # 第 V 节及附录 A：HF、耦合簇、7200 根 SC-NEVPT2 与共用 Jastrow VMC
│       ├── geometry_summary.csv           # 表 IV（18 个构型 CASSCF 与 SC-NEVPT2 汇总）
│       ├── method_comparison.csv          # 表 III（G2 代表值与 18 构型平均绝对偏差）
│       ├── hf_states.csv                  # 表 V–VI（RHF/ROHF 与 UHF 中性及阳离子能量）
│       ├── cc_states.csv                  # 表 V–VI（R/RO-CCSD(T) 与 U-CCSD(T) 能量）
│       ├── spin_thresholds.csv
│       ├── magnetization_comparison.csv
│       ├── neutral_7200.csv               # 全部 18 x 400 个中性多重态 CASSCF 与 SC-NEVPT2 能量
│       ├── cation_7200.csv                # 全部 18 x 400 个阳离子态 CASSCF 与 SC-NEVPT2 能量
│       └── vmc_g2/                        # G2 处共用 Jastrow 与纯 CAS 试探波函数 VMC 能量及自旋密度
├── scripts/
│   ├── verify_paper_tables.py             # 一键核验归档数据集完整性与正文表 I–VI 关键数值
│   ├── all_electron/                      # PySCF 400SA-CASSCF(8,8)、正交 IAO 提取及图 1–4 绘制脚本
│   ├── downfolding/                       # 六描述符 GMM/BIC、精确对角化、RDMD / 线性 DMD 及光学谱脚本
│   └── methods_hierarchy/                 # HF/CC、SC-NEVPT2、PyQMC VMC 计算及图 8–9 绘制脚本
└── figures/                               # 论文全部 9 张正式矢量图（PDF）
    ├── fig1_limits.pdf
    ├── fig2_spectrum_scans.pdf
    ├── fig3_spin_spectra.pdf
    ├── fig4_magnetization_trends.pdf
    ├── fig5_subspace_geometry.pdf
    ├── fig6_model_hierarchy_magnetization.pdf
    ├── fig7_eigenstate_collapse.pdf
    ├── fig8_nevpt2_scan.pdf
    └── fig9_vmc_g2.pdf
```

---

## 几何构型命名约定

所有长度均以玻尔半径 $a_0$ 为单位。保持关于链中点的空间反演对称性，四条奇键 `(1–2, 3–4, 5–6, 7–8)` 取键长 $r_A = \bar{r} + \frac{6}{7}\delta$，三条内部偶键 `(2–3, 4–5, 6–7)` 取键长 $r_B = \bar{r} - \frac{8}{7}\delta$，满足七键平均核间距 $\bar{r} = (4r_A + 3r_B)/7$ 与半键长差 $\delta = (r_A - r_B)/2$：

- **核心锚点构型（`G1–G7`）**：`G1` $(3.60, +0.25)$，`G2` $(3.00, +0.25)$，`G3` $(2.40, +0.25)$，`G4` $(3.00, -0.25)$，`G5` $(2.70, +0.25)$，`G6` $(3.00, +0.45)$，`G7` $(3.00, +0.40)$。
- **其余 $\delta$ 扫描构型（固定 $\bar{r} = 3.00\,a_0$，`D00–D07`）**：$\delta = 0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.35\,a_0$。
- **其余 $\bar{r}$ 扫描构型（固定 $\delta = +0.25\,a_0$，`R2p6–R3p4`）**：$\bar{r} = 2.60, 2.80, 3.20, 3.40\,a_0$。

---

## 快速核验与复现说明

### 1. 环境准备

第一性原理量子化学与实空间量子蒙特卡洛生产计算基于 Python 3.11、`PySCF 2.14.0` 与 `PyQMC 0.8.1` 完成；数据复核、有效模型下折叠与成图仅依赖常规科学计算包：

```bash
pip install -r requirements.txt
```

### 2. 一键核验归档数据集与论文表格

在仓库根目录运行校验脚本，可自动核对全部 18 个几何基准表、第 IV 节下折叠汇总（`Tables I–II`）、第 V 节及附录 A 跨方法对照表（`Tables III–VI`）、G2 实空间 VMC 能隙及全部 9 张正式图件：

```bash
python3 scripts/verify_paper_tables.py
```

### 3. 重新生成拟合前全电子与解析对照图件（`Figs. 1–4`）

```bash
python3 scripts/all_electron/plot_fig1.py
python3 scripts/all_electron/plot_fig2.py
python3 scripts/all_electron/plot_fig3.py
python3 scripts/all_electron/plot_fig4.py
```

---

## 开源许可

本仓库代码与数据遵循 [MIT License](LICENSE) 发布。
