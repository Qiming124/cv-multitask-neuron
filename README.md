# 神经元多任务 CV 训练脚手架（Cls + Det + Seg）

PyTorch 工程：**3D 多任务 U-Net（CWMBS 主路径）** + 可选 **2D SpineDL** 路径。  
对齐课程 PPT 拓扑：`共享 Encoder → Feature Fusion → Cls / Det / Seg`。  
本仓库为**可运行脚手架**（模型、损失、Dataset 桩、S0–S3 训练入口、配置）；**默认不在此开 GPU 训练**。

---

## 数据路径

| 数据集 | 路径 | 说明 |
|--------|------|------|
| **CWMBS**（主训 3D） | `F:\sam3\datasets\`（本机 Windows） | 245 块 `256³`；WS/SN 分层 |
| **BigNeuron**（泛化对照） | `F:\sam3\datasets\` | 训后零样本 / 轻微调 |
| **SpineDL**（可选 2D） | Zenodo [19371462](https://zenodo.org/records/19371462) | 见下方下载 URL |

CWMBS 建议布局：

```text
F:\sam3\datasets\cwmbs\
  volumes\          # id.tif / id.nii.gz
  swc\              # id.swc
  splits\           # train.txt / test.txt
  derived\
    masks\          # id_mask.npy
    heatmaps\       # id_hm.npy
    manifest.csv
```

准备派生标签：

```bash
python scripts/prepare_cwmbs.py --root "F:/sam3/datasets/cwmbs"
```

---

## SpineDL 下载（Zenodo 19371462）

```bash
bash scripts/download_spinedl.sh ./datasets/spinedl
```

**精确下载 URL：**

- https://zenodo.org/api/records/19371462/files/Neuron_identification.zip/content  
- https://zenodo.org/api/records/19371462/files/Structure_identification.zip/content  
- https://zenodo.org/api/records/19371462/files/Image%20Information.xlsx/content  
- https://zenodo.org/api/records/19371462/files/SpineDL%20overview.png/content  

记录页：https://zenodo.org/records/19371462 · DOI `10.5281/zenodo.19371462`

MD5：

| 文件 | MD5 |
|------|-----|
| Neuron_identification.zip | `98d2dcf3b7f0ecacf3a5ee5909676bd3` |
| Structure_identification.zip | `5e3c634db1145adc136adc1d7c1427ac` |
| Image Information.xlsx | `01732860ec8cccfdbb1e4646a4bd6821` |
| SpineDL overview.png | `5948887cc39c4281eaa5ff6f2a3beea1` |

---

## 环境

```bash
pip install -r requirements.txt
# 建议 PyTorch 按本机 CUDA 从官网安装
```

---

## 快速冒烟（无真实数据 / 无 GPU 也可）

```bash
# 构建模型 + 一个合成 batch，不训练
python scripts/train.py --config configs/cwmbs_h100_baseline.yaml --stage s0 --dry-run

# 2D 路径冒烟
python scripts/train.py --config configs/spinedl_2d.yaml --stage s2 --dry-run
```

有数据与 H100 后按阶段训练：

```bash
python scripts/train.py --config configs/cwmbs_h100_baseline.yaml --stage s1
python scripts/train.py --config configs/cwmbs_h100_baseline.yaml --stage s2
python scripts/train.py --config configs/cwmbs_h100_baseline.yaml --stage s3
```

| 阶段 | 含义 | λ (cls, det, seg) |
|------|------|-------------------|
| S0 | 单块/合成 seg 冒烟 | 0, 0, 1 |
| S1 | Seg 预训 | 0, 0, 1 |
| S2 | 联合冷启动 | 0.2, 0.4, 1.0 |
| S3 | 联合均衡 | **0.4, 0.8, 1.0** |

评估 / 可视化：

```bash
python scripts/eval.py --config configs/cwmbs_h100_baseline.yaml --ckpt outputs/best_dice.pt
python scripts/export_vis.py --out-dir outputs/vis
```

---

## 目录结构

```text
configs/          # cwmbs baseline / stretch；spinedl 2d
data/             # SWC 栅格化、CWMBS / SpineDL Dataset、划分
models/           # 3D U-Net encoder/decoder、neck、三头、组装；可选 2D ResNet
losses/           # CE、Heatmap Focal、Dice+BCE、多任务加权
engine/           # Trainer（S0–S3 / AMP / 累积）、指标、滑窗推理
scripts/          # prepare / train / eval / export_vis / download_spinedl.sh
notebooks/        # 可选可视化
outputs/          # ckpt、tb、vis（gitignore）
```

---

## 模型要点（Baseline）

- 输入：`B×1×128³`（Stretch：192³ / 256³）
- Encoder：3D U-Net 四级，通道 `32–256`，GroupNorm(8)
- Cls：GAP(C5) → MLP → WS/SN（2 类）
- Det：中层 heatmap（Focal，`α=2, β=4`）
- Seg：全分辨率 logit（Dice + BCE）
- 优化：AdamW + cosine；H100 推荐 AMP **bf16**

设计文档见 Project Store：`训练方案-H100.md`、`多任务模型架构设计.md`、`数据准备说明.md`。

---

## 许可与引用

- SpineDL：CC BY 4.0（Zenodo）
- 请在论文/报告中引用对应数据集与方法文献（ADTL-Net、U-Net、CenterNet 等）
