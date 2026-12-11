# 01 — Fondasi & Taksonomi Multi-Task Learning (MTL) Modern (Hingga 2026)

> **Tentang dokumen ini:** Penjelasan paling mendasar namun komprehensif mengenai apa itu *Multi-Task Learning* (MTL), mengapa MTL penting, bagaimana evolusinya hingga era *Foundation Models* (2024–2026), taksonomi riset MTL, serta 5 masalah utama yang masih menjadi tambang ide publikasi.

---

## 1. Apa Itu Multi-Task Learning (MTL)?

Secara intuitif, **Multi-Task Learning (MTL)** adalah paradigma pembelajaran mesin di mana **satu model (atau sekumpulan parameter yang saling berbagi)** dilatih untuk menyelesaikan **beberapa tugas (*tasks*) secara bersamaan** dengan memanfaatkan kesamaan dan keterkaitan sinyal supervisi antar-tugas tersebut (*inductive transfer*).

Secara formal, diberikan $T$ tugas $\{\mathcal{T}_1, \mathcal{T}_2, \dots, \mathcal{T}_T\}$ dengan fungsi kerugian (*loss*) masing-masing $\mathcal{L}_t(\theta^{\mathrm{sh}}, \theta^{(t)})$:
- $\theta^{\mathrm{sh}}$ adalah **parameter bersama (*shared parameters*)** (misalnya *backbone* CNN, ViT, LLM, atau Mamba).
- $\theta^{(t)}$ adalah **parameter spesifik tugas (*task-specific parameters*)** (misalnya *prediction head*, *decoder*, *adapter*, atau *LoRA*).

Tujuan standar MTL adalah meminimalkan risiko gabungan:
$$\min_{\theta^{\mathrm{sh}}, \{\theta^{(t)}\}} \sum_{t=1}^{T} w_t \, \mathcal{L}_t(\theta^{\mathrm{sh}}, \theta^{(t)})$$
atau dalam sudut pandang **Multi-Objective Optimization (MOO)**, mencari himpunan solusi **Pareto-optimal** di mana tidak ada satu tugas pun yang bisa diperbaiki tanpa menurunkan kinerja tugas lain.

### Mengapa MTL Sangat Penting?
1. **Efisiensi Memori & Komputasi (Deployment):** Daripada menjalankan 5 model terpisah untuk segmentasi, kedalaman (*depth*), *surface normals*, deteksi tepi, dan *saliency*, cukup 1 *shared backbone* + *head* ringan. Sangat krusial untuk *edge devices*, mobil otonom, robotika, dan rumah sakit.
2. **Regularisasi Implisit (*Inductive Bias*):** Sinyal gradien dari tugas tambahan membantu mencegah *overfitting* pada tugas utama—terutama saat data berlabel terbatas (*low-data regime*).
3. **Representasi Lebih Kaya & Generalizable:** Tugas yang berbeda memaksa *backbone* mempelajari fitur yang saling melengkapi (misalnya: *depth* mengajarkan geometri 3D, *segmentation* mengajarkan batas semantik).
4. **Fondasi AI Generalis (*Foundation Models*):** Model modern seperti VLM, LLM, dan model *unified vision* pada hakikatnya adalah sistem MTL berskala raksasa.

---

## 2. Evolusi MTL dalam 3 Era Besar

Mengacu pada survei komprehensif terbaru **Yu et al. (2024)** (*"Unleashing the Power of Multi-Task Learning: A Comprehensive Survey Spanning Traditional, Deep, and Pretrained Foundation Model Eras"*, arXiv:2404.18961), perkembangan MTL dibagi menjadi 3 era:

```mermaid
flowchart LR
    A["Era 1: Traditional MTL<br/>(1997–2015)<br/>Feature Selection, Low-Rank,<br/>Kernel & Task Clustering"] --> B["Era 2: Deep MTL<br/>(2016–2022)<br/>Hard/Soft Sharing, Cross-Stitch,<br/>GradNorm, MGDA, PCGrad, Nash-MTL"]
    B --> C["Era 3: Foundation Model MTL<br/>(2023–2026+)<br/>MoE, LoRA/PEFT, Model Merging,<br/>Task Prompting, Diffusion/Mamba MTL,<br/>Post-Hoc Pareto Continuation"]
```

| Aspek | Era 1: Traditional MTL | Era 2: Deep MTL | Era 3: Foundation Model MTL (2024–2026) |
|---|---|---|---|
| **Mekanisme Sharing** | Regularisasi matriks bobot (low-rank, group sparsity) | Hard sharing (backbone sama) & Soft sharing (Cross-Stitch, MTAN) | Modular routing (**MoE**), **LoRA/Adapters**, **Learnable Prompts**, **Model Merging** |
| **Fokus Optimasi** | Konveks & *closed-form* | Loss weighting & *reactive gradient surgery* (PCGrad, CAGrad, Nash-MTL) | *Proactive conflict mitigation* (Sparse Training), **FAMO**, **FairGrad**, **Pareto Front Learning (PaLoRA)** |
| **Skala Tugas** | $2$–$10$ tugas sejenis | $2$–$5$ tugas dense/tabular | Puluhan hingga ratusan tugas lintas modalitas (*vision-language-action*) |
| **Fleksibilitas Preferensi** | Statis (1 titik solusi) | Statis atau butuh *retraining* untuk bobot baru | Dinamis / *Post-hoc* (geser trade-off tanpa training ulang) |

---

## 3. Taksonomi Lengkap Riset Multi-Task Learning

Agar brainstorming tidak kabur, seluruh riset MTL dapat dipetakan ke dalam **4 Pilar Utama**:

### Pilar 1 — *Architecture Design* ("Apa yang dibagi dan bagaimana membaginya?")
- **Encoder-Focused:** Berbagi *backbone* dengan mekanisme perhatian/routing (misalnya *Cross-Stitch*, *MTAN*, *Mod-Squad*, *MLoRE*).
- **Decoder-Focused:** Berbagi atau menyelaraskan interaksi fitur di tahap prediksi akhir (misalnya *PAD-Net*, *MTI-Net*, *InvPT*, *MTMamba*, *TaskDiffusion*).
- **Parameter-Efficient & Modular MTL (Tren 2024–2026):** Membekukan *backbone* pretrained (DINOv2/v3, CLIP, Swin, LLaMA) lalu memakai *task-specific LoRA*, *Mixture of LoRA Experts*, atau *Prompt Tuning*.

### Pilar 2 — *Optimization & Training Dynamics* ("Bagaimana melatih banyak loss tanpa saling merusak?")
- **Loss Balancing / Weighting:** Menyeimbangkan skala dan kecepatan belajar tiap loss (*Homoscedastic Uncertainty*, *GradNorm*, *DWA*, *FAMO*).
- **Gradient Manipulation:** Mengubah arah gradien yang berlawanan (*MGDA*, *PCGrad*, *CAGrad*, *Nash-MTL*, *FairGrad*).
- **Proactive & Structural Mitigation (2024–2026):** Mencegah konflik sebelum terjadi melalui *Sparse Training*, *Orthogonal Decomposition*, atau *Model Merging / ForkMerge*.
- **Pareto Front Learning (PFL):** Memetakan seluruh kurva trade-off Pareto dalam satu kerangka (*Hypernetworks*, *PaLoRA*, *Mode Connectivity*, *Post-hoc Pareto Continuation*).

### Pilar 3 — *Task Relationship & Grouping* ("Tugas mana yang cocok dilatih bersama?")
- **Task Affinity & Transferability:** Mengukur pasangan tugas mana yang menghasilkan *positive transfer* vs *negative transfer* (*Taskonomy*, *TAG*, *Proximal Inter-Task Affinity*).
- **Auxiliary-Task Learning:** Memilih atau memboboti tugas pembantu agar semata-mata mendongkrak 1 tugas utama (*AuxiLearn*, *Auto-Lambda*, *ForkMerge*).
- **Dynamic Task Grouping & Curriculum:** Mengelompokkan tugas secara adaptif sepanjang epoch pelatihan.

### Pilar 4 — *Domain & Setting Khusus* (Sangat Potensial untuk Jurnal Q2/Q3!)
- **Multi-Task Dense Prediction (CV):** NYUD-v2, PASCAL-Context, Cityscapes (Segmentasi + Depth + Normals + Edge + Saliency).
- **Medical Imaging MTL:** Klasifikasi + Segmentasi lesi + Prediksi prognosis/laporan medis (*heterogeneous tasks*, data tidak lengkap / *partial labels*).
- **Remote Sensing & Geospatial MTL:** Deteksi bangunan + Segmentasi tutupan lahan + Estimasi ketinggian (*multi-sensor optical + SAR*).
- **Multi-Task pada Kondisi Terdegradasi (*Degraded / Adverse Conditions*):** Prediksi multi-task pada gambar hujan, kabut, buram, *low-light* (contoh terbaru: **ALLNet, CVPR 2026**).
- **Partially-Labeled / Missing-Label MTL:** Di dunia nyata, jarang semua gambar punya label lengkap untuk semua tugas.
- **Federated / Continual / Test-Time Adaptation MTL:** Privasi data terdistribusi, tugas datang bertahap (*catastrophic forgetting*), atau adaptasi *domain shift* tanpa label.

---

## 4. Lima Masalah Fundamental MTL (Tambang Celah Riset!)

Setiap paper MTL yang kuat—baik untuk konferensi top maupun jurnal **Scopus Q2/Q3**—selalu menyerang minimal satu dari 5 masalah klasik dan modern ini:

1. **Negative Transfer (Transfer Negatif):**
   Kinerja satu atau beberapa tugas justru **lebih buruk** dibanding dilatih sendiri (*Single-Task Learning / STL*). Penyebabnya: perbedaan skala loss, konflik arah gradien ($\langle g_i, g_j \rangle < 0$), atau kapasitas parameter *shared* tidak cukup.
2. **Gradient Conflict & Dominance:**
   Tugas yang mudah atau punya magnitudo gradien besar mendominasi pembaruan bobot *shared*, sehingga tugas yang lebih sulit (misalnya *Surface Normals* atau *Edge*) terabaikan.
3. **Beban Komputasi Optimasi Gradien:**
   Banyak metode *gradient surgery* (PCGrad, MGDA, Nash-MTL) membutuhkan perhitungan gradien per-tugas secara terpisah ($T\times$ *backward pass*), yang sangat lambat ketika $T$ besar atau pada *foundation model*. (Inilah alasan munculnya **FAMO** dan **Sparse Training**).
4. **Missing / Partial Labels & Heterogeneity:**
   Dataset dunia nyata (medis, industri, *remote sensing*) hampir selalu memiliki **label parsial** (sampel A hanya punya label klasifikasi, sampel B hanya punya mask segmentasi) serta tingkat kesulitan dan tipe output yang sangat heterogen.
5. **Trade-off Statis vs. Kebutuhan Dinamis:**
   Model MTL tradisional hanya menghasilkan **satu titik kompromi tetap**. Jika pengguna ingin mengubah prioritas (misalnya saat malam hari memprioritaskan deteksi objek daripada segmentasi tekstur), model harus dilatih ulang—masalah yang kini dijawab oleh **Pareto Front Learning**, **LoRA Merging**, dan **Post-Hoc Pareto Continuation**.

---

## 5. Kapan MTL Layak Dijadikan Paper Jurnal Q2/Q3 vs. Q1/Top Conference?

| Target Venue | Ciri Kontribusi yang Cocok |
|---|---|
| **Konferensi Top (CVPR/ICCV/NeurIPS/ICLR) & Q1 Atas** | Paradigma baru, bukti teoretis kuat (konvergensi/geometri), mengalahkan SOTA di 3–5 benchmark besar standar secara ketat. |
| **Jurnal Scopus Q2** | Modifikasi arsitektur/optimasi yang terukur & elegan, kombinasi efektif (misal: *LoRA/MoE + conflict mitigation*, atau *partial-label MTL*), studi ablasi komprehensif, atau penerapan MTL modern yang solid di domain spesifik (medis, *remote sensing*, *degraded vision*, agrikultur, industri) dengan analisis mendalam. |
| **Jurnal Scopus Q3** | Evaluasi komparatif mendalam (*benchmarking* / *empirical study*), kerangka MTL ringan (*lightweight/edge MTL*) untuk skenario praktis, atau integrasi metode optimasi MTL yang teruji pada arsitektur modern dengan validasi statistik yang rapi. |

---

> **Lanjut baca:**
> - [02_Arsitektur_MTL_Terbaru_MoE_LoRA_Mamba_Diffusion.md](./02_Arsitektur_MTL_Terbaru_MoE_LoRA_Mamba_Diffusion.md) — Bedah mendalam arsitektur MTL 2024–2026.
> - [03_Optimasi_Konflik_Gradien_dan_Pareto_MTL.md](./03_Optimasi_Konflik_Gradien_dan_Pareto_MTL.md) — Bedah mendalam optimasi, konflik gradien, dan Pareto MTL.
> - [04_Bank_Ide_Riset_MTL_untuk_Jurnal_Q2_Q3.md](./04_Bank_Ide_Riset_MTL_untuk_Jurnal_Q2_Q3.md) — Ide riset siap eksekusi.
