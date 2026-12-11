# 02 — Arsitektur Multi-Task Learning Terbaru (2024–2026): MoE, LoRA, Model Merging, Mamba & Diffusion

> **Tentang dokumen ini:** Bedah mendalam evolusi arsitektur MTL dari model klasik (*Hard/Soft Sharing*) menuju 5 tren arsitektur paling panas di 2024–2026: **Mixture-of-Experts (MoE)**, **PEFT/LoRA & Model Merging**, **State-Space Models (Mamba)**, **Diffusion-based MTL**, serta **Degraded/Multimodal MTL**. Lengkap dengan celah riset di tiap arsitektur.

---

## 1. Mengapa Arsitektur MTL Klasik Mulai Ditinggalkan?

Pada era 2016–2021, arsitektur MTL didominasi oleh:
- **Hard Parameter Sharing:** Satu *encoder* (ResNet/VGG) dibagi mentah-mentah ke $T$ *decoder*. Murah, tapi rentan **konflik fitur (*feature interference*)** jika tugas tidak terlalu seragam.
- **Soft Parameter Sharing (Cross-Stitch, NDDR-CNN, MTAN):** Tiap tugas punya cabang jaringan sendiri yang dihubungkan oleh *attention/fusion*. Mengurangi konflik, tetapi jumlah parameter membengkak linear $\mathcal{O}(T)$ terhadap jumlah tugas.

Di era 2024–2026, tulang punggung AI adalah **pretrained Foundation Models** (Swin, ViT, DINOv2/DINOv3, CLIP, LLaMA, Qwen). Melatih ulang penuh *backbone* ratusan juta parameter untuk tiap kombinasi tugas terlalu mahal. Oleh karena itu, arsitektur MTL modern bergeser ke **modularitas, routing dinamis, adaptasi berperingkat rendah (*low-rank*), dan *decoder* generatif/linear-complexity**.

---

## 2. Lima Paradigma Arsitektur MTL Modern (2024–2026)

### Paradigma A — Mixture-of-Experts (MoE) & Low-Rank Experts
**Ide Inti:** Alih-alih memaksa semua tugas melewati bobot FFN/Attention yang identik, jaringan menyediakan sejumlah *expert* kecil dan sebuah **router** yang secara dinamis memilih *expert* mana yang aktif berdasarkan tugas (atau bahkan berdasarkan *token/patch* input!).

- **Paper Kunci Terbaru:**
  1. **MLoRE** — *Multi-Task Dense Prediction via Mixture of Low-Rank Experts* (Yang et al., **CVPR 2024**, arXiv:2403.17749).
     - Menggabungkan ide MoE dengan struktur *low-rank* pada *dense prediction* (NYUD-v2 & PASCAL-Context), menambahkan jalur konvolusi global untuk menangkap hubungan antar-tugas di berbagai skala tanpa ledakan parameter.
  2. **M³E** — *Mixture of Macro and Micro Experts for Continual Vision-and-Language Navigation* (Jiang et al., **ICLR 2026**).
     - Memperkenalkan *dual-router MoE*: *macro-level router* menangani fitur lingkungan global, sedangkan *micro-level router* menangani penyelarasan instruksi-visual lokal untuk mencegah *catastrophic forgetting* di multi-task embodied AI.
  3. **Transforming Vision Transformer: Towards Efficient Multi-Task Asynchronous Learning** (2025, arXiv).
     - Mengombinasikan struktur MoE dengan LoRA pada ViT agar banyak tugas visi dapat dipelajari secara asinkron tanpa interferensi parameter besar.

- **Celah Riset (Sangat Cocok untuk Q2/Q3):**
  - *Router collapse* pada dataset kecil/medis (semua tugas jatuh ke 1–2 expert yang sama).
  - Desain **Token-Aware / Frequency-Aware MoE Router** yang ringan (misalnya memisahkan fitur frekuensi rendah untuk *depth* dan frekuensi tinggi untuk *edge/segmentation*).

---

### Paradigma B — PEFT, Multi-Task LoRA & Model Merging (*Task Arithmetic*)
**Ide Inti:** Di era 2024–2026, banyak peneliti meninggalkan *joint multi-task training* yang mahal dari awal, lalu menggantinya dengan **komposisi modular pasca-pelatihan (*post-hoc composition*)**. Setiap tugas dilatih sebagai **LoRA / Task Vector** kecil ($\Delta W_t = B_t A_t$), lalu digabung (*merged*) atau diarahkan secara adaptif.

- **Paper Kunci Terbaru:**
  1. **LoRA Soups: Merging LoRAs for Practical Skill Composition Tasks** (Prabhakar et al., arXiv Dec 2024).
     - Memperkenalkan **CAT (*Concatenation of LoRAs*)** untuk menggabungkan modul LoRA per-keahlian menjadi model multi-skill tanpa akses ulang ke data mentah pelatihan.
  2. **Multi-Task Model Merging via Adaptive Weight Disentanglement** (arXiv Nov 2024).
     - Mengatasi interferensi parameter saat menggabungkan *task vectors* (*Task Arithmetic*) dengan memisahkan (*disentangle*) pembaruan bobot spesifik-tugas secara adaptif.
  3. **Multi LoRA Meets Vision: Merging Multiple Adapters to Create a Multi-Task Model** (arXiv Nov 2024).
     - Membawa paradigma penggabungan multi-LoRA dari NLP ke arsitektur Computer Vision.
  4. **MeTA-LoRA: Data-Efficient Multi-Task Fine-Tuning for Large Language Models** (arXiv Oct 2025).
     - Menyoroti kelemahan LoRA standar dalam memanfaatkan sinergi antar-tugas di skenario data terbatas, lalu mengusulkan desain fine-tuning multi-task yang hemat data.
  5. **Training-Free LLM Merging for Multi-Task Learning** (arXiv Jun 2025).
     - Menggabungkan model open-source (LLaMA/Qwen) secara *training-free* di ruang parameter untuk membangun kapabilitas multi-task tanpa melanggar privasi data.
  6. **PaLoRA: Pareto Low-Rank Adapters** (Dimitriadis et al., **ICLR 2025**).
     - Memetakan seluruh *Pareto front* secara kontinu di dalam *convex hull* dari adapter berperingkat rendah (hemat memori hingga 23–31× dibanding PFL konvensional!).

- **Celah Riset (Sangat Cocok untuk Q2/Q3):**
  - Penggabungan multi-LoRA pada **backbone visi modern (DINOv2/DINOv3, Swin, ConvNeXt)** untuk tugas medis atau *remote sensing* yang sering punya keterbatasan privasi data (data rumah sakit A hanya punya label klasifikasi, rumah sakit B hanya segmentasi → latih LoRA terpisah lalu *merge*!).
  - Mengatasi **sign conflict** dan **scale mismatch** saat menggabungkan LoRA dari tugas *heterogeneous* (regresi vs. klasifikasi).

---

### Paradigma C — State-Space Models (Mamba) untuk Multi-Task Learning
**Ide Inti:** *Cross-task self-attention* pada Transformer (seperti InvPT, TaskPrompter) memiliki kompleksitas kuadratik $\mathcal{O}(N^2)$ terhadap jumlah token spasial dan jumlah tugas. Pada gambar resolusi tinggi (medis, satelit, *dense prediction*), memori GPU langsung habis. **Mamba / Structured State-Space Models (SSM)** menawarkan pemodelan konteks global dengan kompleksitas **linear $\mathcal{O}(N)$**!

- **Paper Kunci Terbaru:**
  1. **MTMamba: Enhancing Multi-Task Dense Scene Understanding by Mamba-Based Decoders** (Lin et al., **ECCV 2024**, arXiv:2407.02228).
     - Memperkenalkan *Self-Task Mamba (STM)* untuk interaksi spasial jangka panjang di dalam satu tugas, dan *Cross-Task Mamba (CTM)* untuk pertukaran informasi lintas tugas secara efisien.

- **Celah Riset (Sangat Cocok untuk Q2/Q3):**
  - Adaptasi **Cross-Task Mamba** untuk **citra medis 2D/3D** (resolusi tinggi) atau **remote sensing** (citra satelit berukuran besar di mana ViT terlalu berat).
  - *Hybrid CNN-Mamba Multi-Task Decoder* yang menggabungkan detail lokal CNN dengan dependensi global Mamba untuk skenario *real-time / edge*.

---

### Paradigma D — Diffusion & Generative Decoders untuk MTL
**Ide Inti:** Alih-alih memprediksi semua peta tugas (*depth, segmentation, normals*) dalam satu *forward pass* deterministik, paradigma terbaru memodelkan prediksi multi-task sebagai **proses denoising kondisional gabungan**, sehingga korelasi spasial antar-tugas tertangkap secara alami dalam distribusi bersama (*joint distribution*).

- **Paper Kunci Terbaru:**
  1. **TaskDiffusion** — *Multi-Task Dense Predictions via Unleashing the Power of Diffusion* (Yang et al., **ICLR 2025**).
     - Memakai *joint denoising diffusion decoder* untuk memodelkan relasi antar-tugas secara implisit, mencapai hasil SOTA pada PASCAL-Context dan NYUD-v2.
  2. **AortaDiff: A Unified Multitask Diffusion Framework for Contrast-Free AAA Imaging** (**WACV / IEEE 2026**).
     - Menunjukkan kekuatan difusi multi-task di pencitraan medis: menggabungkan sintesis generatif (tanpa kontras) sekaligus prediksi analitik/segmentasi dalam satu kerangka.
  3. **SEM** — *Going Beyond Multi-Task Dense Prediction with Synergy Embedding Models* (Huang et al., **CVPR 2024**).
     - Mengusulkan modul interaktif berbasis *Expectation-Maximization (EM)* untuk memodelkan konsensus fitur antar-tugas secara eksplisit.

- **Celah Riset (Sangat Cocok untuk Q2/Q3):**
  - *Few-step / Flow-Matching Multi-Task Decoder*: TaskDiffusion masih lambat saat inferensi karena butuh beberapa langkah denoising. Menggantinya dengan **1–2 step Flow Matching / Rectified Flow** untuk prediksi multi-task adalah ide yang sangat segar!

---

### Paradigma E — MTL di Lingkungan Terdegradasi & Multimodal Foundation Pretraining (2025–2026)
- **Paper Kunci Terbaru:**
  1. **ALLNet: Multi-task Dense Prediction for Degraded Images** (Wang et al., **CVPR 2026**).
     - Menjawab kenyataan lapangan: model MTL standar anjlok drastis pada gambar buram, hujan, kabut, atau *noise*. ALLNet memodelkan pola degradasi sekaligus optimasi kolaboratif global lintas tugas pada NYUD-v2 & PASCAL-Context terdegradasi.
  2. **MTV: Revisiting Multi-Task Visual Representation Learning** (Di et al., **ACCV 2026** / arXiv Jan 2026).
     - Menyatukan *global semantic alignment* (CLIP-style), supervisi spasial padat (*dense*), dan *self-supervised learning* dalam satu pretraining multi-task menggunakan *expert pseudo-labels*.
  3. **C2M-DoT** — *Cross-modal Consistent Multi-View Medical Report Generation with Domain Transfer Network* (*Information Fusion*, Elsevier, **2026**).
     - Contoh jurnal kuat yang menggabungkan multi-view, multi-modal, dan konsistensi multi-task di domain medis.

---

## 3. Ringkasan Perbandingan Arsitektur MTL Modern

| Arsitektur | Keunggulan Utama | Kelemahan / Tantangan | Kebutuhan GPU (Perkiraan) | Cocok untuk Q2/Q3? |
|---|---|---|---|---|
| **MoE / MLoRE** | Mengurangi konflik fitur secara struktural | *Load balancing*, *router collapse* di data kecil | Sedang (1 GPU 16–24 GB) | **Sangat Cocok** |
| **Multi-LoRA / Merging** | Sangat hemat parameter & privasi data terjaga | Konflik tanda/skala antar tugas heterogen | **Ringan** (1 GPU 12–16 GB) | **Sangat Cocok** |
| **Mamba-based MTL** | Kompleksitas linear $\mathcal{O}(N)$, bagus untuk resolusi tinggi | Sensitif terhadap urutan *scanning* spasial 2D | Sedang (1 GPU 16–24 GB) | **Sangat Cocok** |
| **Diffusion MTL** | Representasi korelasi tugas sangat kaya | Inferensi lambat (multi-step denoising) | Berat–Sedang (24–48 GB) | Cocok (jika pakai *few-step* / *latent*) |
| **Degraded / Robust MTL** | Sangat relevan di dunia nyata (CCTV, medis, otonom) | Butuh desain tahan *domain shift* + degradasi | Sedang (1 GPU 16–24 GB) | **Sangat Cocok** |

---

> **Lanjut baca:** [03_Optimasi_Konflik_Gradien_dan_Pareto_MTL.md](./03_Optimasi_Konflik_Gradien_dan_Pareto_MTL.md) untuk memahami sisi matematis, *gradient conflict*, dan *Pareto MTL*!
