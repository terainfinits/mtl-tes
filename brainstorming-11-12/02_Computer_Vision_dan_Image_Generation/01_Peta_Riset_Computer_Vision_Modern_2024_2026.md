# 01 — Peta Riset Computer Vision Modern (2024–2026)

> **Tentang dokumen ini:** Peta lengkap lanskap riset **Computer Vision (CV)** paling mutakhir (2024–2026) — terpisah sepenuhnya dari folder Multi-Task Learning — mencakup 6 pilar utama: **Vision Foundation Models (DINOv3 & SAM 2)**, **3D Gaussian Splatting (3DGS)**, **Vision Mamba (SSM)**, **Test-Time Adaptation (TTA)**, **All-in-One Image Restoration & Adverse Weather**, serta **Neural-Symbolic & Multimodal Visual Reasoning**.

---

## 1. Pergeseran Besar Computer Vision di 2024–2026

Computer Vision telah melewati fase "melatih arsitektur CNN/ViT kecil dari nol untuk satu dataset sempit". Pada 2024–2026, paradigma CV bergerak menuju **Visual General Intelligence (VGI)** dan **adaptasi efisien di atas *Foundation Models***:

```mermaid
flowchart LR
    A["Vision Foundation Models<br/>(DINOv3, SAM 2, SigLIP)"] --> D["Aplikasi Nyata &<br/>Celah Riset Q2/Q3"]
    B["Arsitektur Efisien & 3D<br/>(Vision Mamba, 3DGS)"] --> D
    C["Robustness & Reasoning<br/>(TTA, Degraded CV, MLLM)"] --> D
```

---

## 2. Enam Pilar Utama Computer Vision 2024–2026

### Pilar 1 — Vision Foundation Models: DINOv3 & SAM 2
1. **DINOv3 (Scaling Self-Supervised Dense Feature Learning):**
   - Meneruskan DINOv2, **DINOv3** memecahkan masalah klasik degradasi peta fitur spasial padat (*dense feature degradation*) selama pelatihan skala besar melalui teknik **Gram Anchoring**.
   - Menghasilkan representasi visual *self-supervised* yang luar biasa kuat lintas domain—dari citra natural hingga **citra satelit (*aerial/remote sensing*)** dan **citra medis 2D/3D**—bahkan tanpa *fine-tuning* penuh!
2. **SAM 2 (*Segment Anything Model 2*):**
   - Membawa segmentasi *promptable* dari gambar statis ke **video real-time** menggunakan *Hiera encoder* ringan + *streaming memory mechanism*.
   - **Celah riset panas:** SAM 2 sangat kuat di objek umum, tetapi masih sering lemah pada **objek tipis/buram (*camouflaged*, pembuluh darah medis, retakan infrastruktur, objek kecil di drone/satelit)** dan saat terjadi oklusi panjang. Adaptasi ringan (LoRA / *adapter* / *domain prompt*) di atas DINOv3 atau SAM 2 adalah tambang emas untuk publikasi Q2/Q3!

### Pilar 2 — 3D Gaussian Splatting (3DGS) & 3D Scene Understanding
- **3DGS** telah menggeser NeRF sebagai standar utama rekonstruksi 3D *real-time* karena kecepatan render-nya yang sangat tinggi.
- **Arah riset terkini (2025–2026):**
  - **Compact / Compressed 3DGS:** Memangkas jumlah Gaussian (*probabilistic pruning*, kuantisasi) agar bisa jalan di HP/VR/edge.
  - **Surface Reconstruction & Oriented Gaussians (2DGS/PGSR):** Memperbaiki akurasi geometri permukaan & *mesh* dari 3DGS yang awalnya hanya bagus di tampilan RGB.
  - **Feature-3DGS & 2D-to-3D Distillation:** Menyuling fitur semantik dari DINOv2/DINOv3/SAM 2/CLIP langsung ke ruang 3D (*open-vocabulary 3D segmentation & editing*).
  - **Sparse-View & Degraded 3DGS:** Rekonstruksi 3DGS dari hanya 3–6 foto atau foto buram/*low-light* (sangat ringan compute-nya dan sangat disukai reviewer!).

### Pilar 3 — Vision Mamba (State-Space Models / SSM)
- **Masalah yang dipecahkan:** *Self-attention* pada ViT memiliki kompleksitas kuadratik $\mathcal{O}(N^2)$ terhadap jumlah *patch*. Pada citra resolusi sangat tinggi (patologi digital, citra satelit, inspeksi PCB, video panjang), ViT terlalu lambat dan boros VRAM.
- **Keunggulan Vision Mamba:** Kompleksitas **linear $\mathcal{O}(N)$** dengan *receptive field* global.
- **Celah riset terbuka:**
  - *Directional scanning artifact*: Cara memindai gambar 2D menjadi urutan 1D (*raster, snake, Hilbert, multi-scale*) masih sangat memengaruhi performa.
  - Desain *Hybrid CNN–Mamba* untuk **edge / mobile deployment** dan **medical/remote sensing segmentation**.

### Pilar 4 — Test-Time Adaptation (TTA) & Robustness di Dunia Nyata
- **Inti Masalah:** Model CV yang akurat 95% di laboratorium sering anjlok menjadi 50% ketika menghadapi *domain shift* di lapangan (hujan deras, kabut, malam hari, silau lampu, *motion blur*, perbedaan merek kamera MRI/CT).
- **Pendekatan Modern:** Menyesuaikan parameter ringan (*LayerNorm/BatchNorm*, *visual prompts*, atau *batch statistics*) **saat inferensi hanya dari sampel uji tanpa label**, termasuk **Continual TTA** (kondisi lingkungan berubah terus dari cerah → hujan → malam tanpa *forgetting*).
- **Celah riset:** Mencegah *error accumulation / model collapse* saat TTA berjalan lama pada *batch size* kecil (1–4 gambar) atau aliran data tidak seimbang (*class-imbalanced TTA*).

### Pilar 5 — All-in-One Image Restoration & Low-Level Vision
- **Tren 2024–2026:** Bergeser dari model restorasi satu-tugas (1 model khusus *deraining*, 1 model khusus *dehazing*, 1 model khusus *denoising*) menuju **All-in-One Restoration** (1 model mengenali jenis degradasi secara otomatis melalui *degradation prompt* atau *frequency guidance*).
- **Celah riset Q2/Q3:** *Compound / real-world degradation* (hujan + malam + blur secara bersamaan) dengan arsitektur ringan berbasis **Wavelet/FFT + Mamba/Transformer**.

### Pilar 6 — Multimodal VLMs & Neural-Symbolic Geometric Reasoning
- **Tren 2025–2026:** Mengatasi halusinasi spasial pada *Multimodal Large Language Models (MLLMs)* (misal salah menghitung objek, salah posisi kiri/kanan/jarak) dengan menggabungkan *visual foundation backbone* (DINOv3/SAM 2) dan modul penalaran geometris/simbolik eksplisit.

---

## 3. Ringkasan Celah Riset CV yang Ramah GPU & Cocok untuk Q2/Q3

| Topik CV | Kebutuhan GPU | Keunggulan untuk Publikasi Q2/Q3 |
|---|---|---|
| **Adaptasi SAM 2 / DINOv3 (LoRA/Adapter)** untuk Medis / Satelit / Industri | **Ringan** (1 GPU 12–16 GB) | *Foundation model* sudah kuat, fokus kontribusi di modul adaptasi domain & *boundary refinement*. |
| **Hybrid CNN–Vision Mamba** untuk Segmentasi/Deteksi Resolusi Tinggi | Sedang (1 GPU 16–24 GB) | Topik arsitektur yang sedang naik daun, mudah menunjukkan keunggulan FLOPs/FPS vs ViT. |
| **Continual / Small-Batch Test-Time Adaptation (TTA)** | **Ringan** (1 GPU 12–16 GB) | Tidak butuh training ulang dari nol, eksperimen cepat pada *CIFAR-10-C / ImageNet-C / ACDC / Medis*. |
| **Sparse-View / Low-Light 3D Gaussian Splatting** | Sedang (1 GPU 16–24 GB) | Hasil visual 3D sangat memukau reviewer (*The Visual Computer*, *Machine Vision & Applications*). |
| **Lightweight All-in-One Image Restoration** (Frequency + Prompt) | Sedang (1 GPU 16–24 GB) | Metrik jelas (PSNR, SSIM, LPIPS) & visual perbandingan *before/after* sangat meyakinkan. |

---

> **Lanjut baca:** [02_Peta_Riset_Image_Generation_2024_2026.md](./02_Peta_Riset_Image_Generation_2024_2026.md) untuk peta lengkap riset Image Generation modern!
