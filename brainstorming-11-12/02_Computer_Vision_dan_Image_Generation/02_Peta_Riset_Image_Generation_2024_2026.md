# 02 — Peta Riset Image Generation Modern (2024–2026): DiT, Flow Matching, Unified Multimodal & Few-Step

> **Tentang dokumen ini:** Peta lengkap tren dan terobosan **Image Generation** 2024–2026 — menjelaskan pergeseran dari Diffusion U-Net menuju **Diffusion Transformers (DiT) & Flow Matching**, **Unified Multimodal Understanding & Generation**, **Controllable/Personalized Generation**, serta **Few-Step Distillation**, lengkap dengan celah riset yang realistis dikerjakan tanpa klaster ratusan GPU.

---

## 1. Pergeseran Paradigma Image Generation (2022 → 2026)

Jika era 2022–2023 adalah era **U-Net Latent Diffusion** (SD 1.5, SDXL), maka era **2024–2026** didominasi oleh **empat poros utama**:

```mermaid
flowchart TD
    IG["Image Generation Era 2024–2026"] --> P1["1. DiT + Flow Matching / Rectified Flow<br/>(SD3.5, FLUX, CurveFlow, FreqFlow)"]
    IG --> P2["2. Unified Multimodal Understanding & Generation<br/>(UNO, UniMRG, Autoregressive + Diffusion Hybrid)"]
    IG --> P3["3. Controllable & Personalized Generation<br/>(ControlAR, Coupled Diffusion, BootComp)"]
    IG --> P4["4. Few-Step Generation & Distillation<br/>(Trajectory Distribution Matching, pi-Flow, FewStepRL)"]
```

---

## 2. Bedah 4 Poros Utama Image Generation Terbaru (2025–2026)

### Poros 1 — Dari Diffusion ke Flow Matching & Diffusion Transformers (DiT)
Survei komprehensif terbaru (*"From Diffusion to Flow Matching: A Unified Survey and Dual-Branch Taxonomy for Image Generation"*, 2025–2026) menegaskan bahwa **Flow Matching / Rectified Flow** dipadukan dengan tulang punggung **Transformer (DiT)** telah menggantikan U-Net difusi konvensional karena lintasan transportasinya jauh lebih lurus (*near-straight ODE trajectories*), stabil dilatih, dan mengikuti *scaling laws*.

**Terobosan 2025–2026 yang wajib diketahui:**
1. **Non-Linear & Curvature-Guided Flow (`CurveFlow`, CVPR):**
   - Menunjukkan bahwa lintasan lurus sempurna (*straight rectified flow*) kadang memaksa jalur melewati area probabilitas rendah pada manifold data. Dengan *curvature guidance* teregulasi, keselarasan teks-gambar meningkat tajam.
2. **Frequency-Aware Flow Matching (`FreqFlow`, CVPR):**
   - Memisahkan generasi **struktur global frekuensi rendah** dan **detail tepi/tekstur frekuensi tinggi** dalam dua cabang adaptif terhadap waktu $t$ (mencapai FID 1.38 di ImageNet, melampaui DiT/SiT standar!).
3. **Progressive Multi-Resolution DiT (misal `NAMI`):**
   - Menggunakan lebih sedikit layer Transformer pada tahap *layout* resolusi rendah, lalu meningkatkan kapasitas secara progresif pada tahap detail resolusi 1024px — memangkas waktu inferensi secara drastis.
4. **Representation-Aligned Flow Matching (ICLR/NeurIPS):**
   - Mengatasi kelemahan klasik difusi/flow (representasi latennya sulit dipakai ulang untuk tugas pemahaman) dengan menyelaraskan encoder/fitur laten selama pelatihan.

---

### Poros 2 — Unified Multimodal Understanding and Generation
Salah satu tren paling eksplosif di 2025–2026 adalah menyatukan **pemahaman visual** (VQA, captioning, reasoning) dan **generasi visual** (text-to-image, editing) dalam **SATU model multimodal terpadu**.
- **Survei Fondasi:** *"Unified Multimodal Understanding and Generation Models: Advances, Challenges, and Opportunities"* (Zhao et al., arXiv Mei 2025 – Revisi Jan 2026) — memetakan arsitektur berbasis difusi, autoregresif, dan hibrida.
- **Understanding Membantu Generation (`UNO`, Liu et al., NeurIPS):**
  - *Steering Visual Generation in Unified Multimodal Models with Understanding Supervision*: Memakai sinyal gradien dari tugas pemahaman visual (captioning/regresi) pasca-pelatihan untuk langsung meningkatkan ketepatan generasi gambar.
- **Generation Membantu Understanding (`UniMRG`, Su et al., ICML):**
  - *Generation Enhances Understanding in Unified Multimodal Models via Multi-Representation Generation*: Memakai generasi multi-representasi (piksel, *depth*, segmentasi) untuk mengurangi halusinasi dan mempertajam persepsi visual.

---

### Poros 3 — Controllable, Coupled & Personalized Generation
Pengguna dan industri tidak hanya ingin "gambar bagus dari teks", melainkan **kendali presisi** atas tata letak (*layout*), pose, identitas, pakaian, pencahayaan, dan konsistensi antar-gambar:
- **`ControlAR` (ICLR):** Membawa kontrol spasial eksplisit (edge/depth/pose) ke model generasi **autoregresif diskret** (seperti LlamaGen) dengan teknik *prefilling control tokens* ala LLM.
- **Controllable Coupled Image Generation via Diffusion Models (Yuan et al., arXiv):** Mekanisme kontrol di level *cross-attention* untuk menghasilkan beberapa gambar dengan latar belakang konsisten tetapi objek independen yang fleksibel.
- **`BootComp` (CVPR):** Generasi gambar manusia terkontrol dengan beberapa pakaian (*multi-garment virtual try-on*) menggunakan *synthetic data pipeline* + *dual-path denoising*.
- **Training-Free Editing & Attention Manipulation:** Memanipulasi peta *self-attention* / *cross-attention* saat inferensi pada model *pretrained* (FLUX / SD3.5 / SDXL) untuk *zero-shot image editing*, *style transfer*, dan *inpainting* konsisten — **sangat ramah untuk riset dengan 1 GPU!**

---

### Poros 4 — Few-Step Generation, Distillation & RL Alignment
Inferensi 25–50 langkah masih terlalu lambat untuk aplikasi interaktif/mobile. Riset 2025–2026 mendorong generasi berkualitas tinggi hanya dalam **1–4 langkah (*few-step*)**:
- **Trajectory Distribution Matching (Luo et al., ICCV):** Memadukan *distribution matching* dan *trajectory matching* untuk menghasilkan teks-ke-gambar 1–4 langkah berfidelitas tinggi.
- **`pi-Flow` (Chen et al., ICLR):** *Policy-Based Few-Step Generation via Imitation Distillation* — memformulasi ulang model flow pretrained melalui *imitation learning* untuk generasi 4-langkah dengan keragaman (*diversity*) tinggi.
- **`FewStepRL` (arXiv):** Fine-tuning model difusi *few-step* menggunakan *Reinforcement Learning* / optimasi *reward* langsung (HPSv2, PickScore, Aesthetic, CLIPScore).

---

## 3. Strategi Realistis Riset Image Generation Tanpa Klaster Raksasa!

Kesalahan terbesar peneliti saat masuk ke *Image Generation* adalah mencoba melatih model *Text-to-Image* dari nol (butuh ratusan GPU). **Untuk riset di universitas / lab dengan 1–2 GPU (16–24 GB VRAM) menuju jurnal Q2/Q3**, gunakan 4 jalur strategis ini:

1. **Jalur *Training-Free / Inference-Time Guidance*:**
   - Memodifikasi jadwal *sampling*, manipulasi *attention/frequency*, atau *test-time guidance* pada model *open-weight* (SDXL, SD3-Medium, FLUX-schnell, DiT-XL). Biaya training = **\$0 / 0 jam**, fokus penuh pada inovasi algoritma & evaluasi!
2. **Jalur *PEFT / LoRA / Lightweight Control Adapter*:**
   - Melatih adapter super-ringan (< 10–30M parameter) di atas model *pretrained* untuk kontrol baru (misal: kontrol warna/tekstur spesifik, domain medis/batik/arsitektur, atau *personalization*).
3. **Jalur *Domain-Specific Generative Augmentation & Restoration*:**
   - Memakai Diffusion / Flow Matching untuk **sintesis data medis langka (*class-imbalanced medical imaging*)**, restorasi citra arsip/satelit/bawah air (*underwater/low-light*), atau *virtual try-on* ringan.
4. **Jalur *Evaluation, Bias, Safety & Forensics* (AI-Generated Image Detection):**
   - Deteksi gambar buatan DiT/FLUX (*deepfake / synthetic image forensics*) atau *watermarking* yang tahan kompresi/editing — sangat tinggi permintaannya di jurnal Q2/Q3 seperti *SPIC*, *SIViP*, *IET Image Processing*, dan *The Visual Computer*!

---

> **Lanjut baca:** [03_Bank_Ide_Riset_CV_dan_ImageGen_untuk_Q2_Q3.md](./03_Bank_Ide_Riset_CV_dan_ImageGen_untuk_Q2_Q3.md) untuk 10 ide konkret siap eksekusi!
