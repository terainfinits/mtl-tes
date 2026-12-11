# 04 — Referensi Paper Terbaru (2024–2026) & Jurnal Target Q2/Q3 untuk Computer Vision & Image Generation

> **Tentang dokumen ini:** Katalog terkurasi berisi **sumber referensi paper terbaru (2024–2026)** untuk bidang **Computer Vision** dan **Image Generation** (terpisah dari MTL), diikuti panduan **Jurnal Scopus Q2 dan Q3** terbaik untuk memublikasikan riset visual Anda.

---

## BAGIAN 1 — Referensi Paper Terbaru: Image Generation (2025–2026)

### A. Survei & Fondasi Flow Matching / DiT
| No | Judul Paper | Penulis / Venue / Tahun | Kontribusi Utama |
|---|---|---|---|
| 1 | **From Diffusion to Flow Matching: A Unified Survey and Dual-Branch Taxonomy for Image Generation** | Survey (**2025–2026**) | Membandingkan jalur Diffusion (SDE/DiT) vs Flow Matching (ODE/Rectified Flow) pada 4 metrik utama: fidelitas, kecepatan sampling, stabilitas latih, dan biaya komputasi. |
| 2 | **CurveFlow: Curvature-Guided Flow Matching for Image Generation** | **CVPR** (**2025/2026**) | Memperkenalkan lintasan non-linear dengan *curvature guidance* teregulasi untuk meningkatkan keselarasan semantik teks-gambar di atas *straight rectified flow*. |
| 3 | **FreqFlow: Frequency-Aware Flow Matching for High-Resolution Image Generation** | **CVPR** (**2025/2026**) | Arsitektur dua-cabang berbasis frekuensi (struktur global frekuensi rendah vs detail tepi frekuensi tinggi) dengan bobot adaptif waktu; mencapai FID 1.38 pada ImageNet. |
| 4 | **NAMI: Progressive & Cascaded Flow/DiT Architectures** | arXiv / **2025–2026** | Mendekomposisi generasi secara progresif di dimensi spasial, temporal, dan kedalaman layer untuk memangkas latensi sintesis 1024px. |

### B. Unified Multimodal Understanding & Generation
| No | Judul Paper | Penulis / Venue / Tahun | Kontribusi Utama |
|---|---|---|---|
| 5 | **Unified Multimodal Understanding and Generation Models: Advances, Challenges, and Opportunities** | Zhao et al. (arXiv Mei **2025**, Revisi Jan **2026**) | Survei komprehensif arsitektur multimodal terpadu (difusi, autoregresif, hibrida), tokenisasi, dan *cross-modal attention*. |
| 6 | **UNO: Steering Visual Generation in Unified Multimodal Models with Understanding Supervision** | Liu et al. (**NeurIPS**) | Memakai supervisi tugas pemahaman visual (captioning/regresi) sebagai sinyal gradien pasca-pelatihan untuk mengarahkan & meningkatkan kualitas generasi. |
| 7 | **UniMRG: Generation Enhances Understanding in Unified Multimodal Models via Multi-Representation Generation** | Su et al. (**ICML**) | Menunjukkan arah sebaliknya: generasi multi-representasi (piksel, *depth*, segmentasi) menekan halusinasi dan meningkatkan persepsi detail. |
| 8 | **Harmonizing Visual Representations for Unified Multimodal Understanding and Generation** | **ICCV** (**2025**) | Menyelaraskan konflik representasi antara encoder pemahaman semantik dan decoder rekonstruksi piksel. |

### C. Controllable & Personalized Image Generation
| No | Judul Paper | Penulis / Venue / Tahun | Kontribusi Utama |
|---|---|---|---|
| 9 | **ControlAR: Controllable Image Generation with Autoregressive Models** | **ICLR** (**2025**) | Membawa kontrol spasial eksplisit ke generator gambar autoregresif diskret (seperti LlamaGen) lewat teknik *prefilling control tokens*. |
| 10 | **Controllable Coupled Image Generation via Diffusion Models** | Yuan et al. (arXiv **2025**) | Kontrol *cross-attention* berbasis waktu untuk menghasilkan beberapa gambar dengan latar belakang identik namun objek fleksibel. |
| 11 | **BootComp: Controllable Human Image Generation with Personalized Multi-Garments** | **CVPR** (**2025/2026**) | Pipeline data sintetis + *dual-path denoising* untuk *multi-garment personalized try-on*. |

### D. Few-Step Diffusion & Fast Sampling
| No | Judul Paper | Penulis / Venue / Tahun | Kontribusi Utama |
|---|---|---|---|
| 12 | **Learning Few-Step Diffusion Models by Trajectory Distribution Matching** | Luo et al. (**ICCV**) | Menggabungkan pencocokan distribusi & lintasan (*trajectory*) untuk generasi teks-ke-gambar 1–4 langkah berkualitas tinggi. |
| 13 | **pi-Flow: Policy-Based Few-Step Generation via Imitation Distillation** | Chen et al. (**ICLR**) | Merumuskan ulang model flow pretrained melalui *imitation learning* untuk generasi ketat 4-langkah dengan keragaman tinggi. |
| 14 | **FewStepRL: Fine-tuning Few-step Diffusion Models with Reinforcement Learning** | arXiv (**2025/2026**) | Kerangka modular untuk mengoptimalkan model difusi/flow *few-step* secara langsung dengan objektif *reward* & RL. |
| 15 | **Few-Step Diffusion Language Models via Trajectory Self-Distillation** | Zhang et al. (**NeurIPS**) | *Trajectory-level self-distillation* untuk mengatasi error faktorisasi token pada model difusi paralel. |

---

## BAGIAN 2 — Referensi Paper Terbaru: Computer Vision (2024–2026)

| No | Topik & Paper / Framework Kunci | Tahun / Venue | Catatan Penggunaan dalam Riset |
|---|---|---|---|
| 1 | **DINOv3 (Self-Supervised Dense Visual Representation via Gram Anchoring)** | Meta AI / **2025–2026** | Tulang punggung *frozen/adapted* terbaik saat ini untuk *dense vision*, *anomaly detection*, citra satelit, dan medis. |
| 2 | **SAM 2: Segment Anything in Images and Videos** | Ravi et al. (Meta AI, **2024–2025**, arXiv) | Fondasi wajib untuk segmentasi gambar/video *promptable*, *Hiera encoder*, dan adaptasi domain medis/industri. |
| 3 | **3D Gaussian Splatting Surveys & Advances (Feature-3DGS, Surface-Oriented 2DGS/PGSR, Compact-3DGS)** | **IEEE TPAMI / CVPR / SIGGRAPH 2024–2026** | Acuan utama untuk rekonstruksi 3D *real-time*, *sparse-view*, kompresi, dan distilasi fitur 2D-ke-3D. |
| 4 | **Vision Mamba (Vim / VMamba) & State-Space Models for Vision** | **2024–2026** | Acuan arsitektur berbiaya linear $\mathcal{O}(N)$ pengganti/pendamping ViT untuk citra resolusi tinggi & *edge vision*. |
| 5 | **Test-Time Adaptation (TTA) & Continual TTA Surveys / Benchmarks** | **2024–2026** | Acuan adaptasi *zero-label* terhadap *domain shift* cuaca buruk, degradasi sensor, dan *out-of-distribution*. |
| 6 | **Multimodal Remote Sensing Fusion and Classification (1st Ed.)** | Elsevier (**Aug 2026**) | Buku referensi terbaru untuk *remote sensing*, fusi multi-sensor (*optical + SAR*), dan pemantauan bencana. |

---

## BAGIAN 3 — Daftar Jurnal Target Scopus Q2 & Q3 Khusus Computer Vision & Image Generation

Berdasarkan pemetaan **SCImago Journal Rank (SJR)** terbaru (2024–2025), berikut jurnal **Q2 dan Q3** yang paling pas untuk paper Computer Vision & Image Generation:

### A. Target Utama — Jurnal Scopus **Q2**
| No | Nama Jurnal | Penerbit | Kuartil Scimago (Kategori Utama) | Model Publikasi | Kecocokan CV & Image Generation |
|---|---|---|---|---|---|
| 1 | **The Visual Computer** | Springer | **Q2** (*CVPR*, *Computer Graphics & CAD*) | Hybrid (bisa gratis) | **Juara utama** untuk *Image Generation*, *Image Editing*, *3D Gaussian Splatting*, *All-in-One Restoration*, dan *Visual Computing*. |
| 2 | **Signal Processing: Image Communication** | Elsevier | **Q2** (*CVPR*, *Signal Processing*, *EEE*, *Software*) | Hybrid (bisa gratis) | Sangat kuat untuk *Image Restoration*, *Flow/Diffusion Guidance*, *AI-Generated Image Forensics*, dan *Visual Enhancement*. |
| 3 | **Machine Vision and Applications** | Springer | **Q2** (*CVPR*, *CS Applications*, *Software*) | Hybrid (bisa gratis) | Sangat pas untuk *Anomaly/Defect Detection (DINOv3)*, *TTA*, *3DGS praktis*, dan aplikasi CV industri/robotika. |
| 4 | **Signal, Image and Video Processing** | Springer | **Q2** (*CVPR*, *EEE*) | Hybrid (bisa gratis) | Ramah untuk *Image Restoration*, *SAM 2 Adaptation*, *Image Editing*, dan metode pemrosesan citra modern. |
| 5 | **Pattern Analysis and Applications** | Springer | **Q2** (*CVPR*, *Artificial Intelligence*) | Hybrid (bisa gratis) | Bagus untuk *Continual TTA*, *DiT/AI Forensics*, *Vision Mamba*, dan pengenalan pola visual. |
| 6 | **IET Image Processing** | Wiley / IET | **Q2** (*CVPR*, *Signal Processing*, *Software*) | Open Access (ber-APC) | Sangat aktif menerbitkan paper *Medical Segmentation (SAM 2)*, *Generative Augmentation*, dan *Restoration*. |
| 7 | **IET Computer Vision** | Wiley / IET | **Q2** (*CVPR*; Q3 *Software*) | Open Access (ber-APC) | Cocok untuk *Few-Shot Defect Detection*, *Object Detection*, *3D Vision*, dan *Domain Adaptation*. |
| 8 | **EURASIP Journal on Image and Video Processing** | Springer Nature | **Q2** (*Info. Systems*, *EEE*; Q3 *Signal Processing*) | Open Access (ber-APC) | Cocok untuk *Frequency-Guided Generation*, *Synthetic Image Detection*, dan *Video/Real-Time CV*. |
| 9 | **Journal of Imaging** | MDPI | **Q2** (*CVPR*, *Computer Graphics*, *Radiology*) | Open Access (ber-APC, review cepat) | Cocok untuk *Medical Image Generation/Augmentation*, *SAM 2 Medis*, dan analisis citra terapan. |
| 10 | **Journal of Visual Communication and Image Representation (JVCI)** | Elsevier | **Q2** di *CVPR* & *Signal Processing* (Best: **Q1** di *Media Tech.*) | Hybrid (bisa gratis) | Target Q1/Q2 bergengsi untuk *Image Generation*, *Editing*, dan *Visual Representation*! |

### B. Target Utama — Jurnal Scopus **Q3**
| No | Nama Jurnal | Penerbit | Kuartil Scimago (Kategori Relevan) | Model Publikasi | Kecocokan CV & Image Generation |
|---|---|---|---|---|---|
| 1 | **The Imaging Science Journal** | Taylor & Francis | **Q3** di *CVPR* (Q2 di *Media Tech.*) | Hybrid (bisa gratis) | Cocok untuk *Image Editing*, *3DGS*, *Restoration*, dan evaluasi kualitas citra generatif. |
| 2 | **Journal of Electronic Imaging (JEI)** | SPIE | **Q3** (*CS Applications*, *EEE*) | Hybrid / biaya halaman rendah | Cocok untuk *Industrial Defect Detection*, *Forensics*, dan *Lightweight/Edge CV*. |
| 3 | **Pattern Recognition and Image Analysis** | Pleiades / Springer | **Q3** (*CVPR*, *Computer Graphics*) | Hybrid (bisa gratis) | Cocok untuk *TTA*, *LoRA Controllable Generation*, dan segmentasi/klasifikasi citra terapan. |
| 4 | **International Journal of Wavelets, Multiresolution and Information Processing (IJWMIP)** | World Scientific | **Q3** (*Info. Systems*, *Signal Processing*) | Hybrid (bisa gratis) | Sangat pas jika metode Anda berbasis **Wavelet / Multiresolution** (misal `WaveMamba-Restore` atau *Frequency Guidance*)! |
| 5 | **SN Computer Science** | Springer Nature | **Q3** di *AI* & *CS Applications* (Best: **Q2**) | Hybrid (bisa gratis) | Ramah untuk *Generative Data Augmentation*, *Empirical Benchmarks*, dan aplikasi CV praktis. |

---

## BAGIAN 4 — Tips Khusus Lolos Review Paper CV & Image Generation di Q2/Q3

1. **Kualitas Visual (*Qualitative Figures*) adalah Kunci:** Di jurnal seperti *The Visual Computer*, *SPIC*, dan *SIViP*, **gambar perbandingan zoom-in** (tunjukkan panah merah pada area artefak metode lain vs hasil bersih metode Anda) sering menentukan 50% kesan pertama reviewer!
2. **Jangan hanya pakai FID/PSNR tunggal:**
   - Untuk *Image Generation*: kombinasikan minimal **3 jenis metrik** → Kualitas distribusi (**FID/KID**), Keselarasan teks (**CLIPScore**), dan Preferensi estetika manusia (**PickScore / HPSv2**).
   - Untuk *Image Restoration*: wajib sertakan **distorsi (PSNR, SSIM)** + **persepsi (LPIPS, NIQE)**.
3. **Sertakan *Failure Cases* (Kasus Gagal):** Menampilkan 1 panel kecil berisi 2 contoh di mana metode Anda gagal + analisis penyebabnya menunjukkan kematangan ilmiah dan sangat dihargai reviewer jurnal Q2/Q3!
