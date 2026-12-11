# 03 — Bank 10 Ide Riset Computer Vision & Image Generation untuk Jurnal Scopus Q2 & Q3

> **Tentang dokumen ini:** 10 ide riset konkret (**5 Computer Vision** + **5 Image Generation**), terpisah dari topik MTL, dirancang agar **bisa dikerjakan di 1 GPU (12–24 GB VRAM)**, berakar pada paper 2024–2026, dan selaras dengan selera reviewer **Jurnal Scopus Q2 & Q3**.

---

## BAGIAN A — 5 Ide Riset Computer Vision (Non-MTL)

### CV-1: `BoundarySAM2` — Adaptasi *Frequency-Guided LoRA* pada SAM 2 untuk Segmentasi Objek Tipis & Berbatas Kabur (Medis / Retakan / Camouflaged)
- **Gap:** SAM 2 sangat kuat pada objek umum bertepi jelas, tetapi sering kehilangan detail batas tipis (*polyp*, pembuluh darah retina, retakan jalan/beton, atau *camouflaged object*) karena *Hiera encoder* cenderung menghaluskan frekuensi tinggi.
- **Ide Metode:** Bekukan tulang punggung SAM 2, sisipkan **High-Frequency Wavelet/Sobel Adapter + LoRA** pada *image encoder* dan *mask decoder* untuk mempertajam prediksi batas tanpa merusak generalisasi *zero-shot*.
- **Dataset:** Kvasir-SEG / CVC-ClinicDB (polip medis), Crack500 (retakan infrastruktur), atau COD10K (*camouflaged objects*).
- **Metrik:** Dice, mIoU, Boundary F1-Score, HD95 (*Hausdorff Distance*).
- **Target Jurnal:** *IET Image Processing* (Q2), *Signal, Image and Video Processing* (Q2), *Journal of Imaging* (Q2).

### CV-2: `WaveMamba-Restore` — Restorasi Citra *All-in-One* Ringan Berbasis *Wavelet-Guided Vision Mamba* untuk Degradasi Majemuk (*Compound Adverse Weather*)
- **Gap:** Model restorasi berbasis Transformer (Restormer, PromptIR) boros memori di resolusi tinggi; model klasik hanya menangani 1 jenis degradasi. Di dunia nyata, hujan sering terjadi bersamaan dengan malam hari (*low-light*) dan *blur*.
- **Ide Metode:** Pisahkan citra ke sub-band frekuensi dengan *Haar Wavelet*, proses *low-frequency* (iluminasi/kabut) menggunakan **Vision Mamba Block** global berbiaya linear $\mathcal{O}(N)$, dan *high-frequency* (hujan/blur/detail tepi) menggunakan cabang konvolusi multi-skala ringan dengan *degradation-aware gating*.
- **Dataset:** Rain100L/H, SOTS (dehazing), LOL-v2 (low-light), GoPro (deblurring), plus kombinasi *compound degradation*.
- **Metrik:** PSNR, SSIM, LPIPS, NIQE, Params, GFLOPs, FPS.
- **Target Jurnal:** *Signal Processing: Image Communication* (Q2), *The Visual Computer* (Q2), *IJWMIP* (Q3).

### CV-3: `SafeTTA-Stream` — *Continual Test-Time Adaptation* Anti-Collapse pada Aliran Data *Batch Size* Kecil & Tidak Seimbang
- **Gap:** Metode TTA populer (Tent, CoTTA, SAR) sering mengalami *model collapse* ketika ukuran batch sangat kecil ($B=1$ hingga $4$, kondisi nyata kamera *real-time*) atau distribusi kelas yang masuk sementara timpang (*temporally correlated stream*).
- **Ide Metode:** Gunakan *Exponential Moving Average (EMA) Prototype Bank* + *Dynamic Entropy Margin Filtering* + *Anchor Weight Regularization* agar hanya sampel berkepercayaan stabil yang memperbarui *normalization statistics*.
- **Dataset:** CIFAR-10-C, CIFAR-100-C, ImageNet-C (subset), dan ACDC (*Autonomous Driving in Adverse Conditions*).
- **Metrik:** Mean Corruption Error (mCE), Accuracy lintas 15 jenis korupsi secara kontinu, serta stabilitas jangka panjang.
- **Target Jurnal:** *Pattern Analysis and Applications* (Q2), *Machine Vision and Applications* (Q2), *Pattern Recognition and Image Analysis* (Q3).

### CV-4: `FewView-EdgeGS` — Rekonstruksi 3D Gaussian Splatting dari Sedikit Sudut Pandang (*Sparse-View*) dengan Regularisasi Kedalaman & Geometri Ringan
- **Gap:** 3DGS standar butuh 50–200 foto untuk hasil tajam; jika hanya diberi 4–8 foto, 3DGS mengalami *overfitting* parah (*floater artifacts*) di sudut pandang baru.
- **Ide Metode:** Manfaatkan *monocular depth prior* dari foundation model (Depth Anything v2 / DINOv3-based depth) dengan *Scale-Invariant Depth Correlation Loss* + *Frequency-Progressive Gaussian Densification* (mulai dari frekuensi rendah agar struktur 3D terbentuk dulu sebelum detail tekstur).
- **Dataset:** LLFF, DTU, Mip-NeRF 360 (protokol 3-view / 6-view / 9-view).
- **Metrik:** PSNR, SSIM, LPIPS pada *novel views*, jumlah Gaussian, dan FPS rendering.
- **Target Jurnal:** *The Visual Computer* (Q2), *Machine Vision and Applications* (Q2), *The Imaging Science Journal* (Q3).

### CV-5: `DINOv3-FewShot-Defect` — Deteksi & Lokalisasi Anomali Industri / Cacat Produk Berbasis *Frozen DINOv3* Tanpa Pelatihan Ulang (*Training-Free / Few-Shot*)
- **Gap:** Di pabrik nyata, produk cacat sangat jarang dan jenis produk sering berganti. Melatih detektor baru tiap ganti produk tidak ekonomis.
- **Ide Metode:** Ekstrak fitur padat multi-layer dari **DINOv3** (*frozen*, 100% *training-free* atau *1-to-8 shot*), kombinasikan *multi-scale patch memory bank* dengan *Adaptive Mahalanobis / Cosine Distance Calibration* + *Spatial Smoothing* untuk lokalisasi cacat tingkat piksel.
- **Dataset:** MVTec AD, VisA (*Visual Anomaly Detection*).
- **Metrik:** Image-level AUROC, Pixel-level AUROC, PRO-score, Inference Latency (ms/image).
- **Target Jurnal:** *Machine Vision and Applications* (Q2), *IET Computer Vision* (Q2), *Journal of Electronic Imaging* (Q3).

---

## BAGIAN B — 5 Ide Riset Image Generation

### IG-1: `FreqGuide-Flow` — Pengendalian Kualitas Struktur vs. Tekstur Secara *Training-Free* pada Flow Matching / DiT Melalui *Time-Dependent Frequency Guidance*
- **Gap:** Terinspirasi oleh **FreqFlow (CVPR)** dan **CurveFlow (CVPR)**, model *pretrained* seperti SD3-Medium / FLUX-schnell sering menghasilkan artefak tekstur berlebihan atau komposisi meleset ketika *guidance scale* (CFG) dinaikkan.
- **Ide Metode:** Tanpa melatih ulang model (*100% training-free*!), terapkan dekomposisi frekuensi (*low-pass* vs *high-pass*) pada prediksi *velocity field* $v_\theta(x_t, t)$ selama ODE sampling: perkuat komponen *low-frequency* di awal timestep (mengunci komposisi & keselarasan prompt) dan kendalikan komponen *high-frequency* di akhir timestep (mengunci detail tajam tanpa *oversaturation*).
- **Dataset / Evaluasi:** DrawBench, PartiPrompts, MS-COCO 30K (subset 1K–5K).
- **Metrik:** FID, CLIPScore, PickScore / HPSv2, Aesthetic Score, plus perbandingan visual kualitatif.
- **Target Jurnal:** *Signal Processing: Image Communication* (Q2), *The Visual Computer* (Q2), *EURASIP JIVP* (Q2).

### IG-2: `ConsistEdit-TF` — Pengeditan Citra *Training-Free* Berbasis *Coupled Self-Attention Injection* pada Diffusion Transformer (DiT)
- **Gap:** Mayoritas metode *zero-shot image editing* (Prompt-to-Prompt, MasaCtrl) dirancang untuk U-Net (SD 1.5/SDXL) dan tidak bekerja optimal pada arsitektur *Joint/MM-DiT* (SD3 / FLUX) karena perbedaan struktur blok attention teks–visual.
- **Ide Metode:** Analisis lapisan MM-DiT mana yang dominan mengontrol **struktur/pose** vs **penampilan/gaya**, lalu usulkan jadwal *selective token & attention KV-injection* yang menjaga konsistensi latar belakang dan identitas objek saat mengedit teks.
- **Dataset / Evaluasi:** PIE-Bench (*Prompt-based Image Editing Benchmark*) atau MagicBrush.
- **Metrik:** Structure Distance (DINO-ViT), Background PSNR/LPIPS, CLIP Edit Alignment, Human/VLM Preference Score.
- **Target Jurnal:** *The Visual Computer* (Q2), *Signal, Image and Video Processing* (Q2), *The Imaging Science Journal* (Q3).

### IG-3: `FlowAug-Med` — Augmentasi Data Citra Medis Kelas Minoritas Menggunakan *Few-Step Fine-Tuned Flow Matching (LoRA)* dengan Filter Kualitas Semantik
- **Gap:** Dataset medis (tumor langka, retinopati stadium berat, lesi kulit minoritas) sangat tidak seimbang (*long-tailed*). Augmentasi GAN lama sering mengalami *mode collapse* dan menghasilkan artefak anatomis yang menyesatkan klasifier.
- **Ide Metode:** Fine-tune model *few-step diffusion/flow* (SDXL-Turbo / FLUX-schnell / SD3 + LoRA) pada kelas minoritas medis, lalu tambahkan **Semantic & FID-Distance Quality Filter** (berbasis fitur DINOv2/MedCLIP) untuk membuang sampel sintetis berhalusinasi sebelum melatih klasifier/segmenter downstream!
- **Dataset:** ISIC (kelas minoritas kanker kulit), APTOS/Messidor (retinopati diabetik), atau PathMNIST / DermaMNIST.
- **Metrik:** Kualitas generasi (FID, KID, Precision/Recall) + **peningkatan Macro-F1 / Balanced Accuracy** pada klasifier downstream.
- **Target Jurnal:** *Journal of Imaging* (MDPI, Q2), *IET Image Processing* (Q2), *SN Computer Science* (Q2/Q3).

### IG-4: `DiT-Forensics` — Deteksi Citra Buatan Model Generatif Terbaru (FLUX, SD3.5, DiT, Autoregressive) Melalui Jejak Spektral & Ketidakseragaman Rekonstruksi
- **Gap:** Detektor *AI-generated image* era 2022–2023 yang dilatih pada GAN / SD 1.5 gagal total saat diuji pada citra generasi **DiT / Flow Matching (FLUX, SD3.5)** dan model autoregresif baru karena spektrum artefaknya sangat berbeda!
- **Ide Metode:** Gabungkan fitur *frozen* Vision Foundation Model (DINOv3 / CLIP) dengan **Multi-Scale Spectral Residual Branch** (menganalisis jejak frekuensi tinggi dari VAE decoder & *patchify artifact* DiT), lalu uji ketahanannya terhadap kompresi JPEG, *resize*, dan *Gaussian blur*.
- **Dataset:** GenImage + tambahan subset generasi baru dari FLUX / SD3.5 / LlamaGen (mudah dibuat sendiri dalam 1 hari di 1 GPU!).
- **Metrik:** Cross-Generator Accuracy, Average Precision (AP), AUROC, dan Robustness under JPEG/Blur.
- **Target Jurnal:** *Signal Processing: Image Communication* (Q2), *Pattern Analysis and Applications* (Q2), *EURASIP JIVP* (Q2), *Journal of Electronic Imaging* (Q3).

### IG-5: `LightControl-LoRA` — Generasi Citra Terkontrol Berbobot Ringan (*Spatial + Style*) Berbasis *Rank-Adaptive LoRA* untuk Domain Budaya / Desain / Arsitektur
- **Gap:** ControlNet penuh menggandakan ukuran *encoder* (sangat berat di VRAM), padahal banyak aplikasi kreatif (desain motif lokal/batik, sketsa arsitektur ke foto, *virtual staging* interior) membutuhkan kontrol sketsa/layout sekaligus konsistensi gaya di perangkat ber-GPU menengah.
- **Ide Metode:** Gantikan ControlNet berat dengan *Lightweight Spatial Token Prefiller* + *Dual-Path Rank-Adaptive LoRA* (satu jalur mengontrol struktur tepi/sketsa, satu jalur mengontrol gaya visual), lengkap dengan *inference-time trade-off weight* antara kesetiaan sketsa dan kebebasan artistik.
- **Metrik:** Control Alignment (Edge SSIM / Depth RMSE), Style Similarity (DINO/CLIP), FID, VRAM & Parameter Efficiency.
- **Target Jurnal:** *The Visual Computer* (Q2), *Signal, Image and Video Processing* (Q2), *Pattern Recognition and Image Analysis* (Q3).

---

> **Lanjut baca:** [04_Referensi_Paper_dan_Jurnal_Q2_Q3_CV_ImageGen.md](./04_Referensi_Paper_dan_Jurnal_Q2_Q3_CV_ImageGen.md) untuk daftar lengkap referensi paper 2024–2026 & panduan jurnal target Q2/Q3 khusus CV & Image Generation!
