# Sistem Verifikasi Keaslian & Provenance Media Wajah Berbasis Hibrida Blockchain–AI (3-Lapis)

Repositori ini berisi implementasi prototipe dan kerangka evaluasi eksperimental untuk **Sistem Verifikasi Media Wajah Hibrida 3-Lapis** yang mengintegrasikan **Ethereum Smart Contract (On-Chain Provenance)**, **Sidik Jari Visual Biometrik (FaceNet + Charikar's SimHash 256-bit)**, dan **Detektor Forensik Deepfake (EfficientNet-B0 Fine-Tuned)**.

Sistem ini dirancang untuk menjawab dua kelemahan fundamental pada pendekatan verifikasi media tunggal:
1. **Hash kriptografi murni (SHA-256)** langsung gagal (`0%` kelolosan) begitu foto asli mengalami kompresi ulang JPEG saat dibagikan melalui media sosial atau aplikasi pesan instan.
2. **Detektor AI murni** rentan menghasilkan *false positive* yang sangat tinggi (hingga `71%` pada kompresi `JPEG Q=30–50`), sehingga sering salah menuduh foto asli terkompresi sebagai *deepfake*.

Dengan pendekatan *Decoupled Dual-Branch* dan *Tiered Verification*, sistem mampu memverifikasi keaslian foto terkompresi tanpa mengorbankan sensitivitas terhadap manipulasi wajah (*face-swap*), memangkas biaya *gas* penyimpanan *on-chain* hingga **76,42%**, sekaligus menyediakan *fallback* deteksi forensik AI untuk media yang belum pernah didaftarkan di *blockchain*.

---

## Daftar Isi
1. [Arsitektur Sistem Hibrida 3-Lapis](#1-arsitektur-sistem-hibrida-3-lapis)
2. [Pemisahan Komputasi On-Chain vs. Off-Chain](#2-pemisahan-komputasi-on-chain-vs-off-chain)
3. [Arsitektur Smart Contract (Optimized vs. Naive)](#3-arsitektur-smart-contract-optimized-vs-naive)
4. [Alur Kerja Sistem (End-to-End Workflow)](#4-alur-kerja-sistem-end-to-end-workflow)
5. [Struktur Proyek](#5-struktur-proyek)
6. [Panduan Instalasi & Cara Menggunakan](#6-panduan-instalasi--cara-menggunakan)
7. [Cara Memverifikasi Eksekusi di Ganache UI](#7-cara-memverifikasi-eksekusi-di-ganache-ui)
8. [Skenario Pengujian & Dataset](#8-skenario-pengujian--dataset)
9. [Skenario Output & Interpretasi Hasil](#9-skenario-output--interpretasi-hasil)
10. [Ringkasan Hasil Eksperimen & Ablation Study](#10-ringkasan-hasil-eksperimen--ablation-study)
11. [Batasan Sistem & Relevansi Implementasi Dunia Nyata](#11-batasan-sistem--relevansi-implementasi-dunia-nyata)

---

## 1. Arsitektur Sistem Hibrida 3-Lapis

Sistem menggunakan arsitektur **Decoupled Dual-Branch AI** (dua model AI terpisah dengan peran spesifik agar tidak terjadi *feature collapse*) yang digabungkan dengan lapisan registri *blockchain*:

| Lapisan | Komponen Utama | Spesifikasi Teknis | Peran & Tujuan |
| :--- | :--- | :--- | :--- |
| **Lapis 1 (Exact Integrity)** | Hash Kriptografi `SHA-256` + Smart Contract | `bytes32` (256-bit), pencarian *exact match* via `verifyBySha256()` | Memverifikasi file gambar yang 100% utuh secara instan tanpa menjalankan model AI (biaya verifikasi `0 gas`). |
| **Lapis 2 (Soft-Binding Provenance)** | **Cabang AI 1:** FaceNet *Frozen* (`InceptionResnetV1` VGGFace2) + **SimHash 256-bit** + *Off-Chain Index* | Input `160×160` (normalisasi `[-1, 1]`), *embedding* biometrik 512-dimensi $L_2$-normalized $\rightarrow$ proyeksi matriks Gaussian acak `(512 × 256, seed=42)` $\rightarrow$ `bytes32` | Mengenali foto asli terdaftar yang telah mengalami kompresi JPEG sekaligus menolak manipulasi penggantian wajah (*face-swap*). |
| **Lapis 3 (Forensic Fallback)** | **Cabang AI 2:** EfficientNet-B0 *Fine-Tuned* (`efficientnet_b0_deepfake.pth`) | Input `224×224` (normalisasi ImageNet), klasifikasi biner sigmoid (`fake_prob >= 0.5`) | Menilai media yang **tidak terdaftar** di *blockchain* untuk mendeteksi artefak sintesis *deepfake*. |

### Mengapa Lapis 2 Menggunakan FaceNet + SimHash 256-bit?
* **Spesialisasi Identitas Biometrik:** Model *pretrained* objek umum (seperti EfficientNet-B0 ImageNet) melihat seluruh area gambar (rambut, pakaian, latar belakang), sehingga mudah tertipu oleh *face-swap* yang mempertahankan latar belakang asli. FaceNet dilatih menggunakan *metric learning* pada jutaan citra wajah (VGGFace2) sehingga fokus ketat pada geometri identitas wajah.
* **Kesesuaian Matematis dengan Charikar's SimHash:** SimHash mengaproksimasi jarak sudut (*cosine similarity*) antar-vektor fitur berdimensi tinggi ke dalam representasi biner padat. Karena *embedding* FaceNet ter-normalisasi pada ruang sudut $L_2$, foto wajah yang sama meski dikompresi berat tetap jatuh di kuadran proyeksi yang sama, sedangkan wajah donor pada *tampering* terdorong menjauh.
* **Kompresi Ukuran Penyimpanan On-Chain:** Menyimpan vektor fitur mentah 512 dimensi (`float32`) membutuhkan `2.048 byte` (64 slot EVM). SimHash memadatkannya menjadi tepat **32 byte (`bytes32` = 1 slot EVM)** sehingga sangat hemat *gas*.

Kemiripan antara dua sidik jari SimHash dihitung menggunakan **Hamming Similarity**:

$$\text{Hamming Similarity}(h_1, h_2) = 1 - \frac{\text{HammingDistance}(h_1, h_2)}{256}$$

Sebuah gambar dinyatakan cocok di Lapis 2 jika $\text{Hamming Similarity} \ge \tau$ (dengan ambang batas terkalibrasi EER $\tau = 0{,}9219$ atau minimal **236 dari 256 bit** cocok).

---

## 2. Pemisahan Komputasi On-Chain vs. Off-Chain

Blockchain (EVM) tidak dirancang untuk menyimpan berkas media berukuran besar maupun mengeksekusi inferensi *deep learning*. Oleh karena itu, beban kerja dibagi secara tegas:

| Komponen / Proses | Lokasi Eksekusi | Alasan Rekayasa |
| :--- | :--- | :--- |
| Penyimpanan berkas gambar (`.jpg`/`.png`) | **Off-Chain** (Lokal / Server) | Menghindari biaya penyimpanan *on-chain* yang tidak realistis. |
| Hashing `SHA-256`, Ekstraksi FaceNet SimHash, Inferensi Detektor `.pth` | **Off-Chain** (Python / PyTorch) | Komputasi matriks *deep learning* berjalan cepat di CPU/GPU lokal tanpa biaya *gas*. |
| Pencarian kemiripan (*Off-Chain Index* dari log *event*) | **Off-Chain** (RAM Python) | Pencarian *Hamming Similarity* terhadap seluruh indeks berjalan dalam milidetik dan gratis (`0 gas`). |
| Pencatatan bukti permanen (`registerMedia`) | **On-Chain** (Smart Contract EVM) | Mengunci sidik jari `SHA-256`, `SimHash`, alamat `creator` (`msg.sender`), dan `timestamp` blok secara kriptografis agar anti-manipulasi (*immutable*). |
| Validasi akhir keabsahan arsip (`verifyBySha256`) | **On-Chain** (`view` / `eth_call`) | Memastikan kandidat yang ditemukan *Off-Chain Index* benar-benar tercatat sah di *blockchain* tanpa membayar *gas* (`0 gas`). |

---

## 3. Arsitektur Smart Contract (Optimized vs. Naive)

File `MediaProvenance.sol` mengimplementasikan dua kontrak untuk membuktikan dampak optimasi struktur data EVM terhadap efisiensi *gas*:

1. **`MediaProvenanceOptimized` (Kontrak Usulan):**
   * **Packed Storage (2 Slot EVM):** Menggunakan tipe data ukuran tetap (`bytes32` untuk `sha256Hash` dan `simHash`, serta pengemasan *struct* alamat `address creator` 20 byte + `uint96 timestamp` 12 byte dalam satu slot 32 byte).
   * **Event-Driven Indexing:** Tidak menyimpan *array* dinamis di *state storage* untuk iterasi *on-chain*. Sebagai gantinya, kontrak memancarkan `event MediaRegistered` yang murah secara *gas* agar dapat diindeks secara *off-chain* melalui RPC `eth_getLogs`.
   * **Rata-rata Biaya Registrasi:** `~70.447 gas` per media.
2. **`MediaProvenanceNaive` (Kontrak Baseline Pembanding):**
   * Menyimpan hash/metadata menggunakan tipe dinamis (`string`) dan/atau struktur penyimpanan tidak terkemas serta pencatatan array *on-chain*.
   * **Rata-rata Biaya Registrasi:** `~298.706 gas` per media.
   * **Efisiensi yang Dicapai:** Kontrak `Optimized` memangkas biaya registrasi sebesar **76,42%** dan biaya *deployment* dari `522.082 gas` menjadi `360.172 gas`.

---

## 4. Alur Kerja Sistem (End-to-End Workflow)

### Diagram Alur Registrasi & Verifikasi Berjenjang

```mermaid
flowchart TD
    %% FASE REGISTRASI
    subgraph REG [Fase A: Registrasi Media Asli]
        R1[Input Foto Asli] --> R2[Hitung SHA-256 - 32 byte]
        R1 --> R3[Cabang AI 1: FaceNet Frozen + SimHash - 32 byte]
        R2 --> R4[Kirim Transaksi registerMedia ke Smart Contract]
        R3 --> R4
        R4 --> R5[(Simpan On-Chain: Creator, Timestamp, SHA-256, SimHash)]
        R5 --> R6[Pancarkan Event MediaRegistered]
        R6 -.-> IDX[(Sinkronisasi Off-Chain Index via eth_getLogs)]
    end

    %% FASE VERIFIKASI
    subgraph VER [Fase B: Verifikasi Berjenjang 3-Lapis]
        V1[Input Foto Uji] --> V2[Lapis 1: Hitung SHA-256 & Cek verifyBySha256 On-Chain]
        V2 -->|Cocok 100%| O1([L1_ASLI_UTUH\nTerverifikasi Asli On-Chain])
        V2 -->|Tidak Cocok| V3[Lapis 2: Ekstrak SimHash 256-bit via FaceNet Frozen]
        V3 --> V4[Cari Kandidat Termirip di Off-Chain Index]
        IDX -.-> V4
        V4 --> V5{Hamming Similarity >= Tau?}
        V5 -->|Ya| V6[Validasi Ulang candidate_sha via verifyBySha256 On-Chain]
        V6 -->|Sah On-Chain| O2([L2_ASLI_TERKOMPRESI\nTerverifikasi Asli On-Chain])
        V5 -->|Tidak| V7[Lapis 3: Inferensi Cabang AI 2 EfficientNet-B0 Fine-Tuned]
        V7 --> V8{fake_prob >= 0.5?}
        V8 -->|Ya| O3([L3_TERINDIKASI_DEEPFAKE\nTak Terdaftar & Artefak Palsu])
        V8 -->|Tidak| O4([L3_TAK_TERDAFTAR_REAL\nBukan Deepfake, Tidak Terdaftar])
    end
```

### Penjelasan Langkah Demi Langkah

#### Fase A — Registrasi Media (Oleh Penerbit / Kreator Terverifikasi)
1. Sistem membaca berkas gambar asli secara *off-chain* dan menghitung **SHA-256** (`bytes32`).
2. Gambar diubah ukurannya ke `160×160`, dinormalisasi ke `[-1, 1]`, lalu dimasukkan ke **FaceNet *frozen*** untuk menghasilkan vektor fitur 512 dimensi.
3. Vektor fitur dikalikan dengan matriks proyeksi acak `SIMHASH_PROJ (512 × 256)` dan dibinerisasi (`>= 0.0`) menjadi sidik jari **SimHash 256-bit** (`bytes32`).
4. Python mengirim transaksi tulis `registerMedia(sha256, simHash)` ke kontrak `MediaProvenanceOptimized`.
5. Smart Contract mencatat sidik jari beserta `msg.sender` dan `block.timestamp` secara *on-chain* lalu memancarkan `event MediaRegistered`.
6. Klien Python mengambil log *event* (`eth_getLogs`) untuk membangun `offchain_index` di memori lokal.

#### Fase B — Verifikasi Media (Oleh Publik / Pemeriksa Fakta — Gratis `0 gas`)
1. **Lapis 1 (Cek Keutuhan Bit):** Sistem menghitung `SHA-256` gambar uji dan memanggil `verifyBySha256()` secara *read-only* (`eth_call`). Jika ditemukan, verifikasi langsung berhenti dengan status **`L1_ASLI_UTUH`** beserta metadata `creator` dan `timestamp`.
2. **Lapis 2 (Cek Sidik Jari Visual):** Jika gagal di Lapis 1 (misalnya karena kompresi media sosial), sistem mengekstrak SimHash 256-bit via FaceNet dan mencari skor *Hamming Similarity* tertinggi (`best_sim`) terhadap `offchain_index`. Jika `best_sim >= tau`, sistem mengonfirmasi keabsahan `candidate_sha` ke Smart Contract *on-chain* lalu mengembalikan status **`L2_ASLI_TERKOMPRESI`**.
3. **Lapis 3 (Skrining Forensik Deepfake):** Jika gagal di Lapis 1 dan Lapis 2 (`best_sim < tau`), artinya gambar tidak memiliki sertifikat asal-usul di *blockchain*. Gambar diubah ukurannya ke `224×224` (normalisasi ImageNet) dan diteruskan ke model `efficientnet_b0_deepfake.pth`:
   * Jika `fake_prob >= 0.5` $\rightarrow$ **`L3_TERINDIKASI_DEEPFAKE`**.
   * Jika `fake_prob < 0.5` $\rightarrow$ **`L3_TAK_TERDAFTAR_REAL`**.

---

## 5. Struktur Proyek

```text
deepfake-blockchain/
├── MediaProvenance.sol                # Smart Contract Solidity (Optimized & Naive)
├── uji_coba.py                        # Skrip utama deploy, registrasi, verifikasi, & benchmark Bab 4
├── efficientnet_b0_deepfake.pth       # Bobot model EfficientNet-B0 fine-tuned (Cabang AI 2 / Lapis 3)
├── dataset_uji/                       # Subset dataset 140k-real-and-fake-faces (256x256)
│   ├── real_terdaftar/                # 100 citra wajah asli yang didaftarkan ke blockchain
│   ├── real_tak_terdaftar/            # 100 citra wajah asli baru (tidak didaftarkan)
│   └── fake/                          # 100 citra wajah sintesis StyleGAN (tidak didaftarkan)
├── hasil_generasi_uji/                # Otomatis dibuat: citra kompresi JPEG (Q=90..30) & paired tampering
├── hasil_skor_bab4_facenet.csv        # Ekspor skor mentah eksperimen (Lapis 2 = FaceNet VGGFace2)
├── hasil_skor_bab4_efficientnet.csv   # Ekspor skor mentah baseline (Lapis 2 = EfficientNet-B0 ImageNet)
└── README.md                          # Dokumentasi sistem
```

---

## 6. Panduan Instalasi & Cara Menggunakan

### A. Prasyarat Perangkat Lunak
* **Python 3.10+** (disarankan menggunakan *virtual environment* `.venv` / `venv`).
* **Ganache UI** (EVM lokal) berjalan di konfigurasi *Quickstart* default:
  * RPC Server: `HTTP://127.0.0.1:7545`
  * Network ID: `5777`
  * Mining Status: `AUTOMINING`
  * Hardfork: `MERGE`
* Koneksi internet saat eksekusi pertama (untuk mengunduh bobot *pretrained* VGGFace2 `~107 MB` dan kompilator `solc` via `py-solc-x`).

### B. Instalasi Lingkungan Python

1. **Buat dan aktifkan *virtual environment* (Windows PowerShell):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Instal pustaka inti AI, Blockchain, dan Evaluasi:**
   ```powershell
   pip install torch torchvision pillow numpy scikit-learn opencv-python web3 py-solc-x requests tqdm
   ```

3. **Instal `facenet-pytorch` dengan flag `--no-deps`:**
   > **Penting:** `facenet-pytorch 2.6.0` mematok syarat versi lama (`torch < 2.3`, `numpy < 2.0`, `Pillow < 10.3`). Gunakan `--no-deps` agar versi PyTorch, NumPy, dan Pillow terbaru di `venv` tidak ikut di-*downgrade*. Peringatan konflik dependensi dari `pip` setelahnya dapat diabaikan selama `tqdm` dan `requests` sudah terpasang.
   ```powershell
   pip install facenet-pytorch --no-deps
   ```

### C. Konfigurasi Mode A/B Testing (`uji_coba.py`)

Di bagian atas `uji_coba.py`, tersedia parameter `FP_BACKBONE` untuk mengganti ekstraktor fitur Lapis 2 tanpa menyentuh Smart Contract maupun model Lapis 3:

```python
FP_BACKBONE = "facenet"  # Pilihan: "facenet" (Final / VGGFace2) atau "efficientnet" (Baseline / ImageNet)
```

| Nilai `FP_BACKBONE` | Dimensi Fitur (`FP_DIM`) | Transformasi Lapis 2 (`preprocess_fp`) | File Ekspor CSV |
| :--- | :--- | :--- | :--- |
| `"facenet"` *(Rekomendasi)* | `512` | Resize `160×160`, Normalisasi `[-1, 1]` | `hasil_skor_bab4_facenet.csv` |
| `"efficientnet"` *(Baseline)* | `1280` | Resize `224×224`, Normalisasi ImageNet | `hasil_skor_bab4_efficientnet.csv` |

*(Transformasi Lapis 3 `preprocess_det` selalu terkunci pada `224×224` normalisasi ImageNet agar performa `.pth` tetap konsisten.)*

### D. Menjalankan Eksperimen

1. Buka **Ganache UI** dan pilih **Quickstart** (atau klik tombol **Restart** jika ingin memulai penghitungan blok bersih dari `#0`).
2. Pastikan berkas `MediaProvenance.sol`, `efficientnet_b0_deepfake.pth`, dan folder dataset sudah berada di direktori yang sesuai dengan konfigurasi di `uji_coba.py`.
3. Jalankan skrip evaluasi:
   ```powershell
   python uji_coba.py
   ```
4. Skrip akan secara otomatis:
   * Mengompilasi dan men-*deploy* kontrak `Optimized` serta `Naive` ke Ganache.
   * Mendaftarkan 100 citra asli ke kedua kontrak sekaligus mencatat pemakaian *gas* dan latensi.
   * Membuat citra uji kompresi (`Q=90, 70, 50, 30`) dan 100 citra *paired tampering* (`cv2.seamlessClone`) di `hasil_generasi_uji/`.
   * Mengkalibrasi ambang batas $\tau$ optimal (EER) dan menjalankan Uji 1 hingga Uji 4.
   * Mencetak ringkasan metrik di terminal dan menyimpan data skor mentah ke `hasil_skor_bab4_<backbone>.csv`.

---

## 7. Cara Memverifikasi Eksekusi di Ganache UI

Setelah `uji_coba.py` selesai berjalan, seluruh jejak *on-chain* dapat diaudit langsung di Ganache UI:

| Tab Ganache UI | Hal yang Dapat Diverifikasi |
| :--- | :--- |
| **`ACCOUNTS`** | Akun indeks `0` (`creator`) mengalami pengurangan saldo ETH dan peningkatan `TX COUNT` sebanyak total transaksi tulis (2 *deploy* + 200 registrasi per eksekusi). Akun lain tetap `100.00 ETH` (`0 TX`). |
| **`BLOCKS`** | Setiap transaksi ditambang menjadi `1 TRANSACTION` per blok (`AUTOMINING`). Kolom `GAS USED` berselang-seling antara **`70.438–70.450 gas`** (`Optimized`) dan **`298.535 gas`** (`Naive`), dilengkapi cap waktu permanen pada kolom `MINED ON`. |
| **`TRANSACTIONS`** | Menampilkan 2 `CONTRACT CREATION` (alamat kontrak `Optimized` dan `Naive`) diikuti deretan `CONTRACT CALL` dengan `VALUE: 0` (tidak ada transfer ETH, murni pendaftaran data). Panggilan `verifyBySha256` tidak muncul di sini karena bersifat *read-only* (`0 gas`). |
| **`TX DATA` (Klik baris `CONTRACT CALL`)** | Pada kontrak `Optimized`, muatan heksadesimal berpanjang tepat **68 byte (136 karakter hex setelah `0x`)**: `4 byte` *Function Selector* `registerMedia` + `32 byte` argumen `SHA-256` + `32 byte` argumen `SimHash`. Perbedaan 12 gas (`70.438` vs `70.450`) terjadi secara alami di EVM apabila ada 1 byte bernilai `0x00` pada *calldata* (`4 gas` vs `16 gas` untuk byte non-nol). |
| **`LOGS`** | Menampilkan seluruh lalu lintas RPC Python $\leftrightarrow$ Ganache secara *real-time*, termasuk `eth_sendTransaction` (registrasi), `eth_call` (verifikasi baca gratis Lapis 1 & Lapis 2), dan `eth_getLogs` (sinkronisasi *Off-Chain Index*). |

---

## 8. Skenario Pengujian & Dataset

Eksperimen menggunakan subset dataset **`140k-real-and-fake-faces`** (resolusi `256×256`, wajah asli FFHQ vs. wajah sintesis StyleGAN) yang dibagi menjadi tiga partisi saling lepas: **100 citra asli terdaftar**, **100 citra asli tak terdaftar**, dan **100 citra palsu (StyleGAN)**.

Empat skenario pengujian dieksekusi secara otomatis:
1. **Uji 1 — Ketahanan Kompresi JPEG:** 100 citra terdaftar diuji dalam kondisi utuh, lalu dikompresi ulang pada kualitas `Q=90`, `Q=70`, `Q=50`, dan `Q=30`. Performa Lapis 1 (SHA-256), Lapis 2 (SimHash), dan tingkat *False Positive* Detektor AI Murni dibandingkan langsung.
2. **Uji 2 — Kepekaan Manipulasi Berpasangan (*Paired Tampering*):** 100 citra terdaftar dimanipulasi area wajah tengahnya menggunakan wajah donor berbeda melalui **OpenCV Poisson Seamless Cloning (`cv2.seamlessClone`)**, sementara rambut dan latar belakang asli dipertahankan utuh untuk menguji apakah Lapis 2 tertipu oleh latar belakang.
3. **Uji 3 — Skrining Media Tak Terdaftar:** 200 citra tak terdaftar (100 wajah asli baru + 100 wajah StyleGAN) diuji untuk mengukur *False Match Rate* (FMR) Lapis 2 dan metrik klasifikasi (Accuracy, Precision, Recall, F1-Score, AUC-ROC) Lapis 3.
4. **Uji 4 — Efisiensi Gas On-Chain & Latensi Verifikasi:** Membandingkan *gas* *deployment* dan registrasi antara kontrak `Optimized` vs. `Naive`, serta mengukur rata-rata latensi *end-to-end* (dalam milidetik) untuk registrasi dan tiap lapisan verifikasi.

---

## 9. Skenario Output & Interpretasi Hasil

### A. Empat Skenario Status Keluaran Sistem (`verify_media_tiered`)

Sistem secara eksplisit memisahkan antara **status pendaftaran asal-usul (*Provenance*)** dan **status forensik visual (*Deepfake*)** ke dalam 4 kelas keluaran:

| Status Keluaran | Hasil L1 & L2 (Blockchain) | Hasil L3 (AI `.pth`) | Makna & Interpretasi Operasional |
| :--- | :--- | :--- | :--- |
| **`L1_ASLI_UTUH`** | Terdaftar (`SHA-256` cocok 100%) | Tidak dijalankan | **Asli & Terverifikasi Utuh.** Berkas identik bit-per-bit dengan arsip *on-chain*; memiliki bukti sah alamat `creator` dan `timestamp`. |
| **`L2_ASLI_TERKOMPRESI`** | Terdaftar (`SimHash >= tau` & valid *on-chain*) | Tidak dijalankan | **Asli & Terverifikasi (Terkompresi).** Berkas telah mengalami kompresi ulang, namun identitas visual wajahnya terbukti sah cocok dengan arsip *on-chain*. |
| **`L3_TAK_TERDAFTAR_REAL`** | **Tidak Terdaftar** (Gagal L1 & L2) | `fake_prob < 0.5` | **Bukan Deepfake, tetapi Tidak Terdaftar (*Unverified*).** Tidak ditemukan artefak sintesis AI, namun **tidak memiliki jaminan asal-usul *on-chain***. |
| **`L3_TERINDIKASI_DEEPFAKE`** | **Tidak Terdaftar** / Ditolak L2 | `fake_prob >= 0.5` | **Terindikasi Deepfake.** Tidak memiliki bukti asal-usul terdaftar dan terdeteksi mengandung jejak manipulasi/sintesis AI. |

#### Catatan Diagnostik pada Status `L3_TAK_TERDAFTAR_REAL` (Analisis Zona Abu-Abu)
Apabila suatu foto terdaftar mengalami *face-swap* halus lalu ditolak oleh Lapis 2, namun ternyata tidak terdeteksi sebagai StyleGAN oleh Lapis 3 (`fake_prob < 0.5`), sistem akan mengeluarkannya sebagai `L3_TAK_TERDAFTAR_REAL` (tidak pernah mendapat sertifikat asli `L1`/`L2`). Untuk membedakan apakah foto tersebut benar-benar foto orang asing yang belum terdaftar atau foto terdaftar yang dimanipulasi, pemeriksa dapat meninjau nilai **`best_sim`** yang turut dikembalikan oleh fungsi verifikasi:
* **Foto asing tak terdaftar:** nilai `best_sim` umumnya sangat rendah (~50%–65%) tanpa kemiripan parsial yang menonjol.
* **Foto terdaftar yang dimanipulasi / dikompresi ekstrem:** nilai `best_sim` cenderung berada di zona abu-abu tepat di bawah ambang batas $\tau$, sehingga kandidat arsip `candidate_sha` dapat diaudit secara manual.

### B. Keluaran File CSV (`hasil_skor_bab4_<backbone>.csv`)
Skrip mengekspor seluruh skor mentah per sampel uji (kategori uji, skor *Hamming Similarity*, probabilitas *deepfake* Lapis 3, dan status keputusan akhir) ke berkas CSV agar dapat langsung diolah untuk plot kurva ROC, distribusi histogram skor SimHash, dan *ablation study* pada laporan penelitian.

---

## 10. Ringkasan Hasil Eksperimen & Ablation Study

### A. Perbandingan Performa Lapis 2: EfficientNet-B0 (ImageNet) vs. FaceNet (VGGFace2)

| Metrik Evaluasi | Baseline: EfficientNet-B0 (ImageNet) | Final: FaceNet (VGGFace2) | Dampak Perubahan |
| :--- | :---: | :---: | :--- |
| **Ambang Batas Optimal ($\tau$ EER)** | `85,55%` | **`92,19%`** | Lebih ketat (minimal 236/256 bit cocok) |
| **Equal Error Rate (EER) Lapis 2** *(↓ lebih baik)* | `20,46%` | **`0,00%`** | Pemisahan distribusi sempurna tanpa *overlap* |
| **AUC-ROC Lapis 2** *(↑ lebih baik)* | `0,8999` | **`1,0000`** | Naik `+0,1001` |
| **Kelolosan Kompresi `JPEG Q=30`** *(↑ lebih baik)* | `45,00%` (Avg `84,82%`) | **`100,00%`** (Avg `96,83%`) | Naik `+55,00%` |
| **Tamper Rejection Rate (Uji 2)** *(↑ lebih baik)* | `39,00%` (Avg `85,87%`) | **`100,00%`** (Avg `67,69%`) | Naik `+61,00%` (margin pemisah `~29%`) |
| **False Match Rate / FMR (Uji 3)** *(↓ lebih baik)* | `0,50%` (1/200) | **`0,00%`** (0/200) | Tidak ada kecocokan palsu |
| **Rata-rata Gas Registrasi (`Optimized`)** | `70.447 gas` | **`70.447 gas`** | Identik (Smart Contract tidak berubah) |
| **Rata-rata Latensi Lapis 2 (CPU)** | `64,48 ms` | **`97,57 ms`** | *Trade-off* `+33,09 ms` untuk lonjakan akurasi drastis |

### B. Rincian Lengkap Hasil Konfigurasi Final (FaceNet VGGFace2 + EfficientNet-B0 Fine-Tuned)

#### 1. Uji 1 — Ketahanan Kompresi JPEG (100 Citra Terdaftar)
* **File Utuh Lolos Lapis 1 (SHA-256):** `100/100 (100,0%)`

| Level Kompresi | Avg Hamming Similarity | Lolos Lapis 1 (SHA-256) | Lolos Lapis 2 (SimHash) | False Positive AI Murni (Lapis 3) |
| :--- | :---: | :---: | :---: | :---: |
| **`JPEG Q=90`** | `99,39%` | `0,00%` | **`100,00%`** | `14,00%` |
| **`JPEG Q=70`** | `98,57%` | `0,00%` | **`100,00%`** | `61,00%` |
| **`JPEG Q=50`** | `97,86%` | `0,00%` | **`100,00%`** | `71,00%` |
| **`JPEG Q=30`** | `96,83%` | `0,00%` | **`100,00%`** | `71,00%` |

> **Analisis:** Lapis 2 berbasis FaceNet menyelamatkan **100%** foto asli di seluruh tingkat kompresi (termasuk `Q=30` yang ekstrem), mencegah kegagalan total SHA-256 sekaligus mencegah **61%–71%** kesalahan tuduhan *deepfake* oleh detektor AI murni.

#### 2. Uji 2 — Kepekaan Manipulasi Berpasangan (`cv2.seamlessClone`)
* **Rata-rata Hamming Similarity:** `67,69%` (anjlok jauh di bawah $\tau = 92{,}19\%$).
* **Ditolak Lapis 2 (*Tamper Rejection Rate*):** **`100/100 (100,00%)`**.
* **Terdeteksi Deepfake di Lapis 3:** `8/100 (8,00%)`.

> **Analisis:** Angka `8%` pada Lapis 3 secara jujur menunjukkan keterbatasan generalisasi detektor yang dilatih pada sintesis wajah utuh (StyleGAN) terhadap *localized Poisson face-swap*. Temuan ini justru menegaskan peran krusial Lapis 2 (*Blockchain Provenance*): karena **100%** foto manipulasi ditolak di Lapis 2, tidak ada satu pun foto editan yang berhasil lolos menyandang status terverifikasi asli.

#### 3. Uji 3 — Skrining Media Tak Terdaftar (100 Real Baru + 100 StyleGAN Fake)
* **False Match Rate (FMR) Lapis 2:** `0/200 (0,00%)`
* **Accuracy Lapis 3:** `99,00%` | **Precision:** `98,04%` | **Recall:** `100,00%` | **F1-Score:** `99,01%` | **AUC-ROC:** `0,9994`

#### 4. Uji 4 — Efisiensi Gas On-Chain & Latensi (CPU)
* **Deploy Gas (`Optimized` vs. `Naive`):** `360.172 gas` vs. `522.082 gas`
* **Rata-rata Register Gas (`Optimized` vs. `Naive`):** `70.447 gas` vs. `298.706 gas` (**Penghematan `76,42%`**)
* **Rata-rata Latensi Registrasi:** `131,89 ms`
* **Rata-rata Latensi Lapis 1 (Utuh):** `15,09 ms`
* **Rata-rata Latensi Lapis 2 (SimHash):** `97,57 ms`
* **Rata-rata Latensi Lapis 3 (AI):** `*(isi sesuai baris terakhir output terminal lokal)*`

---

## 11. Batasan Sistem & Relevansi Implementasi Dunia Nyata

1. **Cakupan Khusus Citra Wajah:** Penggunaan FaceNet VGGFace2 menjadikan sistem sangat akurat untuk forensik citra wajah (*aligned portrait/facial deepfake*), namun tidak dirancang untuk citra non-wajah (dokumen, pemandangan, objek umum) yang memerlukan *backbone* visual umum (seperti CLIP atau DINOv2).
2. **Kondisi Dunia Nyata Ekstrem:** Hasil `EER = 0,00%` dicapai pada citra wajah terpusat (`256×256` FFHQ) dengan manipulasi identitas penuh. Pada kondisi *cropping* berat, oklusi ekstrem (masker/kacamata tebal), atau editan mikro lokal (perubahan kecil pada satu atribut wajah), *margin* skor SimHash dapat menyempit sehingga pra-pemrosesan *face alignment* (MTCNN/RetinaFace) disarankan untuk tahap produksi.
3. **Masalah *Garbage In, Garbage Out*:** Blockchain menjamin integritas dan waktu pendaftaran sejak sidik jari dicatat, tetapi tidak dapat memvalidasi keaslian fisik saat pemotretan pertama. Dalam penerapan nyata, sistem perlu dipasangkan dengan verifikasi identitas alamat `creator` (daftar dompet resmi milik redaksi berita, kamera berstandar C2PA, atau instansi tepercaya).
4. **Migrasi dari Ganache ke Produksi:** Ganache digunakan semata sebagai simulator EVM deterministik untuk pengukuran *gas* tanpa biaya. Untuk implementasi produksi, kode `MediaProvenanceOptimized` yang sama dapat langsung di-*deploy* ke jaringan **Ethereum Layer-2** berbiaya mikro (seperti **Polygon PoS**, **Base**, atau **Arbitrum**—serupa dengan pola *Fox Verify* dan *Numbers Protocol*) atau ke **Consortium Blockchain (Hyperledger Besu)** tanpa biaya mata uang kripto.
