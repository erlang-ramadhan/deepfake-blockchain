import os
import csv
import glob
import time
import shutil
import hashlib
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageDraw, ImageFilter
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from web3 import Web3
import solcx

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# ==============================================================================
# KONFIGURASI EKSPERIMEN
# ==============================================================================
RPC_URL = "http://127.0.0.1:7545"  # Port standar Ganache UI
SOL_FILE = "MediaProvenance.sol"
DETECTOR_WEIGHTS = "efficientnet_b0_deepfake.pth"
DATASET_DIR = "dataset_uji_bab4"
WORK_DIR = "hasil_generasi_uji"
JPEG_QUALITIES = [90, 70, 50, 30]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FP_BACKBONE = "facenet"  # Ganti "efficientnet" atau "facenet" untuk A/B test

_rng = np.random.default_rng(seed=42)
FP_DIM = 512 if FP_BACKBONE == "facenet" else 1280
SIMHASH_PROJ = _rng.standard_normal((FP_DIM, 256)).astype(np.float32)

# Transformasi KHUSUS Lapis 2 (FaceNet butuh 160x160 & normalisasi [-1, 1])
if FP_BACKBONE == "facenet":
    preprocess_fp = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
else:
    preprocess_fp = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

# Transformasi KHUSUS Lapis 3 (Model .pth EfficientNet-B0 tetap 224x224 ImageNet)
preprocess_det = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])



# ==============================================================================
# FUNGSI UTILITAS CRYPTO, AI DUAL-BRANCH, & SIMULASI TAMPERING
# ==============================================================================
def list_images(folder: str):
    exts = ("*.jpg", "*.jpeg", "*.png")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def compute_sha256_bytes(filepath: str) -> bytes:
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).digest()


def hamming_similarity(bytes_a: bytes, bytes_b: bytes) -> float:
    xor_val = int.from_bytes(bytes_a, "big") ^ int.from_bytes(bytes_b, "big")
    diff_bits = bin(xor_val).count("1")
    return 1.0 - (diff_bits / 256.0)


def load_dual_branch_models():
    if not os.path.exists(DETECTOR_WEIGHTS):
        raise FileNotFoundError(
            f"File bobot '{DETECTOR_WEIGHTS}' tidak ditemukan. "
            "Letakkan file .pth hasil unduhan Colab di folder proyek ini."
        )

    # Cabang 1 (Lapis 2): EfficientNet-B0 Frozen ImageNet untuk identitas visual
    if FP_BACKBONE == "facenet":
        from facenet_pytorch import InceptionResnetV1
        fp_model = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
    else:
        fp_model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        fp_model.eval().to(DEVICE)


    # Cabang 2 (Lapis 3): EfficientNet-B0 Fine-Tuned untuk deteksi artefak deepfake
    det_model = models.efficientnet_b0(weights=None)
    det_model.classifier[1] = nn.Linear(det_model.classifier[1].in_features, 1)
    try:
        state_dict = torch.load(DETECTOR_WEIGHTS, map_location=DEVICE, weights_only=True)
    except TypeError:
        state_dict = torch.load(DETECTOR_WEIGHTS, map_location=DEVICE)
    det_model.load_state_dict(state_dict)
    det_model.eval().to(DEVICE)

    return fp_model, det_model


def extract_simhash_256(fp_model, filepath: str) -> bytes:
    img = Image.open(filepath).convert("RGB")
    tensor = preprocess_fp(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        if FP_BACKBONE == "facenet":
            feat = fp_model(tensor)
        else:
            feat = fp_model.avgpool(fp_model.features(tensor)).flatten(1)
    vec = feat.squeeze(0).cpu().numpy()
    proj = vec @ SIMHASH_PROJ
    bits = (proj >= 0.0).astype(np.uint8)
    return np.packbits(bits).tobytes()


def predict_deepfake_prob(det_model, filepath: str) -> float:
    img = Image.open(filepath).convert("RGB")
    tensor = preprocess_det(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logit = det_model(tensor)
    return float(torch.sigmoid(logit).squeeze().item())


def create_paired_tamper(base_path: str, donor_path: str, out_path: str):
    """
    Simulasi manipulasi wajah berpasangan pada wajah face-aligned (256x256):
    latar belakang, rambut, dan tepi gambar tetap dari foto asli terdaftar,
    sedangkan area inti wajah diganti dengan wajah sintetis donor.
    """
    base_pil = Image.open(base_path).convert("RGB")
    donor_pil = Image.open(donor_path).convert("RGB").resize(base_pil.size, Image.Resampling.LANCZOS)
    w, h = base_pil.size

    if HAS_CV2:
        try:
            base_bgr = cv2.cvtColor(np.array(base_pil), cv2.COLOR_RGB2BGR)
            donor_bgr = cv2.cvtColor(np.array(donor_pil), cv2.COLOR_RGB2BGR)

            mask = np.zeros((h, w), dtype=np.uint8)
            center = (w // 2, h // 2)
            axes = (int(w * 0.25), int(h * 0.30))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

            blended_bgr = cv2.seamlessClone(donor_bgr, base_bgr, mask, center, cv2.NORMAL_CLONE)
            blended_rgb = cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB)
            Image.fromarray(blended_rgb).save(out_path, format="PNG")
            return
        except Exception:
            pass  # Jatuh ke fallback Pillow jika seamlessClone gagal pada kasus tepi

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse([int(w * 0.24), int(h * 0.20), int(w * 0.76), int(h * 0.80)], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(4, w // 24)))
    Image.composite(donor_pil, base_pil, mask).save(out_path, format="PNG")


# ==============================================================================
# FUNGSI BLOCKCHAIN (DEPLOY, OFF-CHAIN INDEX, & VERIFIKASI O(1))
# ==============================================================================
def deploy_contracts(w3: Web3):
    solcx.install_solc("0.8.20", show_progress=False)
    solcx.set_solc_version("0.8.20")

    with open(SOL_FILE, "r", encoding="utf-8") as f:
        source = f.read()

    if not source.strip():
        raise ValueError(f"File '{SOL_FILE}' kosong. Pastikan sudah diisi dan di-save (Ctrl+S).")

    # evm_version="london" mencegah error 'invalid opcode' (PUSH0) pada Ganache UI
    compiled = solcx.compile_source(
        source,
        output_values=["abi", "bin"],
        evm_version="london",
    )

    def get_iface(name):
        for k, v in compiled.items():
            if k.endswith(f":{name}"):
                return v
        raise KeyError(f"Kontrak {name} tidak ditemukan di {SOL_FILE}")

    opt_iface = get_iface("MediaProvenanceOptimized")
    naive_iface = get_iface("MediaProvenanceNaive")

    tx_opt = w3.eth.contract(abi=opt_iface["abi"], bytecode=opt_iface["bin"]).constructor().transact()
    rcpt_opt = w3.eth.wait_for_transaction_receipt(tx_opt)
    opt_contract = w3.eth.contract(address=rcpt_opt["contractAddress"], abi=opt_iface["abi"])

    tx_naive = w3.eth.contract(abi=naive_iface["abi"], bytecode=naive_iface["bin"]).constructor().transact()
    rcpt_naive = w3.eth.wait_for_transaction_receipt(tx_naive)
    naive_contract = w3.eth.contract(address=rcpt_naive["contractAddress"], abi=naive_iface["abi"])

    return opt_contract, naive_contract, rcpt_opt["gasUsed"], rcpt_naive["gasUsed"]


def build_offchain_index(opt_contract):
    """Membangun indeks lokal dari log event MediaRegistered (kompatibel Web3.py v6 & v7)."""
    try:
        logs = opt_contract.events.MediaRegistered.get_logs(from_block=0)
    except TypeError:
        logs = opt_contract.events.MediaRegistered.get_logs(fromBlock=0)

    index = []
    for log in logs:
        args = log["args"]
        index.append((args["sha256Hash"], args["visualFingerprint"]))
    return index


def find_best_match_offchain(fp_query: bytes, offchain_index):
    best_sim = -1.0
    best_sha = None
    for ref_sha, ref_fp in offchain_index:
        sim = hamming_similarity(fp_query, ref_fp)
        if sim > best_sim:
            best_sim = sim
            best_sha = ref_sha
    return best_sim, best_sha


def verify_media_tiered(filepath: str, opt_contract, offchain_index, fp_model, det_model, tau: float):
    """Alur verifikasi berjenjang 3 lapis lengkap dengan pengukuran latensi (ms)."""
    t0 = time.perf_counter()
    sha_q = compute_sha256_bytes(filepath)

    # LAPIS 1: Cek integritas bit O(1) tanpa AI
    exists, _, _, _ = opt_contract.functions.verifyBySha256(sha_q).call()
    if exists:
        return "L1_ASLI_UTUH", 1.0, None, (time.perf_counter() - t0) * 1000.0

    # LAPIS 2: Ekstraksi SimHash 256-bit -> Cari Off-Chain -> Verifikasi Bukti O(1) On-Chain
    fp_q = extract_simhash_256(fp_model, filepath)
    best_sim, candidate_sha = find_best_match_offchain(fp_q, offchain_index)

    if best_sim >= tau and candidate_sha is not None:
        proof_exists, _, _, _ = opt_contract.functions.verifyBySha256(candidate_sha).call()
        if proof_exists:
            return "L2_ASLI_TERKOMPRESI", best_sim, None, (time.perf_counter() - t0) * 1000.0

    # LAPIS 3: Fallback Deteksi Artefak Deepfake
    fake_prob = predict_deepfake_prob(det_model, filepath)
    latency = (time.perf_counter() - t0) * 1000.0
    status = "L3_TERINDIKASI_DEEPFAKE" if fake_prob >= 0.5 else "L3_TAK_TERDAFTAR_REAL"
    return status, best_sim, fake_prob, latency


# ==============================================================================
# EKSEKUSI UTAMA EKSPERIMEN BAB 4
# ==============================================================================
def main():
    print(f"[INFO] Device aktif      : {DEVICE}")
    print(f"[INFO] Mode Paired Tamper: {'OpenCV Poisson Seamless Cloning' if HAS_CV2 else 'Pillow Fallback (pip install opencv-python untuk blending lebih mulus)'}")

    w3 = Web3(Web3.HTTPProvider(RPC_URL))
    assert w3.is_connected(), f"Gagal terhubung ke Ganache UI di {RPC_URL}. Pastikan Ganache menyala."
    w3.eth.default_account = w3.eth.accounts[0]

    # Muat daftar file dataset & saring duplikat SHA-256 identik
    real_reg_files = list_images(os.path.join(DATASET_DIR, "real_terdaftar"))
    real_unreg_files = list_images(os.path.join(DATASET_DIR, "real_tak_terdaftar"))
    fake_files = list_images(os.path.join(DATASET_DIR, "fake"))

    reg_hashes = {compute_sha256_bytes(p) for p in real_reg_files}
    real_unreg_files = [p for p in real_unreg_files if compute_sha256_bytes(p) not in reg_hashes]
    fake_files = [p for p in fake_files if compute_sha256_bytes(p) not in reg_hashes]

    assert len(real_reg_files) > 0 and len(real_unreg_files) > 0 and len(fake_files) > 0, (
        f"Pastikan folder '{DATASET_DIR}' langsung berisi subfolder "
        "real_terdaftar, real_tak_terdaftar, dan fake."
    )
    print(
        f"[INFO] Dataset siap      : Terdaftar: {len(real_reg_files)} | "
        f"Real Tak Terdaftar: {len(real_unreg_files)} | Fake: {len(fake_files)}"
    )

    # 1. Deploy Smart Contract & Muat Model Dual-Branch
    print("\n[TAHAP 1] Deploy Smart Contract (Optimized vs Naive) & Muat Dual-Branch AI...")
    opt_contract, naive_contract, gas_deploy_opt, gas_deploy_naive = deploy_contracts(w3)
    fp_model, det_model = load_dual_branch_models()

    # 2. Registrasi Gambar Asli ke Kedua Kontrak untuk Data Gas Cost
    print("[TAHAP 2] Mendaftarkan media asli on-chain & mengukur Gas Used...")
    gas_reg_opt_list, gas_reg_naive_list, reg_latencies = [], [], []

    for path in real_reg_files:
        t0 = time.perf_counter()
        sha_b = compute_sha256_bytes(path)
        fp_b = extract_simhash_256(fp_model, path)

        tx_opt = opt_contract.functions.registerMedia(sha_b, fp_b).transact()
        rcpt_opt = w3.eth.wait_for_transaction_receipt(tx_opt)
        reg_latencies.append((time.perf_counter() - t0) * 1000.0)
        gas_reg_opt_list.append(rcpt_opt["gasUsed"])

        tx_naive = naive_contract.functions.registerMediaNaive(sha_b.hex(), fp_b.hex()).transact()
        rcpt_naive = w3.eth.wait_for_transaction_receipt(tx_naive)
        gas_reg_naive_list.append(rcpt_naive["gasUsed"])

    # Bangun indeks off-chain dari log event
    offchain_index = build_offchain_index(opt_contract)
    print(f"          Indeks off-chain terbentuk: {len(offchain_index)} entri.")

    # 3. Bersihkan folder lama lalu bangkitkan sampel JPEG & Paired Tampering baru
    print("[TAHAP 3] Membangkitkan sampel kompresi JPEG (Q=90..30) & Paired Tampering...")
    if os.path.exists(WORK_DIR):
        shutil.rmtree(WORK_DIR)

    compressed_paths = {q: [] for q in JPEG_QUALITIES}
    tampered_paths = []

    for q in JPEG_QUALITIES:
        os.makedirs(os.path.join(WORK_DIR, f"jpeg_q{q}"), exist_ok=True)
    os.makedirs(os.path.join(WORK_DIR, "paired_tampered"), exist_ok=True)

    for idx, base_path in enumerate(real_reg_files):
        img = Image.open(base_path).convert("RGB")
        for q in JPEG_QUALITIES:
            out_q = os.path.join(WORK_DIR, f"jpeg_q{q}", f"img_{idx:03d}.jpg")
            img.save(out_q, format="JPEG", quality=q)
            compressed_paths[q].append(out_q)

        donor_path = fake_files[idx % len(fake_files)]
        out_t = os.path.join(WORK_DIR, "paired_tampered", f"tamper_{idx:03d}.png")
        create_paired_tamper(base_path, donor_path, out_t)
        tampered_paths.append(out_t)

    # 4. Kalibrasi Ambang Batas Tau Secara Empiris (EER pada Kurva ROC)
    print("[TAHAP 4] Mengkalibrasi ambang batas tau (Equal Error Rate)...")
    pos_sims, neg_sims = [], []
    raw_rows = []  # Untuk ekspor CSV grafik Bab 4

    for q in JPEG_QUALITIES:
        for p in compressed_paths[q]:
            sim, _ = find_best_match_offchain(extract_simhash_256(fp_model, p), offchain_index)
            pos_sims.append(sim)
            raw_rows.append([f"Kompresi_Q{q}", 1, sim])

    for p in tampered_paths:
        sim, _ = find_best_match_offchain(extract_simhash_256(fp_model, p), offchain_index)
        neg_sims.append(sim)
        raw_rows.append(["Paired_Tampered", 0, sim])

    for p in real_unreg_files:
        sim, _ = find_best_match_offchain(extract_simhash_256(fp_model, p), offchain_index)
        neg_sims.append(sim)
        raw_rows.append(["Real_Tak_Terdaftar", 0, sim])

    for p in fake_files:
        sim, _ = find_best_match_offchain(extract_simhash_256(fp_model, p), offchain_index)
        neg_sims.append(sim)
        raw_rows.append(["Fake_Dataset", 0, sim])

    y_l2_true = np.array([1] * len(pos_sims) + [0] * len(neg_sims))
    y_l2_score = np.array(pos_sims + neg_sims)
    fpr, tpr, thresholds = roc_curve(y_l2_true, y_l2_score)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    tau_optimal = float(thresholds[eer_idx])
    eer_val = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    auc_l2 = float(roc_auc_score(y_l2_true, y_l2_score))

    csv_name = f"hasil_skor_bab4_{FP_BACKBONE}.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Kategori", "Label_Genuine", "Hamming_Similarity"])
        writer.writerows(raw_rows)

    # 5. Evaluasi Penuh End-to-End Menggunakan Tau Optimal
    print(f"[TAHAP 5] Menjalankan evaluasi penuh end-to-end dengan tau optimal = {tau_optimal:.4f}...")

    # --- A. Uji File Asli Utuh (Lapis 1) ---
    l1_hits, l1_lats = 0, []
    for p in real_reg_files:
        st, _, _, lat = verify_media_tiered(p, opt_contract, offchain_index, fp_model, det_model, tau_optimal)
        l1_hits += int(st == "L1_ASLI_UTUH")
        l1_lats.append(lat)

    # --- B. Uji 1: Kompresi JPEG (Lapis 1 vs Lapis 2 vs AI Murni) ---
    uji1_summary = []
    l2_lats = []
    for q in JPEG_QUALITIES:
        l1_ok, l2_ok, ai_false_pos = 0, 0, 0
        sims_q = []
        for p in compressed_paths[q]:
            st, sim, _, lat = verify_media_tiered(p, opt_contract, offchain_index, fp_model, det_model, tau_optimal)
            sims_q.append(sim)
            if st == "L1_ASLI_UTUH":
                l1_ok += 1
            elif st == "L2_ASLI_TERKOMPRESI":
                l2_ok += 1
                l2_lats.append(lat)
            if predict_deepfake_prob(det_model, p) >= 0.5:
                ai_false_pos += 1
        n = len(compressed_paths[q])
        uji1_summary.append((q, np.mean(sims_q), l1_ok / n, l2_ok / n, ai_false_pos / n))

    # --- C. Uji 2: Paired Tampering ---
    tamper_rejected_l2, tamper_caught_l3, tamper_sims = 0, 0, []
    for p in tampered_paths:
        st, sim, _, _ = verify_media_tiered(p, opt_contract, offchain_index, fp_model, det_model, tau_optimal)
        tamper_sims.append(sim)
        if st != "L2_ASLI_TERKOMPRESI":
            tamper_rejected_l2 += 1
        if st == "L3_TERINDIKASI_DEEPFAKE":
            tamper_caught_l3 += 1

    # --- D. Uji 3: Media Asing (Real Tak Terdaftar & Fake) ---
    fmr_unreg, l3_lats = 0, []
    y_true_l3, y_prob_l3 = [], []

    for p in real_unreg_files:
        st, _, prob, lat = verify_media_tiered(p, opt_contract, offchain_index, fp_model, det_model, tau_optimal)
        if st in ("L1_ASLI_UTUH", "L2_ASLI_TERKOMPRESI"):
            fmr_unreg += 1
        else:
            l3_lats.append(lat)
        if prob is None:
            prob = predict_deepfake_prob(det_model, p)
        y_true_l3.append(0)
        y_prob_l3.append(prob)

    for p in fake_files:
        st, _, prob, lat = verify_media_tiered(p, opt_contract, offchain_index, fp_model, det_model, tau_optimal)
        if st in ("L1_ASLI_UTUH", "L2_ASLI_TERKOMPRESI"):
            fmr_unreg += 1
        else:
            l3_lats.append(lat)
        if prob is None:
            prob = predict_deepfake_prob(det_model, p)
        y_true_l3.append(1)
        y_prob_l3.append(prob)

    y_pred_l3 = [1 if p >= 0.5 else 0 for p in y_prob_l3]

    # ==========================================================================
    # CETAK RINGKASAN TABEL BAB 4
    # ==========================================================================
    print("\n" + "=" * 78)
    print("RINGKASAN HASIL EKSPERIMEN BAB 4 (DATASET 140K REAL & FAKE FACES)")
    print("=" * 78)

    print("\n[1] KALIBRASI AMBANG BATAS LAPIS 2 (SIMHASH 256-BIT)")
    print(f"    Tau Optimal (EER) : {tau_optimal:.4f} ({tau_optimal * 100:.2f}%)")
    print(f"    Equal Error Rate  : {eer_val * 100:.2f}%")
    print(f"    AUC-ROC Lapis 2   : {auc_l2:.4f}")

    print("\n[2] UJI 1: KETAHANAN KOMPRESI (SHA-256 vs LAPIS 2 vs AI MURNI)")
    print(f"    File Utuh Lolos Lapis 1 (SHA-256) : {l1_hits}/{len(real_reg_files)} ({l1_hits/len(real_reg_files)*100:.1f}%)")
    print("    ------------------------------------------------------------------------")
    print("    JPEG Q | Avg Hamming | Lapis 1 (SHA) | Lapis 2 (SimHash) | FP AI Murni")
    print("    ------------------------------------------------------------------------")
    for q, avg_s, r_l1, r_l2, fp_ai in uji1_summary:
        print(f"    Q={q:<4d} |   {avg_s*100:6.2f}%   |    {r_l1*100:6.2f}%    |      {r_l2*100:6.2f}%      |   {fp_ai*100:6.2f}%")

    print("\n[3] UJI 2: KEPEKAAN MANIPULASI BERPASANGAN (PAIRED TAMPERING)")
    print(f"    Rata-rata Hamming Similarity       : {np.mean(tamper_sims)*100:.2f}%")
    print(f"    Ditolak Lapis 2 (Tamper Rejection) : {tamper_rejected_l2}/{len(tampered_paths)} ({tamper_rejected_l2/len(tampered_paths)*100:.2f}%)")
    print(f"    Terdeteksi Deepfake di Lapis 3     : {tamper_caught_l3}/{len(tampered_paths)} ({tamper_caught_l3/len(tampered_paths)*100:.2f}%)")

    print("\n[4] UJI 3: SKRINING MEDIA TAK TERDAFTAR (REAL BARU + FAKE)")
    total_unreg = len(real_unreg_files) + len(fake_files)
    print(f"    False Match Rate Lapis 2 (FMR)     : {fmr_unreg}/{total_unreg} ({fmr_unreg/total_unreg*100:.2f}%)")
    print(f"    Accuracy Lapis 3                   : {accuracy_score(y_true_l3, y_pred_l3)*100:.2f}%")
    print(f"    Precision Lapis 3                  : {precision_score(y_true_l3, y_pred_l3)*100:.2f}%")
    print(f"    Recall Lapis 3                     : {recall_score(y_true_l3, y_pred_l3)*100:.2f}%")
    print(f"    F1-Score Lapis 3                   : {f1_score(y_true_l3, y_pred_l3)*100:.2f}%")
    print(f"    AUC-ROC Lapis 3                    : {roc_auc_score(y_true_l3, y_prob_l3):.4f}")

    avg_gas_opt = float(np.mean(gas_reg_opt_list))
    avg_gas_naive = float(np.mean(gas_reg_naive_list))
    gas_saving = (1.0 - avg_gas_opt / avg_gas_naive) * 100.0

    print("\n[5] UJI 4: EFISIENSI GAS ON-CHAIN & LATENSI VERIFIKASI")
    print(f"    Deploy Gas (Optimized vs Naive)    : {gas_deploy_opt:,} vs {gas_deploy_naive:,} gas")
    print(f"    Avg Register Gas (Optimized)       : {avg_gas_opt:,.0f} gas")
    print(f"    Avg Register Gas (Naive Baseline)  : {avg_gas_naive:,.0f} gas")
    print(f"    Penghematan Gas Registrasi         : {gas_saving:.2f}%")
    print(f"    Rata-rata Latensi Registrasi       : {np.mean(reg_latencies):.2f} ms")
    print(f"    Rata-rata Latensi Lapis 1 (Utuh)   : {np.mean(l1_lats):.2f} ms")
    print(f"    Rata-rata Latensi Lapis 2 (SimHash): {np.mean(l2_lats) if l2_lats else 0.0:.2f} ms")
    print(f"    Rata-rata Latensi Lapis 3 (AI)     : {np.mean(l3_lats) if l3_lats else 0.0:.2f} ms")
    print("\n[SELESAI] Data skor mentah disimpan ke 'hasil_skor_bab4.csv' untuk pembuatan grafik.")


if __name__ == "__main__":
    main()
