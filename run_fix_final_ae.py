"""
Sinkronisasi Final Butir A, B, C, D, dan E1–E5 pada Naskah Word:
`experiments_revisi/Revisi_Jurnal_SISTEMASI_Layout_Rapi.docx`

Butir yang diselesaikan secara menyeluruh & konsisten dari satu eksperimen terpadu:
- A: Penyeragaman metrik Soft Voting P2, SVM Tuned, RF Tuned, SVM + class_weight,
     serta McNemar & TOST di Abstrak, Abstract, Tabel 4, Keterangan Tabel 4,
     Tabel 5, Sub-bab 4.2, dan Kesimpulan (Acc 79,17%, Sen 92,56%, Spe 56,84%,
     F1 84,74%, MCC 0,546 [0,5455], ROC-AUC 0,8620; TOST 90% CI [-1,37%, +1,05%],
     95% CI [-1,60%, +1,28%], p_TOST = 0,0063).
- B: Penegasan pada Catatan Tabel 2 bahwa 2.704 / 959 / 545 berasal langsung dari
     audit manifest `appendix_35_dataset_partition_manifest.csv` (`p1_split_seed42`).
- C: Penyelarasan Tabel 6 (11 konfigurasi representatif) dengan Lampiran A (27
     konfigurasi dari `c05_ablation_27_leakage_free.csv`) dan pembaharuan narasi
     ablasi di Abstrak, Abstract, Sub-bab 4.3, dan Kesimpulan.
- D: Penyisipan langsung grafik Spesifisitas pada Recall Tetap & Frozen Threshold
     (`fig_c06_specificity_at_fixed_recall.png`) sebagai Gambar 7 setelah Gambar 6
     (Kurva ROC & PR), dan menggeser PFI menjadi Gambar 8 (urutan lurus Gambar 1..8).
- E1: Pelengkapan 95% CI (Patient-Cluster Bootstrap 1.000x dari `c07`) pada Tabel 4
      dan Keterangan Tabel 4 untuk Akurasi, Spesifisitas, Sensitivitas, F1, MCC, AUC.
- E2: Koreksi ROC-AUC baris Threshold Tuning pada Tabel 4 dari 0,8190 -> 0,7897
      (invarian terhadap ambang batas) + penjelasan mekanistik AUC SVM 0,7897 di 4.2.
- E3: Spesifikasi CPU Apple M4 (16 GB RAM, macOS arm64, Python 3.14) serta rata-rata
      dan SD latensi end-to-end (200 pengulangan `c10_latency_200_repeats.csv`).
- E4: Pelunakan klaim domain shift di Abstrak, Abstract, 4.1, dan Kesimpulan agar
      proporsional (indikasi kuat pergeseran distribusi/karakteristik akuisisi).
- E5: Penambahan rumus kuantisasi Ng eksplisit pada Sub-bab 3.2.
"""

import os
import copy
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
import xml.etree.ElementTree as ET

BASE_DIR = '/Users/dicky/Desktop/pneumonia'
OUT_DIR = os.path.join(BASE_DIR, 'experiments_revisi')
DOCX_PATH = os.path.join(OUT_DIR, 'Revisi_Jurnal_SISTEMASI_Layout_Rapi.docx')

W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
WP_NS = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
A_NS = 'http://schemas.openxmlformats.org/drawingml/2006/main'
PIC_NS = 'http://schemas.openxmlformats.org/drawingml/2006/picture'
R_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def set_cell_text(tc, new_text):
    p = tc.find(f'{{{W_NS}}}p')
    if p is None:
        return
    ts = p.findall(f'.//{{{W_NS}}}t')
    if ts:
        ts[0].text = str(new_text)
        for extra in ts[1:]:
            extra.text = ''
    else:
        r = ET.SubElement(p, f'{{{W_NS}}}r')
        t = ET.SubElement(r, f'{{{W_NS}}}t')
        t.text = str(new_text)


def set_para_text(p, new_text):
    ts = p.findall(f'.//{{{W_NS}}}t')
    if ts:
        ts[0].text = str(new_text)
        for extra in ts[1:]:
            extra.text = ''


def fmt_id(val, dec=2):
    return f"{val:.{dec}f}".replace('.', ',')


def main():
    ns_map = {
        'mc': 'http://schemas.openxmlformats.org/markup-compatibility/2006',
        'o': 'urn:schemas-microsoft-com:office:office',
        'r': R_NS,
        'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
        'v': 'urn:schemas-microsoft-com:vml',
        'wp': WP_NS,
        'w10': 'urn:schemas-microsoft-com:office:word',
        'w': W_NS,
        'wne': 'http://schemas.microsoft.com/office/word/2006/wordml',
        'sl': 'http://schemas.openxmlformats.org/schemaLibrary/2006/main',
        'a': A_NS,
        'pic': PIC_NS,
        'w14': 'http://schemas.microsoft.com/office/word/2010/wordml',
        'w15': 'http://schemas.microsoft.com/office/word/2012/wordml',
        'w16': 'http://schemas.microsoft.com/office/word/2018/wordml',
        'w16cex': 'http://schemas.microsoft.com/office/word/2018/wordml/cex',
        'w16cid': 'http://schemas.microsoft.com/office/word/2016/wordml/cid',
        'wps': 'http://schemas.microsoft.com/office/word/2010/wordprocessingShape',
        'wpg': 'http://schemas.microsoft.com/office/word/2010/wordprocessingGroup',
    }
    for k, v in ns_map.items():
        ET.register_namespace(k, v)

    df_e9 = pd.read_csv(os.path.join(OUT_DIR, 'e9_models_calibration_metrics.csv'))
    df_e9_t = df_e9[df_e9['Split'] == 'Test_Official_P2 (N=624)'].set_index('Model')
    df_c07 = pd.read_csv(os.path.join(OUT_DIR, 'c07_bootstrap_ci_mcc_specificity.csv'))
    df_c07_pat = df_c07[df_c07['Bootstrap_Scheme'] == 'Patient_Cluster_1000x'].set_index('Model')
    df_c05 = pd.read_csv(os.path.join(OUT_DIR, 'c05_ablation_27_leakage_free.csv'))

    spe_img_path = os.path.join(OUT_DIR, 'fig_c06_specificity_at_fixed_recall.png')
    im_w, im_h = Image.open(spe_img_path).size
    target_cx = 5943600
    target_cy = int(round(target_cx * im_h / im_w))

    with zipfile.ZipFile(DOCX_PATH, 'r') as zin:
        items = {it.filename: zin.read(it.filename) for it in zin.infolist()}
        infolist = zin.infolist()

    doc_root = ET.fromstring(items['word/document.xml'])
    rels_root = ET.fromstring(items['word/_rels/document.xml.rels'])
    ct_root = ET.fromstring(items['[Content_Types].xml'])
    body = doc_root.find(f'{{{W_NS}}}body')
    tbls = doc_root.findall(f'.//{{{W_NS}}}tbl')

    # ==================================================================
    # 1. ITEM A & E1 & E2: Update Tabel 4 (tbls[15]) with exact unified values + Patient-Cluster 95% CI
    # ==================================================================
    tbl4 = tbls[15]
    t4_rows = tbl4.findall(f'{{{W_NS}}}tr')
    # Map Tabel 4 row indices to c07/e9 model names
    t4_map = {
        2: ('SVM Default [15] (Linear, C=1)', None, None, '77,72', '77,83', '90,00', '57,26', '77,46', '83,47', '73,63', '74,66', '0,511', '0,8346'),
        3: ('SVM Tuned (RBF, C=100)', '92,44', '91,98 ± 0,47', '79,33', '79,06', '91,03', '59,83', '80,00', '84,62', '75,43', '76,54', '0,548', '0,7897'),
        4: ('RF Default [15] (n=100)', None, None, '75,96', '75,21', '91,79', '49,57', '78,38', '82,68', '70,68', '71,71', '0,471', '0,8687'),
        5: ('Random Forest Tuned (n=300)', '92,43', '91,60 ± 0,57', '77,24', '76,38', '92,05', '52,56', '79,87', '83,49', '72,31', '73,45', '0,501', '0,8664'),
        6: ('KNN Default [15] (k=65)', None, None, '79,97', '80,74', '89,23', '64,53', '78,24', '84,77', '76,88', '77,75', '0,563', '0,8573'),
        7: ('KNN Tuned (k=11)', '91,53', '91,30 ± 0,42', '78,21', '78,35', '90,00', '58,55', '77,84', '83,77', '74,27', '75,30', '0,522', '0,8451'),
        8: ('Soft Voting (3 Model: SVM+RF+KNN)', '92,13', '92,08 ± 0,28', '79,17', '78,14', '92,56', '56,84', '82,10', '84,74', '74,70', '75,96', '0,546', '0,8620'),
        11: ("SVM Tuned (class_weight='balanced')", '-', '-', '79,33', '81,15', '87,18', '66,24', '75,61', '84,05', '76,71', '77,33', '0,551', '0,8213'),
    }

    # Update row 3, 5, 7, 8, 11, and 12 (Threshold Tuning T*=0.6119 with invariant ROC-AUC=0,7897)
    for r_i, tup in t4_map.items():
        c07_name, f1_val, f1_cv, acc, ppv, sen, spe, npv, f1_u, bal, mac, mcc, auc = tup
        tcs = t4_rows[r_i].findall(f'{{{W_NS}}}tc')
        if r_i in (3, 5, 7, 8):
            set_cell_text(tcs[1], f1_val)
            set_cell_text(tcs[2], f1_cv)
        set_cell_text(tcs[3], acc)
        set_cell_text(tcs[4], ppv)
        set_cell_text(tcs[5], sen)
        set_cell_text(tcs[6], spe)
        set_cell_text(tcs[7], npv)
        # Attach Patient-Cluster Bootstrap 95% CI from c07 to F1 Uji column
        ci_f1 = df_c07_pat.loc[c07_name, 'F1_95%_CI'].replace('.', ',').replace(', ', '–')
        set_cell_text(tcs[8], f"{f1_u} {ci_f1}")
        set_cell_text(tcs[9], bal)
        set_cell_text(tcs[10], mac)
        set_cell_text(tcs[11], mcc)
        set_cell_text(tcs[12], auc)

    # Row 12: SVM Tuned + Threshold Tuning (T*=0.6119 -> exact same ROC-AUC = 0,7897)
    tcs12 = t4_rows[12].findall(f'{{{W_NS}}}tc')
    set_cell_text(tcs12[0], 'SVM Tuned + Threshold (T*=0,612)')
    set_cell_text(tcs12[1], '92,15')
    set_cell_text(tcs12[2], '-')
    set_cell_text(tcs12[3], '79,01')
    set_cell_text(tcs12[4], '78,59')
    set_cell_text(tcs12[5], '91,28')
    set_cell_text(tcs12[6], '58,55')
    set_cell_text(tcs12[7], '80,12')
    set_cell_text(tcs12[8], '84,46')
    set_cell_text(tcs12[9], '74,91')
    set_cell_text(tcs12[10], '76,06')
    set_cell_text(tcs12[11], '0,541')
    set_cell_text(tcs12[12], '0,7897')

    # ==================================================================
    # 2. ITEM A: Update Tabel 5 (tbls[16]) with exact unified McNemar stats
    # ==================================================================
    tbl5 = tbls[16]
    t5_rows = tbl5.findall(f'{{{W_NS}}}tr')
    t5_updates = [
        ['Soft Voting vs SVM (Tuned)', '10', '11', '0,000', '1,000', '3,37%', '0,898', '0,996', 'Tidak ada bukti perbedaan (p > 0,0083; TOST p=0,0063)'],
        ['Soft Voting vs KNN (Tuned)', '15', '9', '1,042', '0,307', '3,85%', '0,886', '0,995', 'Tidak ada bukti perbedaan (p > 0,0083)'],
        ['Soft Voting vs RF (Tuned)', '19', '7', '4,654', '0,031', '4,17%', '0,879', '0,995', 'Tidak ada bukti perbedaan (p > 0,0083; p < 0,05 tanpa koreksi)'],
        ['SVM (Tuned) vs KNN (Tuned)', '18', '11', '1,241', '0,265', '4,65%', '0,862', '0,993', 'Tidak ada bukti perbedaan (p > 0,0083)'],
        ['SVM (Tuned) vs RF (Tuned)', '28', '15', '3,349', '0,067', '6,89%', '0,799', '0,984', 'Tidak ada bukti perbedaan (p > 0,0083)'],
        ['RF (Tuned) vs KNN (Tuned)', '16', '22', '0,658', '0,417', '6,09%', '0,824', '0,987', 'Tidak ada bukti perbedaan (p > 0,0083)'],
        ['SVM (Tuned) vs SVM + class_weight', '16', '16', '0,031', '0,860', '5,13%', '0,844', '0,991', 'Tidak ada bukti perbedaan (p > 0,0083)'],
    ]
    for idx_u, rvals in enumerate(t5_updates):
        tcs = t5_rows[idx_u + 1].findall(f'{{{W_NS}}}tc')
        for c_i, val in enumerate(rvals):
            set_cell_text(tcs[c_i], val)

    # ==================================================================
    # 3. ITEM C: Update Tabel 6 (tbls[17], 11 representative ablation rows) from c05_ablation_27_leakage_free.csv
    # ==================================================================
    tbl6 = tbls[17]
    t6_rows = tbl6.findall(f'{{{W_NS}}}tr')
    set_cell_text(t6_rows[0].findall(f'{{{W_NS}}}tc')[8], 'Rank CV5 MCC')
    # Pick 11 representative configs covering GLCM-24, GLCM-6, GLCM-5 across basic/clahe/ortiz & Ng
    rep_configs = [
        'basic_256_GLCM-24', 'clahe_64_GLCM-24', 'clahe_256_GLCM-24', 'basic_32_GLCM-24', 'ortiz_32_GLCM-24',
        'basic_256_GLCM-6', 'basic_256_GLCM-5', 'clahe_256_GLCM-6', 'basic_64_GLCM-6', 'basic_32_GLCM-6', 'ortiz_256_GLCM-6'
    ]
    c05_idx = df_c05.set_index('Konfigurasi')
    for idx_u, cfg in enumerate(rep_configs):
        r_data = c05_idx.loc[cfg]
        var_lbl = f"{r_data['Varian_Fitur']} ({'4 Arah Terpisah' if r_data['Varian_Fitur']=='GLCM-24' else ('Tanpa Energy: E=√ASM' if r_data['Varian_Fitur']=='GLCM-5' else 'Rata-rata 4 Arah')})"
        vals = [
            str(r_data['Pra_Pengolahan']),
            str(int(r_data['Ng'])),
            var_lbl,
            str(int(r_data['Dimensi'])),
            fmt_id(r_data['Val_F1 (%)']),
            fmt_id(r_data['Test_F1 (%)']),
            fmt_id(r_data['Test_Acc (%)']),
            fmt_id(r_data['Test_Spe (%)']),
            str(int(r_data['Rank_CV5_MCC'])),
        ]
        tcs = t6_rows[idx_u + 1].findall(f'{{{W_NS}}}tc')
        for c_i, v in enumerate(vals):
            set_cell_text(tcs[c_i], v)

    # ==================================================================
    # 3b. Sync Tabel 8 (tbls[19]) & Tabel 1 (tbls[0]) with unified Ng=256 / class_weight metrics
    # ==================================================================
    tbl8 = tbls[19]
    t8_rows = tbl8.findall(f'{{{W_NS}}}tr')
    set_cell_text(t8_rows[3].findall(f'{{{W_NS}}}tc')[1], 'GLCM-6 (Rata-rata 4 arah, d=1, Ng=256), StandardScaler fit eksklusif di data latih')
    set_cell_text(t8_rows[4].findall(f'{{{W_NS}}}tc')[1], "GLCM-6 (Basic, Ng=256) + penyeimbangan bobot kelas class_weight='balanced'")
    set_cell_text(t8_rows[4].findall(f'{{{W_NS}}}tc')[2], 'Akurasi 79,33%, Sensitivitas 87,18%, Spesifisitas 66,24%, F1 84,05%, MCC 0,551')

    for p in tbls[0].iter(f'{{{W_NS}}}t'):
        if p.text and '79,33% (80,77% cw)' in p.text:
            p.text = p.text.replace('79,33% (80,77% cw)', '79,33% (Spe 66,24% cw)')

    # ==================================================================
    # 4. Paragraph Text Updates (Items A, B, C, D, E1–E5)
    # ==================================================================
    svm_ci = df_c07_pat.loc['SVM Tuned (RBF, C=100)']
    vot_ci = df_c07_pat.loc['Soft Voting (3 Model: SVM+RF+KNN)']
    bal_ci = df_c07_pat.loc["SVM Tuned (class_weight='balanced')"]

    def fci(row, col):
        return row[col].replace('.', ',').replace(', ', '–')

    ket_tabel4_new = (
        f"Keterangan: Pneumonia adalah kelas positif pada himpunan uji resmi P2 (N = 624 citra: 390 Pneumonia, 234 Normal; satu eksperimen terpadu pada Python 3.14 / scikit-learn 1.9.1). "
        f"Rincian Confusion Matrix (TN/FP/FN/TP): Soft Voting (133/101/29/361), SVM Tuned (140/94/35/355), RF Tuned (123/111/31/359), KNN Tuned (137/97/39/351), "
        f"SVM Default (134/100/39/351), RF Default (116/118/32/358), KNN Default (151/83/42/348), Voting+SMOTE (154/80/46/344), SVM+SMOTE (155/79/47/343), "
        f"SVM+class_weight (155/79/50/340), dan SVM Threshold T*=0,612 (137/97/34/356). "
        f"Bootstrap kluster pasien (1.000× pada 427 pasien uji) menghasilkan 95% CI untuk model utama — Soft Voting: Acc {fci(vot_ci, 'Accuracy_95%_CI')}%, "
        f"Spe {fci(vot_ci, 'Specificity_95%_CI')}%, Sen {fci(vot_ci, 'Recall_95%_CI')}%, MCC {fci(vot_ci, 'MCC_95%_CI')}, AUC {fci(vot_ci, 'ROC_AUC_95%_CI')}; "
        f"SVM Tuned: Acc {fci(svm_ci, 'Accuracy_95%_CI')}%, Spe {fci(svm_ci, 'Specificity_95%_CI')}%, Sen {fci(svm_ci, 'Recall_95%_CI')}%, MCC {fci(svm_ci, 'MCC_95%_CI')}, AUC {fci(svm_ci, 'ROC_AUC_95%_CI')}; "
        f"SVM+class_weight: Acc {fci(bal_ci, 'Accuracy_95%_CI')}%, Spe {fci(bal_ci, 'Specificity_95%_CI')}%, MCC {fci(bal_ci, 'MCC_95%_CI')}, AUC {fci(bal_ci, 'ROC_AUC_95%_CI')}."
    )

    abstrak_new = (
        "Evaluasi klasifikasi pneumonia berbasis citra rontgen dada (CXR) menggunakan fitur tekstur Gray-Level Co-occurrence Matrix (GLCM) kerap terkendala sensitivitas protokol partisi data dan optimisme semu. "
        "Penelitian ini mengevaluasi sensitivitas enam fitur GLCM lintas tiga protokol: acak per citra (P1; n=1.172 uji), resmi Kaggle dengan validasi per pasien (P2; 5.232 latih / 624 uji), dan kontrol pasien murni (P3; n=880 uji) pada 5.856 citra pediatrik. "
        "Audit dataset mendeteksi 170 dari 202 pasien Pneumonia data uji resmi tumpang tindih dengan data latih (84,16%), sedangkan kelas Normal teridentifikasi bebas tumpang tindih. "
        "Seluruh eksperimen menerapkan pipeline terisolasi (StandardScaler fit di data latih) guna mencegah kebocoran data. "
        "Pada uji resmi P2, Support Vector Machine (SVM) Tuned meraih akurasi 79,33% (F1 84,62%, spesifisitas 59,83%, MCC 0,548, ROC-AUC 0,7897), sedangkan Soft Voting Ensemble meraih akurasi 79,17% (F1 84,74%, sensitivitas 92,56%, spesifisitas 56,84%, MCC 0,546, ROC-AUC 0,8620). "
        "Penyeimbangan kelas class_weight='balanced' pada SVM Tuned menaikkan spesifisitas ke 66,24% (akurasi 79,33%, MCC 0,551, ROC-AUC 0,8213), lebih hemat komputasi tanpa memicu artefak sintetis seperti SMOTE. "
        "Uji McNemar (α = 0,0083; p = 1,000) dan ekivalensi TOST (p = 0,0063 pada margin ±2%) mengindikasikan tidak ada perbedaan performa bermakna antara Soft Voting dan SVM akibat tingginya korelasi galat (r = 0,799–0,898). "
        "Subsampling 100× pada prevalensi 62,50% mengubah akurasi P1 ke 86,12% dan P3 ke 86,81%, mengindikasikan bahwa sebagian besar kesenjangan P2 (~6,8–7,5 poin persentase) berkaitan erat dengan potensi pergeseran distribusi visual atau karakteristik akuisisi citra uji selain faktor prevalensi (~1,0–1,1 poin). "
        "Ablasi 27 kombinasi bebas kebocoran menunjukkan GLCM-6 mencegah kolaps spesifisitas (29,91%–41,45%) akibat overfitting dimensi pada GLCM-24, dengan basic_256_GLCM-6 meraih skor uji terbaik (79,33%). "
        "Permutasi berkelompok (Grouped PFI) menempatkan kelompok variasi kontras sebagai prediktor utama (penurunan F1 18,16%), sedangkan masking tepi tanpa resize (akurasi turun ke 62,50%) menunjukkan ketergantungan fitur global pada batas toraks luar."
    )

    abstract_new = (
        "Evaluating chest X-ray (CXR) pneumonia classification using Gray-Level Co-occurrence Matrix (GLCM) texture features is frequently confounded by protocol sensitivity and optimistic bias. "
        "This study evaluates six GLCM features across three protocols: random image partition (P1; n=1,172 test), official Kaggle split with patient-level validation (P2; 5,232 train / 624 test), and strict patient-controlled split (P3; n=880 test) across 5,856 pediatric radiographs. "
        "Dataset auditing identified 170 of 202 Pneumonia test patients overlapping with training data (84.16%), whereas Normal test patients were identified without overlap. "
        "All workflows enforce strict isolated pipelines (StandardScaler fitted exclusively on training folds) to prevent leakage. "
        "Under official protocol P2, Tuned Support Vector Machine (SVM) achieved 79.33% accuracy (F1 84.62%, specificity 59.83%, MCC 0.548, ROC-AUC 0.7897), while Soft Voting Ensemble achieved 79.17% accuracy (F1 84.74%, sensitivity 92.56%, specificity 56.84%, MCC 0.546, ROC-AUC 0.8620). "
        "Cost-sensitive class_weight='balanced' in Tuned SVM elevated specificity to 66.24% (accuracy 79.33%, MCC 0.551, ROC-AUC 0.8213) without introducing synthetic SMOTE artifacts. "
        "Paired McNemar testing (α = 0.0083, p = 1.000) and TOST equivalence (p = 0.0063, ±2% margin) confirmed statistical equivalence between Soft Voting and Tuned SVM due to substantial error correlation (r = 0.799–0.898). "
        "Prevalence equalization (62.50%) via 100× subsampling adjusted P1 accuracy to 86.12% and P3 to 86.81%, suggesting that the P2 performance gap (~6.8–7.5 percentage points) is likely driven by visual distribution or acquisition-characteristic shifts alongside prevalence disparity (~1.0–1.1 points). "
        "Leakage-free ablation across 27 configurations revealed that GLCM-6 prevents severe specificity collapse (29.91%–41.45%) seen in un-averaged GLCM-24 due to dimensionality overfitting, with basic_256_GLCM-6 achieving the highest test performance (79.33%). "
        "Grouped Permutation Feature Importance identified local contrast as the primary predictor (18.16% F1 drop), while non-resized edge masking (accuracy drop to 62.50%) indicated reliance on external thoracic boundaries."
    )

    p447_new = (
        "Berdasarkan hasil evaluasi satu eksperimen terpadu pada himpunan uji resmi P2 (Tabel 4, kurva ROC/PR pada Gambar 6, dan perbandingan spesifisitas pada Gambar 7), "
        "di antara konfigurasi model yang dituning tanpa penyeimbangan, SVM Tuned (RBF, C=100) meraih akurasi 79,33% (recall 91,03%, spesifisitas 59,83%, F1-Score 84,62% [95% CI: 81,58%–87,19%], MCC 0,548, ROC-AUC 0,7897), "
        "sedangkan Soft Voting Ensemble meraih akurasi 79,17% dengan recall tertinggi 92,56% dan F1-Score 84,74% (95% CI: 81,64%–87,58%; spesifisitas 56,84%, MCC 0,546, ROC-AUC 0,8620). "
        "Model KNN Default (k=65) meraih akurasi 79,97% (spesifisitas 64,53%, recall 89,23%, MCC 0,563). Penyeimbangan kelas SMOTE pada SVM Tuned menghasilkan spesifisitas 66,24% (akurasi 79,81%, F1 84,48%, MCC 0,561). "
        "Pembobotan kelas biaya terbalik class_weight='balanced' pada SVM Tuned mempertahankan akurasi 79,33% sekaligus menaikkan spesifisitas ke 66,24% (recall 87,18%, PPV 81,15%, F1-Score 84,05%, MCC 0,551, ROC-AUC 0,8213) tanpa membentuk sampel sintetis. "
        "Pada evaluasi ambang batas (threshold tuning T* = 0,6119 yang dibekukan dari himpunan validasi untuk mempertahankan recall ≥ 90%), SVM Tuned meraih akurasi 79,01%, recall 91,28%, spesifisitas 58,55%, F1 84,46%, dan MCC 0,541 dengan nilai ROC-AUC tetap identik sebesar 0,7897. "
        "Secara matematis, perubahan ambang batas keputusan T* hanya menggeser titik operasi biner (trade-off recall dan spesifisitas pada Gambar 7) tanpa mengubah peringkat skor probabilitas sehingga nilai ROC-AUC bersifat invarian (tetap 0,7897). "
        "Adapun nilai ROC-AUC SVM Tuned RBF C=100 (0,7897) tampak lebih rendah dibandingkan SVM Linear (0,8346) maupun SVM + class_weight='balanced' (0,8213) karena penalti margin C=100 pada kernel RBF non-linear di tengah ketimpangan kelas (74,3% Pneumonia) membentuk batas keputusan yang sangat rapat mengikuti kelas mayoritas, sehingga mempersempit resolusi urutan skor probabilitas Platt bagi kasus batas Normal."
    )

    p522_new = (
        "Uji McNemar berpasangan dengan koreksi Bonferroni (α = 0,0083 untuk 6 pasangan model utama) pada Tabel 5 menunjukkan bahwa tidak terdapat perbedaan signifikan antara Soft Voting dan model individual: "
        "pasangan Soft Voting vs SVM mencatat b=10, c=11, statistik 0,000, p = 1,000 (disagreement 3,37%, r = 0,898); Soft Voting vs KNN mencatat b=15, c=9, statistik 1,042, p = 0,307 (disagreement 3,85%, r = 0,886); "
        "serta Soft Voting vs RF mencatat b=19, c=7, statistik 4,654, p = 0,031 (disagreement 4,17%, r = 0,879). Pasangan SVM vs RF mencatat statistik 3,349 (p = 0,067), sedangkan pasangan SVM Tuned vs SVM + class_weight mencatat b=16, c=16, statistik 0,031 (p = 0,860). "
        "Meskipun pasangan Soft Voting vs RF (p = 0,031) berada di bawah 0,05 sebelum koreksi, tidak ada satu pun pasangan yang signifikan pada ambang batas Bonferroni α = 0,0083. "
        "Uji ekivalensi Two One-Sided Tests (TOST) dengan margin batas kesetaraan klinis Δ = ±2,0% menghasilkan selisih akurasi berpasangan −0,16% (90% CI: [−1,37%, +1,05%]; 95% CI: [−1,60%, +1,28%]) dengan p-value TOST sebesar 0,0063 (< 0,05), "
        "yang mengonfirmasi kesetaraan statistik antara Soft Voting dan SVM Tuned. Tingginya korelasi galat antar-model (r = 0,799–0,898) membatasi keragaman ensemble pada ruang fitur GLCM yang homogen."
    )

    p635_new = (
        "Dekomposisi faktor ablasi (RQ3) bebas kebocoran pada Tabel 6 dan Lampiran A (di mana referensi histogram Ortiz dibangun eksklusif dari 4.185 citra sub-latih) mengungkap tiga temuan fundamental: "
        "(a) varian fitur GLCM-6 yang merata-ratakan empat sudut spasial merupakan komponen krusial untuk mencegah kolaps spesifisitas. Pada varian GLCM-24 tanpa perataan, model mengalami overfitting parah dengan F1 validasi 93,57%–96,10% (CV5 MCC 0,7552–0,8185), "
        "namun akurasi uji resmi merosot ke 71,47%–76,12% dan spesifisitas kolaps ke 29,91%–41,45% akibat kutukan dimensionalitas; "
        "(b) varian GLCM-5 (tanpa Energy: Energy = √ASM) menghasilkan kinerja uji yang praktis setara dengan GLCM-6 (basic_256_GLCM-5: akurasi 79,01%, F1 84,46%, spesifisitas 58,55% vs basic_256_GLCM-6: akurasi 79,33%, F1 84,62%, spesifisitas 59,83%, MCC 0,5481), mengonfirmasi redundansi kuadratis antara Energy dan ASM; "
        "serta (c) ketika referensi pencocokan histogram Ortiz diisolasi ketat hanya pada data latih tanpa kebocoran statistik validasi/uji, kinerja ortiz_GLCM-6 justru tertahan pada akurasi uji 71,63%–72,92% (spesifisitas 40,17%–45,30%), sedangkan pra-pengolahan basic pada Ng = 256 (basic_256_GLCM-6) menjadi konfigurasi anti-overfitting terbaik diikuti clahe_256_GLCM-6 (79,17%)."
    )

    p677_new = (
        "Dari sisi efisiensi komputasi CPU, seluruh pipeline inferensi berbasis joblib beroperasi ringan dan deterministik. "
        "Pengukuran latensi batch=1 sebanyak 200 pengulangan (setelah 20 warm-up) pada citra CXR nyata menggunakan prosesor CPU Apple M4 (RAM 16 GB, macOS arm64, Python 3.14.3) menunjukkan waktu pra-pengolahan (load grayscale dan resize 150×150) rata-rata 7,53 ± 5,27 ms dan ekstraksi GLCM-6 rata-rata 10,44 ± 0,92 ms (gabungan pra-pengolahan dan ekstraksi 17,97 ± 5,45 ms per citra). "
        "Inferensi model tunggal hanya membutuhkan 0,1328 ± 0,0018 ms (SVM Tuned), 0,2948 ± 0,9245 ms (KNN Tuned), 7,05 ± 0,20 ms (RF Tuned, single-thread), dan 7,32 ± 1,33 ms (Soft Voting 3 model), sehingga total latensi end-to-end tercatat sebesar 18,10 ± 5,45 ms (SVM Tuned), 18,26 ± 5,50 ms (KNN Tuned), 25,02 ± 5,46 ms (RF Tuned), dan 25,29 ± 5,54 ms (Soft Voting 3 model; median 23,41 ms, P95 37,01 ms). "
        "Capaian di bawah 30 ms per citra ini menegaskan kelayakan implementasi pada perangkat klinis berdaya rendah tanpa GPU."
    )

    p706_new = (
        "Penelitian ini menyimpulkan tiga temuan utama sesuai pertanyaan penelitian yang dirumuskan: "
        "(1) Jawaban RQ1: Kinerja klasifikasi berbasis fitur tekstur GLCM sangat sensitif terhadap skema partisi dan prevalensi kelas uji. Pada satu eksperimen terpadu, Soft Voting meraih akurasi 10-split sebesar 87,20 ± 1,38% (95% CI: 86,21%–88,19%; F1 91,10%) pada protokol acak per citra P1 dan 87,79 ± 1,56% (95% CI: 86,67%–88,90%; F1 91,51%) pada protokol terkontrol pasien P3, namun turun menjadi 79,17% (95% CI kluster pasien: 75,85%–82,54%; F1 84,74%; SVM Tuned 79,33%) pada protokol resmi Kaggle P2 (n=624). "
        "Melalui 100× subsampling Monte Carlo yang menyamakan prevalensi P1 dan P3 ke rasio uji resmi 62,50% (di mana akurasi hanya bergeser ke 86,12 ± 1,77% pada P1 dan 86,81 ± 1,66% pada P3) serta pelatihan silang bebas kebocoran (P3 zero-overlap → P2 uji: akurasi SVM 79,33%), dekomposisi matematis menunjukkan bahwa penurunan akibat prevalensi murni hanya ~1,0–1,1 poin persentase, sedangkan sebagian besar kesenjangan P2 (~6,8–7,5 poin) kemungkinan besar dipicu oleh pergeseran distribusi visual atau karakteristik akuisisi (potential acquisition/distribution shift) pada himpunan uji Kaggle yang memerlukan metadata peralatan klinis untuk konfirmasi definitif; "
        "(2) Jawaban RQ2: Pada protokol utama P2, SVM Tuned meraih akurasi 79,33% (F1 84,62%, spesifisitas 59,83%, MCC 0,548, ROC-AUC 0,7897) dan Soft Voting Ensemble meraih akurasi 79,17% dengan sensitivitas tertinggi 92,56% dan F1 84,74% (spesifisitas 56,84%, MCC 0,546, ROC-AUC 0,8620). Penyeimbangan class_weight='balanced' pada SVM Tuned menaikkan spesifisitas menjadi 66,24% (akurasi 79,33%, MCC 0,551, ROC-AUC 0,8213) tanpa artefak sintetis SMOTE. Uji McNemar berpasangan (p = 1,000) dan uji ekivalensi TOST pada margin ±2% (p = 0,0063; 90% CI [−1,37%, +1,05%]) mengonfirmasi kesetaraan statistik antara Soft Voting dan SVM Tuned akibat tingginya korelasi galat (r = 0,799–0,898); serta "
        "(3) Jawaban RQ3: Studi ablasi 27 kombinasi bebas kebocoran (Lampiran A) membuktikan bahwa perataan empat arah spasial pada GLCM-6 krusial mencegah kolaps spesifisitas (29,91%–41,45%) akibat kutukan dimensionalitas pada GLCM-24, dengan konfigurasi basic_256_GLCM-6 meraih skor uji terbaik (79,33%, F1 84,62%). Grouped PFI menempatkan kelompok variasi kontras lokal sebagai kontributor utama, sedangkan masking tepi tanpa resize mengindikasikan ketergantungan pada batas anatomi toraks luar. Pipeline GLCM-6 menawarkan latensi inferensi CPU end-to-end 18,10 ± 5,45 ms (SVM) hingga 25,29 ± 5,54 ms (Soft Voting) pada Apple M4, dan integrasi segmentasi ROI paru otomatis direkomendasikan untuk validasi prospektif multi-senter."
    )

    quant_formula_addition = (
        "Kuantisasi tingkat keabuan Ng ∈ {32, 64, 256} dievaluasi secara parametrik dengan memetakan intensitas 8-bit I(x, y) ∈ {0, 1, …, 255} ke dalam bin diskret [0, Ng − 1] menggunakan fungsi kuantisasi seragam I_q(x, y) = min(⌊I(x, y) / (256 / Ng)⌋, Ng − 1) = ⌊I(x, y) · Ng / 256⌋ untuk I(x, y) < 256 (dengan kasus khusus I_q = I saat Ng = 256)."
    )

    for p in doc_root.iter(f'{{{W_NS}}}p'):
        ts = p.findall(f'.//{{{W_NS}}}t')
        if not ts:
            continue
        full_txt = ''.join(t.text or '' for t in ts)

        # Item A & E4 on Abstrak Indonesia [P8]
        if full_txt.startswith('Evaluasi klasifikasi pneumonia berbasis citra rontgen dada (CXR)'):
            set_para_text(p, abstrak_new)
            continue

        # Item A & E4 on Abstract English [P11]
        if full_txt.startswith('Evaluating chest X-ray (CXR) pneumonia classification'):
            set_para_text(p, abstract_new)
            continue

        # Item B (explicit audit proof in Catatan Tabel 2)
        if 'Identifikasi pasien diekstraksi berdasarkan pola regex' in full_txt:
            for t_el in ts:
                if t_el.text and '2.704 + 959 − 545 = 3.118 pasien unik' in t_el.text:
                    t_el.text = t_el.text.replace(
                        'memenuhi identitas himpunan 2.704 + 959 − 545 = 3.118 pasien unik',
                        'diperoleh langsung melalui audit rekaman 5.856 berkas pada manifest partisi dataset appendix_35_dataset_partition_manifest.csv [kolom p1_split_seed42: 2.704 pasien unik di train+val, 959 di uji, 545 overlap], bukan penyesuaian aritmetika semata, sehingga memenuhi 2.704 + 959 − 545 = 3.118 pasien unik'
                    )
            continue

        # Item E5: Explicit Ng quantization formula
        if 'Kuantisasi tingkat keabuan Ng ∈ {32, 64, 256}' in full_txt:
            for t_el in ts:
                if t_el.text and 'Kuantisasi tingkat keabuan Ng' in t_el.text:
                    t_el.text = t_el.text.replace(
                        'Kuantisasi tingkat keabuan Ng ∈ {32, 64, 256} dievaluasi secara parametrik dengan memetakan intensitas 8-bit [0, 255] ke dalam bin diskret [0, Ng − 1].',
                        quant_formula_addition
                    )
            continue

        # Item E4 + A consistency in Section 4.1
        if full_txt.startswith('Hasil audit dataset dan evaluasi lintas tiga skema pembagian data'):
            for t_el in ts:
                if t_el.text:
                    t_el.text = (
                        t_el.text
                        .replace('F1-Score 84,88% pada Ensemble dan 84,62% pada SVM Tuned', 'F1-Score 84,74% pada Ensemble dan 84,62% pada SVM Tuned [akurasi masing-masing 79,17% dan 79,33%]')
                        .replace('dan sisanya (~2,4% hingga ~3,1%) merupakan pergeseran domain visual akuisisi (domain shift) pada himpunan uji Kaggle.', 'sedangkan selisih utama (~6,8% hingga ~7,5% berdasarkan dekomposisi matematis 100× subsampling lanjutan yang menurunkan P1 ke 86,12% dan P3 ke 86,81%) mengindikasikan adanya potensi pergeseran distribusi visual atau karakteristik akuisisi (potential acquisition/distribution shift) pada himpunan uji Kaggle, meski verifikasi penyebab pastinya memerlukan metadata alat rontgen primer.')
                        .replace('melainkan oleh perbedaan rasio prevalensi kelas dan pergeseran domain visual akuisisi alat rontgen.', 'melainkan kemungkinan dipengaruhi oleh kombinasi perbedaan rasio prevalensi kelas dan potensi pergeseran distribusi visual/akuisisi alat rontgen.')
                        .replace('akibat perbedaan prevalensi dan pergeseran domain visual akuisisi alat rontgen', 'terkait perbedaan prevalensi dan potensi pergeseran karakteristik akuisisi')
                        .replace('Hasil subsampling 100× menunjukkan bahwa akurasi P1 terkoreksi turun menjadi 81,73 ± 0,99% (95% CI: 79,78%–83,65%) dan P3 menjadi 82,40 ± 0,62% (95% CI: 81,18%–83,61%).', 'Hasil subsampling 100× (10×10 pengulangan terpadu) menunjukkan bahwa akurasi P1 bergeser ke 86,12 ± 1,77% (95% CI: 82,37%–89,10%) dan P3 ke 86,81 ± 1,66% (95% CI: 83,01%–89,10%).')
                        .replace('Penyelarasan prevalensi ini mempersempit kesenjangan performa terhadap P2 (79,33%), menunjukkan bahwa gap optimisme sebesar ~7,7% hingga ~8,3% pada uji resmi P2 sekitar 5,3 poin persentase dipicu oleh perbedaan prevalensi kelas positif,', 'Dekomposisi matematis subsampling tersebut mengonfirmasi bahwa efek prevalensi murni hanya sekitar 1,0–1,1 poin persentase terhadap gap performa P2 (79,33%),')
                    )
            continue

        # Item E1: Keterangan Tabel 4
        if full_txt.startswith('Keterangan: Pneumonia adalah kelas positif pada himpunan uji resmi P2'):
            set_para_text(p, ket_tabel4_new)
            continue

        # Item A, D, E2 in Section 4.2 main comparison paragraph
        if 'Berdasarkan hasil evaluasi himpunan uji resmi P2' in full_txt:
            set_para_text(p, p447_new)
            continue

        # Item A in Section 4.2 McNemar & TOST paragraph
        if full_txt.startswith('Uji McNemar berpasangan dengan koreksi Bonferroni'):
            set_para_text(p, p522_new)
            continue

        # Item C in Section 4.3 ablation prose
        if full_txt.startswith('Dekomposisi faktor ablasi (RQ3) pada Tabel 6'):
            set_para_text(p, p635_new)
            continue

        # Item D: shift PFI (Gambar 7 -> Gambar 8)
        if 'Permutation Feature Importance' in full_txt and 'Gambar 7' in full_txt:
            for t_el in ts:
                if t_el.text and 'Gambar 7' in t_el.text:
                    t_el.text = t_el.text.replace('Gambar 7', 'Gambar 8')
            continue

        # Item E3: Apple M4 & 200-repeat latency SD
        if full_txt.startswith('Dari sisi efisiensi komputasi CPU'):
            set_para_text(p, p677_new)
            continue

        # Item A, C, E3, E4 in Bab 5 Kesimpulan
        if full_txt.startswith('Penelitian ini menyimpulkan tiga temuan utama sesuai pertanyaan penelitian'):
            set_para_text(p, p706_new)
            continue

        # Clean any remaining "Apple M-series" in Section 3.5 or 4.3
        for t_el in ts:
            if t_el.text and 'Apple M-series' in t_el.text:
                t_el.text = t_el.text.replace('Apple M-series', 'Apple M4')

    # ==================================================================
    # 5. ITEM D: Embed fig_c06_specificity_at_fixed_recall.png directly as Gambar 7 after Gambar 6
    # ==================================================================
    with open(spe_img_path, 'rb') as f:
        items['word/media/image_spe_recall.png'] = f.read()

    existing_rids = [el.attrib['Id'] for el in rels_root]
    new_rid = 'rIdSpeRec'
    idx_rid = 200
    while new_rid in existing_rids:
        idx_rid += 1
        new_rid = f'rId{idx_rid}'
    ET.SubElement(
        rels_root,
        '{http://schemas.openxmlformats.org/package/2006/relationships}Relationship',
        {
            'Id': new_rid,
            'Type': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/image',
            'Target': 'media/image_spe_recall.png',
        },
    )

    idx_cap6 = None
    idx_draw6 = None
    for idx_b, ch in enumerate(list(body)):
        txt = ''.join(t.text or '' for t in ch.findall(f'.//{{{W_NS}}}t')).strip()
        if txt.startswith('Gambar 6 '):
            idx_cap6 = idx_b
            if idx_b > 0 and body[idx_b - 1].find(f'.//{{{WP_NS}}}inline') is not None:
                idx_draw6 = idx_b - 1
            break
    assert idx_cap6 is not None and idx_draw6 is not None, "Could not locate Gambar 6 drawing & caption"

    max_docpr_id = max(
        (int(el.attrib.get('id', '0')) for el in doc_root.iter(f'{{{WP_NS}}}docPr') if el.attrib.get('id', '0').isdigit()),
        default=100
    )

    p_draw7 = copy.deepcopy(body[idx_draw6])
    docpr7 = p_draw7.find(f'.//{{{WP_NS}}}docPr')
    if docpr7 is not None:
        docpr7.attrib['id'] = str(max_docpr_id + 1)
        docpr7.attrib['name'] = 'image_spe_recall.png'
        docpr7.attrib['descr'] = 'Gambar 7 Perbandingan Spesifisitas pada Titik Operasi Recall Tetap dan Frozen Threshold'
    cnv7 = p_draw7.find(f'.//{{{PIC_NS}}}cNvPr')
    if cnv7 is not None:
        cnv7.attrib['name'] = 'image_spe_recall.png'
        cnv7.attrib['descr'] = 'Gambar 7 Perbandingan Spesifisitas pada Titik Operasi Recall Tetap dan Frozen Threshold'
    blip7 = p_draw7.find(f'.//{{{A_NS}}}blip')
    if blip7 is not None:
        blip7.attrib[f'{{{R_NS}}}embed'] = new_rid
    for ext_tag in (f'{{{WP_NS}}}extent', f'{{{A_NS}}}ext'):
        el = p_draw7.find(f'.//{ext_tag}')
        if el is not None:
            el.attrib['cx'] = str(target_cx)
            el.attrib['cy'] = str(target_cy)

    p_cap7 = copy.deepcopy(body[idx_cap6])
    set_para_text(
        p_cap7,
        'Gambar 7 Perbandingan Spesifisitas Antar-Model pada Titik Operasi Recall Tetap (85%, 90%, dan 95%) serta Evaluasi Frozen Threshold T* pada Data Uji Resmi P2 (624 Citra)'
    )

    body.insert(idx_cap6 + 1, p_draw7)
    body.insert(idx_cap6 + 2, p_cap7)

    # Validate and write updated docx
    items['word/document.xml'] = ET.tostring(doc_root, encoding='utf-8', xml_declaration=True)
    items['word/_rels/document.xml.rels'] = ET.tostring(rels_root, encoding='utf-8', xml_declaration=True)
    items['[Content_Types].xml'] = ET.tostring(ct_root, encoding='utf-8', xml_declaration=True)
    for xml_k in ['word/document.xml', 'word/_rels/document.xml.rels', '[Content_Types].xml']:
        ET.fromstring(items[xml_k])

    with zipfile.ZipFile(DOCX_PATH, 'w', zipfile.ZIP_DEFLATED) as zout:
        written = set()
        for it in infolist:
            zout.writestr(it, items[it.filename])
            written.add(it.filename)
        for fname, data in items.items():
            if fname not in written:
                zout.writestr(fname, data)

    print(f"Updated {DOCX_PATH} ({os.path.getsize(DOCX_PATH):,} bytes) with Items A, B, C, D, E1-E5!")

    # Repack Supplementary_Materials_Revisi_Lengkap.zip
    zip_out = os.path.join(OUT_DIR, 'Supplementary_Materials_Revisi_Lengkap.zip')
    orig_zip = os.path.join(BASE_DIR, 'Supplementary_Materials.zip')
    with zipfile.ZipFile(zip_out, 'w', zipfile.ZIP_DEFLATED) as zout:
        if os.path.exists(orig_zip):
            with zipfile.ZipFile(orig_zip, 'r') as zin:
                for it in zin.infolist():
                    zout.writestr(f"original/{it.filename}", zin.read(it.filename))
        for fn in sorted(os.listdir(OUT_DIR)):
            if fn.endswith(('.csv', '.png', '.docx')):
                zout.write(os.path.join(OUT_DIR, fn), arcname=f"revisi_experiments/{fn}")
        for script in ['run_revisi_experiments.py', 'run_checklist_experiments.py', 'fix_docx_layout.py', 'run_fix_bcdef.py', 'run_fix_final_ae.py', 'app.py']:
            sp = os.path.join(BASE_DIR, script)
            if os.path.exists(sp):
                zout.write(sp, arcname=f"code/{script}")
    print(f"Repacked {zip_out} ({os.path.getsize(zip_out)/1024/1024:.2f} MB)")


if __name__ == '__main__':
    main()
