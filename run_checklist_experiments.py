"""
Checklist Lengkap Sebelum Submit (Butir #1, #3b, #4, #5, #6b, #7, #9b, #10)
Seluruh output disimpan terpisah di `experiments_revisi/` tanpa menyentuh artefak
model Streamlit (.pkl), app.py, naskah Word asli, atau Supplementary_Materials.zip.
"""

import os
import re
import time
import platform
import warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops

from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    roc_curve,
)

warnings.filterwarnings('ignore')

BASE_DIR = '/Users/dicky/Desktop/pneumonia'
OUT_DIR = os.path.join(BASE_DIR, 'experiments_revisi')
os.makedirs(OUT_DIR, exist_ok=True)
FEAT_COLS = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'asm']

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 10.5
plt.rcParams['axes.titlesize'] = 11


def calc_metrics(y_true, y_pred, y_score=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y_true) * 100.0
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    spe = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
    npv = (tn / (tn + fn) * 100.0) if (tn + fn) > 0 else 0.0
    f1 = (2 * tp / (2 * tp + fp + fn) * 100.0) if (2 * tp + fp + fn) > 0 else 0.0
    bal = (rec + spe) / 2.0
    mcc = float(matthews_corrcoef(y_true, y_pred))
    auc = float(roc_auc_score(y_true, y_score)) if y_score is not None else np.nan
    ap = float(average_precision_score(y_true, y_score)) if y_score is not None else np.nan
    return {
        'Acc': acc, 'Prec': prec, 'Rec': rec, 'Spe': spe, 'NPV': npv,
        'F1': f1, 'BalAcc': bal, 'MCC': mcc, 'AUC': auc, 'AP': ap,
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
    }


def make_p1_split(df, seed):
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tv_idx, te_idx = next(sss1.split(df, df['label']))
    tv_df = df.iloc[tv_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=584 / len(tv_df), random_state=seed)
    tr_rel, va_rel = next(sss2.split(tv_df, tv_df['label']))
    return tv_idx[tr_rel], tv_idx[va_rel], te_idx


def make_p3_split(df, seed):
    pat_df = df.groupby('patient_id', as_index=False)['label'].max()
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tv_p, te_p = next(sss1.split(pat_df, pat_df['label']))
    tv_pat_df = pat_df.iloc[tv_p]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=seed)
    tr_p_rel, va_p_rel = next(sss2.split(tv_pat_df, tv_pat_df['label']))
    tr_pids = set(tv_pat_df.iloc[tr_p_rel]['patient_id'])
    va_pids = set(tv_pat_df.iloc[va_p_rel]['patient_id'])
    te_pids = set(pat_df.iloc[te_p]['patient_id'])
    tr_idx = np.where(df['patient_id'].isin(tr_pids))[0]
    va_idx = np.where(df['patient_id'].isin(va_pids))[0]
    te_idx = np.where(df['patient_id'].isin(te_pids))[0]
    return tr_idx, va_idx, te_idx


def build_base_models(probability=True):
    svm = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', cache_size=500, probability=probability, random_state=42))])
    rf = Pipeline([('s', StandardScaler()), ('m', RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1))])
    knn = Pipeline([('s', StandardScaler()), ('m', KNeighborsClassifier(n_neighbors=11))])
    voting = VotingClassifier([('svm', svm), ('rf', rf), ('knn', knn)], voting='soft')
    return svm, rf, knn, voting


# ==============================================================================
# C01: Hitung Ulang ID Pasien Normal & Overlap P1 / P2
# ==============================================================================
def run_c01(df):
    print("\n=== [C01] Hitung Ulang ID Pasien Normal & Overlap P1/P2 ===")
    norm_df = df[df['cls'] == 'NORMAL'].copy()
    norm_df['pattern'] = norm_df['filename'].apply(
        lambda x: 'NORMAL2-IM-*-extra' if x.startswith('NORMAL2-') and x.count('-') >= 3
        else ('NORMAL2-IM-*' if x.startswith('NORMAL2-')
        else ('IM-*-extra' if x.count('-') >= 3 else 'IM-*'))
    )
    print("NORMAL filename patterns:")
    for pat, g in norm_df.groupby('pattern'):
        print(f"  {pat:22s}: {len(g):4d} imgs | unique pid(keep NORMAL2)={g['patient_id'].nunique():4d} | unique im_num={g['im_num'].nunique():4d}")

    # Load E1 normal prefix audit for reference
    e1_norm_path = os.path.join(OUT_DIR, 'e1_normal_prefix_audit.csv')
    e1_note = ""
    if os.path.exists(e1_norm_path):
        e1n = pd.read_csv(e1_norm_path)
        e1_note = f"96 cross-split IM-XXXX vs NORMAL2-IM-XXXX pairs: min d_H={e1n['d_H'].min()}, mean d_H={e1n['d_H'].mean():.2f}, max SSIM={e1n['SSIM_150'].max():.4f}"
        print(f"  Empirical E1 prefix proof: {e1_note}")

    seeds = [42, 123, 456, 789, 2026, 101, 202, 303, 404, 505]
    p1_rows = []
    for sd in seeds:
        tr1, va1, te1 = make_p1_split(df, sd)
        tv1 = np.concatenate([tr1, va1])
        tv_df = df.iloc[tv1]
        te_df = df.iloc[te1]

        tv_norm = set(tv_df[tv_df['cls'] == 'NORMAL']['patient_id'])
        te_norm = set(te_df[te_df['cls'] == 'NORMAL']['patient_id'])
        ov_norm = tv_norm & te_norm

        tv_pneu = set(tv_df[tv_df['cls'] == 'PNEUMONIA']['patient_id'])
        te_pneu = set(te_df[te_df['cls'] == 'PNEUMONIA']['patient_id'])
        ov_pneu = tv_pneu & te_pneu

        ov_all = (tv_norm | tv_pneu) & (te_norm | te_pneu)
        ov_imgs_norm = int(te_df[(te_df['cls'] == 'NORMAL') & (te_df['patient_id'].isin(ov_norm))].shape[0])
        ov_imgs_pneu = int(te_df[(te_df['cls'] == 'PNEUMONIA') & (te_df['patient_id'].isin(ov_pneu))].shape[0])
        ov_imgs = ov_imgs_norm + ov_imgs_pneu

        p1_rows.append({
            'Protokol': f'P1 (seed={sd})',
            'Test_Norm_PIDs': len(te_norm),
            'Overlap_Norm_PIDs': len(ov_norm),
            'Overlap_Norm_PID_Pct (%)': round(len(ov_norm) / len(te_norm) * 100, 2),
            'Test_Pneu_PIDs': len(te_pneu),
            'Overlap_Pneu_PIDs': len(ov_pneu),
            'Overlap_Pneu_PID_Pct (%)': round(len(ov_pneu) / len(te_pneu) * 100, 2),
            'Test_Total_PIDs': len(te_norm) + len(te_pneu),
            'Overlap_Total_PIDs': len(ov_all),
            'Overlap_Total_PID_Pct (%)': round(len(ov_all) / (len(te_norm) + len(te_pneu)) * 100, 2),
            'Test_Imgs': len(te_df),
            'Overlap_Norm_Imgs': ov_imgs_norm,
            'Overlap_Pneu_Imgs': ov_imgs_pneu,
            'Overlap_Total_Imgs': ov_imgs,
            'Overlap_Total_Img_Pct (%)': round(ov_imgs / len(te_df) * 100, 2),
            'Catatan': f'Prefix NORMAL2 dipertahankan; {len(ov_norm)}/{len(te_norm)} Norm PID & {len(ov_pneu)}/{len(te_pneu)} Pneu PID overlap',
        })

    df_p1 = pd.DataFrame(p1_rows)
    # Add 10-seed Mean ± SD summary row
    num_cols = [c for c in df_p1.columns if c not in ('Protokol', 'Catatan')]
    mean_row = {'Protokol': 'P1 (10-Seed Mean ± SD)'}
    for c in num_cols:
        mean_row[c] = f"{df_p1[c].mean():.2f} ± {df_p1[c].std(ddof=1):.2f}"
    mean_row['Catatan'] = 'Rata-rata & SD lintas 10 seed acak P1'

    # Also add P2 Official exact audit row & P2 stripping NORMAL2- hypothetical check
    tv2 = df[df['split'].isin(['train', 'val'])]
    te2 = df[df['split'] == 'test']
    tv2_norm, te2_norm = set(tv2[tv2['cls'] == 'NORMAL']['patient_id']), set(te2[te2['cls'] == 'NORMAL']['patient_id'])
    tv2_pneu, te2_pneu = set(tv2[tv2['cls'] == 'PNEUMONIA']['patient_id']), set(te2[te2['cls'] == 'PNEUMONIA']['patient_id'])
    ov2_norm = tv2_norm & te2_norm
    ov2_pneu = tv2_pneu & te2_pneu
    ov2_imgs_pneu = int(te2[(te2['cls'] == 'PNEUMONIA') & (te2['patient_id'].isin(ov2_pneu))].shape[0])

    # Convert P1 numeric cols to formatted strings before appending Mean/P2 rows
    df_out = pd.concat([df_p1.astype(object), pd.DataFrame([
        mean_row,
        {
            'Protokol': 'P2 (Resmi Kaggle - Prefix NORMAL2 Dipertahankan)',
            'Test_Norm_PIDs': len(te2_norm),
            'Overlap_Norm_PIDs': len(ov2_norm),
            'Overlap_Norm_PID_Pct (%)': 0.0,
            'Test_Pneu_PIDs': len(te2_pneu),
            'Overlap_Pneu_PIDs': len(ov2_pneu),
            'Overlap_Pneu_PID_Pct (%)': round(len(ov2_pneu) / len(te2_pneu) * 100, 2),
            'Test_Total_PIDs': len(te2_norm) + len(te2_pneu),
            'Overlap_Total_PIDs': len(ov2_pneu),
            'Overlap_Total_PID_Pct (%)': round(len(ov2_pneu) / (len(te2_norm) + len(te2_pneu)) * 100, 2),
            'Test_Imgs': len(te2),
            'Overlap_Norm_Imgs': 0,
            'Overlap_Pneu_Imgs': ov2_imgs_pneu,
            'Overlap_Total_Imgs': ov2_imgs_pneu,
            'Overlap_Total_Img_Pct (%)': round(ov2_imgs_pneu / len(te2) * 100, 2),
            'Catatan': '320/624 citra uji (51.28%) berbagi personID. Catatan: naskah lama menyebut 341 (selisih +21 tidak terverifikasi di regex personID).',
        }
    ])], ignore_index=True)

    out_path = os.path.join(OUT_DIR, 'c01_recalculated_normal_pid_and_p1_overlap.csv')
    df_out.to_csv(out_path, index=False)
    print(df_out[['Protokol', 'Overlap_Norm_PIDs', 'Overlap_Pneu_PIDs', 'Overlap_Total_PID_Pct (%)', 'Overlap_Total_Imgs', 'Overlap_Total_Img_Pct (%)']].to_string(index=False))
    return df_out


# ==============================================================================
# C03b: Dekomposisi Matematis Efek Prevalensi vs Pergeseran Domain pada 100x Subsampling
# ==============================================================================
def run_c03b():
    print("\n=== [C03b] Dekomposisi Matematis Prevalensi vs Domain Shift (100x Subsampling) ===")
    e3_det = pd.read_csv(os.path.join(OUT_DIR, 'e3_10split_p1_p3_detail.csv'))
    e3_sub = pd.read_csv(os.path.join(OUT_DIR, 'e3_subsampling_100x_full_metrics.csv'))

    p2_acc = 79.33  # SVM Tuned / Soft Voting on P2 Official
    p2_sen = 92.82
    p2_spe = 56.84

    rows = []
    for tag, proto_name in [('P1', 'P1 (Acak Citra 70:10:20)'), ('P3', 'P3 (Ketat Pasien 70:15:15)')]:
        sub_df = e3_det[(e3_det['Protokol'] == proto_name) & (e3_det['Model'] == 'Soft Voting Ensemble')]
        orig_acc = float(sub_df['Accuracy (%)'].mean())
        orig_sen = float(sub_df['Recall/Sen (%)'].mean())
        orig_spe = float(sub_df['Specificity (%)'].mean())
        orig_prev = float(sub_df['Test_Prevalence (%)'].mean()) / 100.0
        # Theoretical accuracy under 62.5% prevalence given unchanged Sen & Spe
        theo_acc_625 = 0.625 * orig_sen + 0.375 * orig_spe

        # Match observed pooled 100x subsampling accuracy string "XX.XX ± YY.YY [..]"
        pool_row = e3_sub[e3_sub['Skema Subsampling'].str.contains(f"{tag} Pooled")].iloc[0]
        obs_sub_acc = float(pool_row['Accuracy (%)'].split('±')[0].strip())
        obs_sub_sen = float(pool_row['Recall/Sen (%)'].split('±')[0].strip())
        obs_sub_spe = float(pool_row['Specificity (%)'].split('±')[0].strip())

        prev_shift_pp = orig_acc - theo_acc_625
        obs_prev_shift_pp = orig_acc - obs_sub_acc
        domain_shift_pp = obs_sub_acc - p2_acc
        total_gap_pp = orig_acc - p2_acc

        rows.append({
            'Protokol_Asal': proto_name,
            'Prevalensi_Asli (%)': round(orig_prev * 100, 2),
            'Acc_Asli_10Split (%)': round(orig_acc, 2),
            'Sen_Asli_10Split (%)': round(orig_sen, 2),
            'Spe_Asli_10Split (%)': round(orig_spe, 2),
            'Acc_Teoretis_Prevalensi_62.5 (%)': round(theo_acc_625, 2),
            'Acc_Subsampling_100x_Terobservasi (%)': round(obs_sub_acc, 2),
            'Sen_Subsampling_100x (%)': round(obs_sub_sen, 2),
            'Spe_Subsampling_100x (%)': round(obs_sub_spe, 2),
            'Acc_P2_Resmi (%)': p2_acc,
            'Total_Gap_vs_P2 (pp)': round(total_gap_pp, 2),
            'Komponen_Prevalensi_Teoretis (pp)': round(prev_shift_pp, 2),
            'Komponen_Prevalensi_Subsampling (pp)': round(obs_prev_shift_pp, 2),
            'Komponen_Domain_Shift_P2 (pp)': round(domain_shift_pp, 2),
            'Porsi_Domain_Shift (%)': round(domain_shift_pp / total_gap_pp * 100, 1),
        })

    df_dec = pd.DataFrame(rows)
    df_dec.to_csv(os.path.join(OUT_DIR, 'c03_subsampling_prevalence_decomposition.csv'), index=False)
    print(df_dec[['Protokol_Asal', 'Acc_Asli_10Split (%)', 'Acc_Teoretis_Prevalensi_62.5 (%)', 'Acc_Subsampling_100x_Terobservasi (%)', 'Acc_P2_Resmi (%)', 'Komponen_Prevalensi_Subsampling (pp)', 'Komponen_Domain_Shift_P2 (pp)', 'Porsi_Domain_Shift (%)']].to_string(index=False))
    return df_dec


# ==============================================================================
# C04: Cross-Protocol Training Bebas Kebocoran Pasien
# ==============================================================================
def run_c04(df):
    print("\n=== [C04] Cross-Protocol Training Bebas Kebocoran Pasien ===")
    X_all = df[FEAT_COLS].values
    y_all = df['label'].values
    pids = df['patient_id'].values

    p2_tv_idx = np.where(df['split'].isin(['train', 'val']))[0]
    p2_te_idx = np.where(df['split'] == 'test')[0]
    tr3_idx, va3_idx, p3_te_idx = make_p3_split(df, 42)
    p3_tv_idx = np.concatenate([tr3_idx, va3_idx])

    p2_te_pids = set(pids[p2_te_idx])
    p3_te_pids = set(pids[p3_te_idx])

    configs = [
        ('P2 Train (Full 5232) -> P2 Test (624) [Resmi Kaggle]', p2_tv_idx, p2_te_idx),
        ('P2 Train (Zero-Overlap) -> P2 Test (624) [Bebas Bocor]', np.array([i for i in p2_tv_idx if pids[i] not in p2_te_pids]), p2_te_idx),
        ('P2 Train (Unfiltered) -> P3 Test (870) [Bocor]', p2_tv_idx, p3_te_idx),
        ('P2 Train (Zero-Overlap) -> P3 Test (870) [Bebas Bocor]', np.array([i for i in p2_tv_idx if pids[i] not in p3_te_pids]), p3_te_idx),
        ('P3 Train (Unfiltered) -> P2 Test (624) [Bocor]', p3_tv_idx, p2_te_idx),
        ('P3 Train (Zero-Overlap) -> P2 Test (624) [Bebas Bocor]', np.array([i for i in p3_tv_idx if pids[i] not in p2_te_pids]), p2_te_idx),
        ('P3 Train (4986) -> P3 Test (870) [Intra-Protokol Ketat]', p3_tv_idx, p3_te_idx),
    ]

    rows = []
    for cname, tr_i, te_i in configs:
        leak_pids = len(set(pids[tr_i]) & set(pids[te_i]))
        leak_imgs = int(np.sum(np.isin(pids[te_i], pids[tr_i])))
        svm, _, _, voting = build_base_models(probability=True)
        for mname, clf in [('SVM Tuned (RBF, C=100)', svm), ('Soft Voting Ensemble', voting)]:
            clf.fit(X_all[tr_i], y_all[tr_i])
            yp = clf.predict(X_all[te_i])
            ypr = clf.predict_proba(X_all[te_i])[:, 1]
            met = calc_metrics(y_all[te_i], yp, ypr)
            rows.append({
                'Skema': cname,
                'Model': mname,
                'N_Train': len(tr_i),
                'N_Test': len(te_i),
                'Leak_PIDs': leak_pids,
                'Leak_Test_Imgs': leak_imgs,
                'Accuracy (%)': round(met['Acc'], 2),
                'Precision (%)': round(met['Prec'], 2),
                'Sensitivity (%)': round(met['Rec'], 2),
                'Specificity (%)': round(met['Spe'], 2),
                'F1-Score (%)': round(met['F1'], 2),
                'Balanced Acc (%)': round(met['BalAcc'], 2),
                'MCC': round(met['MCC'], 4),
                'ROC-AUC': round(met['AUC'], 4),
            })

    df_c04 = pd.DataFrame(rows)
    df_c04.to_csv(os.path.join(OUT_DIR, 'c04_cross_protocol_leakage_free.csv'), index=False)
    print(df_c04[['Skema', 'Model', 'N_Train', 'Leak_PIDs', 'Leak_Test_Imgs', 'Accuracy (%)', 'Specificity (%)', 'F1-Score (%)', 'MCC']].to_string(index=False))
    return df_c04


# ==============================================================================
# C05: Ablasi 27 Kombinasi Bebas Kebocoran (Referensi Ortiz Eksklusif di Sub-Train)
# ==============================================================================
def preprocess_basic(gray):
    return cv2.resize(gray, (150, 150), interpolation=cv2.INTER_AREA)


def compute_ortiz_ref_cdf(train_paths):
    hist_sum = np.zeros(256, dtype=np.float64)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    for p in train_paths:
        g = cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (150, 150), interpolation=cv2.INTER_AREA)
        # Normalisasi min-max + CLAHE pada referensi latih
        g_norm = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)
        h, _ = np.histogram(g_norm.ravel(), bins=256, range=(0, 256))
        hist_sum += h
    cdf = np.cumsum(hist_sum)
    cdf_norm = cdf / cdf[-1]
    return cdf_norm


def match_hist_to_cdf(img_gray, ref_cdf):
    h, _ = np.histogram(img_gray.ravel(), bins=256, range=(0, 256))
    src_cdf = np.cumsum(h) / max(img_gray.size, 1)
    lut = np.interp(src_cdf, ref_cdf, np.arange(256)).astype(np.uint8)
    return cv2.LUT(img_gray, lut)


def extract_24_and_6(img_q, ng):
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    g = graycomatrix(img_q, distances=[1], angles=angles, levels=ng, symmetric=True, normed=True)
    props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
    f24 = np.concatenate([graycoprops(g, p).ravel() for p in props])  # 6*4 = 24
    f6 = np.array([graycoprops(g, p).mean() for p in props])          # 6
    f5 = np.delete(f6, 3)  # tanpa energy (indeks 3)
    return f24, f6, f5


def run_c05(df):
    print("\n=== [C05] Ablasi 27 Kombinasi Bebas Kebocoran (Ortiz Ref Eksklusif di Sub-Train) ===")
    t0 = time.time()
    tv_mask = df['split'].isin(['train', 'val']).values
    tv_indices = np.where(tv_mask)[0]
    te_indices = np.where(~tv_mask)[0]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tv_df = df.iloc[tv_indices].reset_index(drop=True)
    folds = list(sgkf.split(tv_df, tv_df['label'], tv_df['patient_id']))
    tr0, va0 = folds[0]

    cache_path = os.path.join(OUT_DIR, 'c05_ablation_features_cache.npz')
    modes = ['basic', 'clahe', 'ortiz']
    ngs = [32, 64, 256]

    if os.path.exists(cache_path):
        print(f"Loading cached ablation features from {cache_path}")
        npz = np.load(cache_path)
        feat_dict = {k: npz[k] for k in npz.files}
    else:
        sub_train_paths = tv_df.iloc[tr0]['abs_path'].tolist()
        print(f"Building Ortiz reference histogram STRICTLY from P2 sub-train ({len(sub_train_paths)} imgs)...")
        ref_cdf = compute_ortiz_ref_cdf(sub_train_paths)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        n_all = len(df)
        feat_dict = {}
        for m in modes:
            for ng in ngs:
                feat_dict[f"{m}_{ng}_GLCM-24"] = np.zeros((n_all, 24), dtype=np.float32)
                feat_dict[f"{m}_{ng}_GLCM-6"] = np.zeros((n_all, 6), dtype=np.float32)
                feat_dict[f"{m}_{ng}_GLCM-5"] = np.zeros((n_all, 5), dtype=np.float32)

        for idx, p in enumerate(df['abs_path'].values):
            raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            b = cv2.resize(raw, (150, 150), interpolation=cv2.INTER_AREA)
            c = clahe.apply(b)
            # Ortiz pipeline: min-max stretch + hist match to train-only ref + CLAHE
            b_mm = cv2.normalize(b, None, 0, 255, cv2.NORM_MINMAX)
            o_hm = match_hist_to_cdf(b_mm, ref_cdf)
            o = clahe.apply(o_hm)

            for m, img_m in [('basic', b), ('clahe', c), ('ortiz', o)]:
                for ng in ngs:
                    if ng == 256:
                        iq = img_m
                    elif ng == 64:
                        iq = (img_m // 4).astype(np.uint8)
                    else:
                        iq = (img_m // 8).astype(np.uint8)
                    f24, f6, f5 = extract_24_and_6(iq, ng)
                    feat_dict[f"{m}_{ng}_GLCM-24"][idx] = f24
                    feat_dict[f"{m}_{ng}_GLCM-6"][idx] = f6
                    feat_dict[f"{m}_{ng}_GLCM-5"][idx] = f5

        np.savez_compressed(cache_path, **feat_dict)
        print(f"Extracted and cached all 27 feature sets in {time.time()-t0:.2f}s")

    y_tv = tv_df['label'].values
    y_te = df.iloc[te_indices]['label'].values

    rows = []
    for m in modes:
        for ng in ngs:
            for var in ['GLCM-5', 'GLCM-6', 'GLCM-24']:
                key = f"{m}_{ng}_{var}"
                X_all = feat_dict[key].astype(np.float64)
                X_tv = X_all[tv_indices]
                X_te = X_all[te_indices]

                # 5-fold Grouped CV on 5,232 train+val
                cv_acc, cv_f1, cv_spe, cv_bal, cv_mcc = [], [], [], [], []
                for f_tr, f_va in folds:
                    clf = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', cache_size=300, probability=False, random_state=42))])
                    clf.fit(X_tv[f_tr], y_tv[f_tr])
                    pf = clf.predict(X_tv[f_va])
                    mf = calc_metrics(y_tv[f_va], pf)
                    cv_acc.append(mf['Acc']); cv_f1.append(mf['F1']); cv_spe.append(mf['Spe']); cv_bal.append(mf['BalAcc']); cv_mcc.append(mf['MCC'])

                # Fixed Val (Fold 0)
                clf_v = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', cache_size=300, probability=False, random_state=42))])
                clf_v.fit(X_tv[tr0], y_tv[tr0])
                mv = calc_metrics(y_tv[va0], clf_v.predict(X_tv[va0]))

                # Official Test (refit on full 5,232)
                clf_t = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', cache_size=300, probability=False, random_state=42))])
                clf_t.fit(X_tv, y_tv)
                mt = calc_metrics(y_te, clf_t.predict(X_te))

                rows.append({
                    'Konfigurasi': key,
                    'Pra_Pengolahan': m,
                    'Ng': ng,
                    'Varian_Fitur': var,
                    'Dimensi': X_all.shape[1],
                    'CV5_Acc_Mean (%)': round(float(np.mean(cv_acc)), 2),
                    'CV5_F1_Mean (%)': round(float(np.mean(cv_f1)), 2),
                    'CV5_Spe_Mean (%)': round(float(np.mean(cv_spe)), 2),
                    'CV5_BalAcc_Mean (%)': round(float(np.mean(cv_bal)), 2),
                    'CV5_MCC_Mean': round(float(np.mean(cv_mcc)), 4),
                    'Val_Acc (%)': round(mv['Acc'], 2),
                    'Val_F1 (%)': round(mv['F1'], 2),
                    'Val_Spe (%)': round(mv['Spe'], 2),
                    'Val_MCC': round(mv['MCC'], 4),
                    'Test_Acc (%)': round(mt['Acc'], 2),
                    'Test_F1 (%)': round(mt['F1'], 2),
                    'Test_Spe (%)': round(mt['Spe'], 2),
                    'Test_BalAcc (%)': round(mt['BalAcc'], 2),
                    'Test_MCC': round(mt['MCC'], 4),
                    'Gap_Val_Minus_Test_Acc (pp)': round(mv['Acc'] - mt['Acc'], 2),
                })

    df_c05 = pd.DataFrame(rows)
    df_c05['Rank_CV5_F1'] = df_c05['CV5_F1_Mean (%)'].rank(ascending=False, method='min').astype(int)
    df_c05['Rank_CV5_MCC'] = df_c05['CV5_MCC_Mean'].rank(ascending=False, method='min').astype(int)
    df_c05['Rank_CV5_BalAcc'] = df_c05['CV5_BalAcc_Mean (%)'].rank(ascending=False, method='min').astype(int)
    df_c05 = df_c05.sort_values(['Rank_CV5_MCC', 'Rank_CV5_F1']).reset_index(drop=True)
    df_c05.to_csv(os.path.join(OUT_DIR, 'c05_ablation_27_leakage_free.csv'), index=False)

    print("--- Top 10 by CV5 MCC (Leakage-Free Ortiz Ref) ---")
    print(df_c05.head(10)[['Konfigurasi', 'CV5_F1_Mean (%)', 'CV5_MCC_Mean', 'CV5_BalAcc_Mean (%)', 'Test_Acc (%)', 'Test_F1 (%)', 'Test_Spe (%)', 'Test_MCC']].to_string(index=False))
    print("--- Bottom 5 (GLCM-24 Overfitting) ---")
    print(df_c05[df_c05['Varian_Fitur'] == 'GLCM-24'].head(5)[['Konfigurasi', 'Val_F1 (%)', 'Val_Spe (%)', 'Test_Acc (%)', 'Test_Spe (%)', 'Test_MCC']].to_string(index=False))
    print(f"C05 done in {time.time()-t0:.2f}s")
    return df_c05


# ==============================================================================
# C06b & C07: Spesifisitas pada Recall Tetap + Bootstrap CI (Image & Patient-Cluster)
# ==============================================================================
def get_p2_models_probs(df):
    tv = df[df['split'].isin(['train', 'val'])].reset_index(drop=True)
    te = df[df['split'] == 'test'].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(sgkf.split(tv, tv['label'], tv['patient_id']))

    X_tr, y_tr = tv.iloc[tr_idx][FEAT_COLS].values, tv.iloc[tr_idx]['label'].values
    X_va, y_va = tv.iloc[va_idx][FEAT_COLS].values, tv.iloc[va_idx]['label'].values
    X_full, y_full = tv[FEAT_COLS].values, tv['label'].values
    X_te, y_te = te[FEAT_COLS].values, te['label'].values

    def make_11_models():
        svm = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', cache_size=300, probability=True, random_state=42))])
        svm_bal = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', class_weight='balanced', cache_size=300, probability=True, random_state=42))])
        rf = Pipeline([('s', StandardScaler()), ('m', RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1))])
        knn = Pipeline([('s', StandardScaler()), ('m', KNeighborsClassifier(n_neighbors=11))])
        lr = Pipeline([('s', StandardScaler()), ('m', LogisticRegression(C=1.0, max_iter=1000, random_state=42))])
        hgb = Pipeline([('s', StandardScaler()), ('m', HistGradientBoostingClassifier(max_depth=None, learning_rate=0.05, max_iter=200, random_state=42))])
        v3 = VotingClassifier([('svm', svm), ('rf', rf), ('knn', knn)], voting='soft')
        v5 = VotingClassifier([('svm', svm), ('rf', rf), ('knn', knn), ('lr', lr), ('hgb', hgb)], voting='soft')
        svm_def = Pipeline([('s', StandardScaler()), ('m', SVC(C=1.0, kernel='linear', cache_size=300, probability=True, random_state=42))])
        rf_def = Pipeline([('s', StandardScaler()), ('m', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))])
        knn_def = Pipeline([('s', StandardScaler()), ('m', KNeighborsClassifier(n_neighbors=65))])
        return [
            ('SVM Tuned (RBF, C=100)', svm),
            ("SVM Tuned (class_weight='balanced')", svm_bal),
            ('Random Forest Tuned (n=300)', rf),
            ('KNN Tuned (k=11)', knn),
            ('Logistic Regression (C=1.0)', lr),
            ('HistGradientBoosting (d=None)', hgb),
            ('Soft Voting (3 Model: SVM+RF+KNN)', v3),
            ('Expanded Soft Voting (5 Model)', v5),
            ('SVM Default [15] (Linear, C=1)', svm_def),
            ('RF Default [15] (n=100)', rf_def),
            ('KNN Default [15] (k=65)', knn_def),
        ]

    # Fit on sub-train (4,185) -> Val (1,047) & Sub-Test (624); and fit on full train+val (5,232) -> Official Test (624)
    res = {}
    for (mname, clf_sub), (_, clf_full) in zip(make_11_models(), make_11_models()):
        clf_sub.fit(X_tr, y_tr)
        clf_full.fit(X_full, y_full)
        res[mname] = {
            'y_va': y_va,
            'p_va': clf_sub.predict_proba(X_va)[:, 1],
            'y_te': y_te,
            'p_te_sub': clf_sub.predict_proba(X_te)[:, 1],
            'p_te_full': clf_full.predict_proba(X_te)[:, 1],
            'pred_te_full': clf_full.predict(X_te),
            'te_pids': te['patient_id'].values,
        }
    return res


def run_c06(model_res):
    print("\n=== [C06b] Spesifisitas pada Recall Tetap (85%, 90%, 95%) ===")
    targets = [0.85, 0.90, 0.95]
    main_8 = list(model_res.keys())[:8]
    rows = []

    for mname in main_8:
        d = model_res[mname]
        y_va, p_va = d['y_va'], d['p_va']
        y_te, p_te_sub, p_te_full = d['y_te'], d['p_te_sub'], d['p_te_full']

        # Calibrated threshold on Val (highest T* s.t. Val Recall >= target)
        fpr_v, tpr_v, thr_v = roc_curve(y_va, p_va)
        # Empirical Test ROC operating point on Official Test (full refit)
        fpr_t, tpr_t, thr_t = roc_curve(y_te, p_te_full)

        for tgt in targets:
            idx_v = np.where(tpr_v >= tgt)[0]
            t_star = float(thr_v[idx_v[0]]) if len(idx_v) > 0 else 0.0
            t_star = min(max(t_star, 0.0), 1.0)

            # Frozen threshold T* applied to sub-train-fitted Test (leakage-free calibration) AND full-fitted Test
            pred_sub = (p_te_sub >= t_star).astype(int)
            m_sub = calc_metrics(y_te, pred_sub)

            pred_full_t = (p_te_full >= t_star).astype(int)
            m_ft = calc_metrics(y_te, pred_full_t)

            # Empirical Test ROC operating point at exact Recall >= target
            idx_t = np.where(tpr_t >= tgt)[0]
            spe_emp_roc = (1.0 - float(fpr_t[idx_t[0]])) * 100.0 if len(idx_t) > 0 else 0.0
            rec_emp_roc = float(tpr_t[idx_t[0]]) * 100.0 if len(idx_t) > 0 else 0.0
            thr_emp_roc = float(thr_t[idx_t[0]]) if len(idx_t) > 0 else 0.0

            rows.append({
                'Model': mname,
                'Target_Recall (%)': int(round(tgt * 100)),
                'T_Star_Calibrated_Val': round(t_star, 4),
                'ValFrozen_Sub_Rec (%)': round(m_sub['Rec'], 2),
                'ValFrozen_Sub_Spe (%)': round(m_sub['Spe'], 2),
                'ValFrozen_Sub_MCC': round(m_sub['MCC'], 4),
                'ValFrozen_Full_Rec (%)': round(m_ft['Rec'], 2),
                'ValFrozen_Full_Spe (%)': round(m_ft['Spe'], 2),
                'ValFrozen_Full_MCC': round(m_ft['MCC'], 4),
                'Test_ROC_Thr': round(thr_emp_roc, 4),
                'Test_ROC_Rec (%)': round(rec_emp_roc, 2),
                'Test_ROC_Spe (%)': round(spe_emp_roc, 2),
            })

    df_c06 = pd.DataFrame(rows)
    df_c06.to_csv(os.path.join(OUT_DIR, 'c06_specificity_at_fixed_recall.csv'), index=False)

    # Plot C06 chart (Empirical Test ROC Specificity at Fixed Recall + Frozen Val-Calibrated at 90%)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    short_names = [
        m.replace(' (RBF, C=100)', '').replace(' (3 Model: SVM+RF+KNN)', ' (3M)')
         .replace(' (n=300)', '').replace(' (k=11)', '').replace(" (class_weight='balanced')", ' (Bal)')
        for m in main_8
    ]
    x = np.arange(len(main_8))
    w = 0.26
    for idx_t, (tgt_pct, col) in enumerate([(85, '#2b5c8f'), (90, '#2ca02c'), (95, '#e26d2d')]):
        sub = df_c06[df_c06['Target_Recall (%)'] == tgt_pct]
        vals = sub['Test_ROC_Spe (%)'].values
        ax1.bar(x + (idx_t - 1) * w, vals, w, color=col, label=f'Recall ≥ {tgt_pct}%')
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=28, ha='right', fontsize=8.5)
    ax1.set_ylabel('Specificity (%) pada Uji Resmi P2')
    ax1.set_title('(a) Specificity pada Titik Operasi ROC Uji Resmi P2')
    ax1.set_ylim(0, 85)
    ax1.legend(loc='upper right', fontsize=8.5)
    ax1.grid(axis='y', alpha=0.3)

    # Panel (b): Frozen threshold T* at Target Recall >= 90%
    sub90 = df_c06[df_c06['Target_Recall (%)'] == 90]
    w2 = 0.35
    ax2.bar(x - w2 / 2, sub90['ValFrozen_Full_Rec (%)'].values, w2, color='#1f77b4', label='Recall Terobservasi (%)')
    ax2.bar(x + w2 / 2, sub90['ValFrozen_Full_Spe (%)'].values, w2, color='#ff7f0e', label='Specificity Terobservasi (%)')
    ax2.axhline(90, color='#1f77b4', ls=':', lw=1.2, label='Target Recall 90%')
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=28, ha='right', fontsize=8.5)
    ax2.set_ylabel('Nilai Metrik (%) pada Uji Resmi P2')
    ax2.set_title('(b) Evaluasi Frozen Threshold T* (Dikalibrasi Val ≥ 90%)')
    ax2.set_ylim(0, 105)
    ax2.legend(loc='lower right', fontsize=8)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    p_c06 = os.path.join(OUT_DIR, 'fig_c06_specificity_at_fixed_recall.png')
    plt.savefig(p_c06, dpi=300, bbox_inches='tight')
    plt.close()

    print("--- Specificity at Fixed Recall 90% (Uji Resmi P2) ---")
    print(df_c06[df_c06['Target_Recall (%)'] == 90][['Model', 'T_Star_Calibrated_Val', 'ValFrozen_Full_Rec (%)', 'ValFrozen_Full_Spe (%)', 'Test_ROC_Rec (%)', 'Test_ROC_Spe (%)']].to_string(index=False))
    return df_c06


def run_c07(model_res):
    print("\n=== [C07] Bootstrap 95% CI untuk MCC & Spesifisitas (Image-Level vs Patient-Cluster) ===")
    t0 = time.time()
    rng_img = np.random.default_rng(42)
    rng_pat = np.random.default_rng(42)

    sample_d = next(iter(model_res.values()))
    y_te = sample_d['y_te']
    te_pids = sample_d['te_pids']
    n = len(y_te)

    # Pre-generate 1,000 image-level bootstrap indices
    img_boots = [rng_img.integers(0, n, size=n) for _ in range(1000)]

    # Pre-generate 1,000 patient-cluster bootstrap indices (resampling 427 unique test patients)
    unique_pids = np.unique(te_pids)
    pid_to_indices = {pid: np.where(te_pids == pid)[0] for pid in unique_pids}
    n_pids = len(unique_pids)
    pat_boots = []
    for _ in range(1000):
        sampled_pids = rng_pat.choice(unique_pids, size=n_pids, replace=True)
        idx_concat = np.concatenate([pid_to_indices[pid] for pid in sampled_pids])
        pat_boots.append(idx_concat)

    rows = []
    for mname, d in model_res.items():
        yp = d['pred_te_full']
        ypr = d['p_te_full']
        pt = calc_metrics(y_te, yp, ypr)

        for boot_type, boot_list in [('Image_Level_1000x', img_boots), ('Patient_Cluster_1000x', pat_boots)]:
            mccs, spes, recs, accs, f1s, bals, aucs, aps = [], [], [], [], [], [], [], []
            for b_idx in boot_list:
                yt_b = y_te[b_idx]
                yp_b = yp[b_idx]
                ypr_b = ypr[b_idx]
                tn, fp, fn, tp = confusion_matrix(yt_b, yp_b, labels=[0, 1]).ravel()
                spe_b = tn / (tn + fp) * 100.0 if (tn + fp) > 0 else 0.0
                rec_b = tp / (tp + fn) * 100.0 if (tp + fn) > 0 else 0.0
                acc_b = (tp + tn) / len(yt_b) * 100.0
                f1_b = 2 * tp / (2 * tp + fp + fn) * 100.0 if (2 * tp + fp + fn) > 0 else 0.0
                bal_b = (rec_b + spe_b) / 2.0
                mcc_b = float(matthews_corrcoef(yt_b, yp_b))
                mccs.append(mcc_b); spes.append(spe_b); recs.append(rec_b); accs.append(acc_b); f1s.append(f1_b); bals.append(bal_b)
                if len(np.unique(yt_b)) == 2:
                    aucs.append(float(roc_auc_score(yt_b, ypr_b)))
                    aps.append(float(average_precision_score(yt_b, ypr_b)))

            def ci_str(vals, dec=2):
                lo, hi = np.percentile(vals, [2.5, 97.5])
                return f"[{lo:.{dec}f}, {hi:.{dec}f}]"

            rows.append({
                'Model': mname,
                'Bootstrap_Scheme': boot_type,
                'MCC_Point': round(pt['MCC'], 4),
                'MCC_95%_CI': ci_str(mccs, 4),
                'Specificity_Point (%)': round(pt['Spe'], 2),
                'Specificity_95%_CI': ci_str(spes, 2),
                'Recall_Point (%)': round(pt['Rec'], 2),
                'Recall_95%_CI': ci_str(recs, 2),
                'Accuracy_Point (%)': round(pt['Acc'], 2),
                'Accuracy_95%_CI': ci_str(accs, 2),
                'F1_Point (%)': round(pt['F1'], 2),
                'F1_95%_CI': ci_str(f1s, 2),
                'BalAcc_Point (%)': round(pt['BalAcc'], 2),
                'BalAcc_95%_CI': ci_str(bals, 2),
                'ROC_AUC_95%_CI': ci_str(aucs, 4),
                'PR_AUC_95%_CI': ci_str(aps, 4),
            })

    df_c07 = pd.DataFrame(rows)
    df_c07.to_csv(os.path.join(OUT_DIR, 'c07_bootstrap_ci_mcc_specificity.csv'), index=False)
    print(df_c07[df_c07['Bootstrap_Scheme'] == 'Patient_Cluster_1000x'][['Model', 'MCC_Point', 'MCC_95%_CI', 'Specificity_Point (%)', 'Specificity_95%_CI', 'F1_Point (%)', 'F1_95%_CI']].to_string(index=False))
    print(f"C07 done in {time.time()-t0:.2f}s")
    return df_c07


# ==============================================================================
# C09b: Perluasan Grid + 4 Metrik Seleksi Alternatif (F1, MCC, BalAcc, ROC-AUC)
# ==============================================================================
def run_c09(df):
    print("\n=== [C09b] Perbandingan 4 Metrik Seleksi Hiperparameter pada Grid Diperluas ===")
    t0 = time.time()
    tv = df[df['split'].isin(['train', 'val'])].reset_index(drop=True)
    te = df[df['split'] == 'test'].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(tv, tv['label'], tv['patient_id']))

    X_tv, y_tv = tv[FEAT_COLS].values, tv['label'].values
    X_te, y_te = te[FEAT_COLS].values, te['label'].values

    candidates = []
    # SVM RBF expanded grid
    for cw in [None, 'balanced']:
        for C_val in [0.1, 1, 10, 100, 300, 1000, 3000]:
            for gam in ['scale', 'auto', 0.1]:
                candidates.append(('SVM', f"RBF C={C_val}, gamma={gam}, cw={cw}", lambda c=C_val, g=gam, w=cw: Pipeline([('s', StandardScaler()), ('m', SVC(C=c, kernel='rbf', gamma=g, class_weight=w, cache_size=300, probability=False, random_state=42))]), True))

    # Random Forest expanded grid
    for cw in [None, 'balanced']:
        for ne in [100, 300]:
            for md in [None, 10, 20]:
                for msl in [1, 2, 4]:
                    candidates.append(('Random Forest', f"n={ne}, md={md}, msl={msl}, cw={cw}", lambda n_=ne, d_=md, l_=msl, w=cw: Pipeline([('s', StandardScaler()), ('m', RandomForestClassifier(n_estimators=n_, max_depth=d_, min_samples_leaf=l_, class_weight=w, random_state=42, n_jobs=-1))]), False))

    # KNN expanded grid
    for k in [5, 11, 25, 45, 65]:
        for wt in ['uniform', 'distance']:
            for met in ['euclidean', 'manhattan']:
                candidates.append(('KNN', f"k={k}, weights={wt}, metric={met}", lambda k_=k, w_=wt, m_=met: Pipeline([('s', StandardScaler()), ('m', KNeighborsClassifier(n_neighbors=k_, weights=w_, metric=m_))]), False))

    print(f"Evaluating {len(candidates)} candidate configs across 5-Fold Grouped CV...")
    cv_records = []
    for fam, desc, builder, is_svm in candidates:
        f1s, mccs, bals, aucs = [], [], [], []
        for f_tr, f_va in folds:
            clf = builder()
            clf.fit(X_tv[f_tr], y_tv[f_tr])
            pf = clf.predict(X_tv[f_va])
            sc = clf.decision_function(X_tv[f_va]) if is_svm else clf.predict_proba(X_tv[f_va])[:, 1]
            mf = calc_metrics(y_tv[f_va], pf, sc)
            f1s.append(mf['F1']); mccs.append(mf['MCC']); bals.append(mf['BalAcc']); aucs.append(mf['AUC'])
        cv_records.append({
            'Family': fam,
            'Config': desc,
            'builder': builder,
            'is_svm': is_svm,
            'CV5_F1 (%)': float(np.mean(f1s)),
            'CV5_MCC': float(np.mean(mccs)),
            'CV5_BalAcc (%)': float(np.mean(bals)),
            'CV5_ROC_AUC': float(np.mean(aucs)),
        })

    df_cv = pd.DataFrame(cv_records)
    sel_metrics = [
        ('CV5_F1 (%)', 'F1-Score'),
        ('CV5_MCC', 'MCC'),
        ('CV5_BalAcc (%)', 'Balanced Accuracy'),
        ('CV5_ROC_AUC', 'ROC-AUC'),
    ]

    out_rows = []
    for fam in ['SVM', 'Random Forest', 'KNN', 'Keseluruhan (Best Across Families)']:
        sub = df_cv if fam.startswith('Keseluruhan') else df_cv[df_cv['Family'] == fam]
        for col, sel_lbl in sel_metrics:
            win = sub.sort_values(col, ascending=False).iloc[0]
            clf = win['builder']()
            clf.fit(X_tv, y_tv)
            pt = clf.predict(X_te)
            sc_t = clf.decision_function(X_te) if win['is_svm'] else clf.predict_proba(X_te)[:, 1]
            mt = calc_metrics(y_te, pt, sc_t)
            out_rows.append({
                'Keluarga_Model': fam,
                'Metrik_Seleksi_CV5': sel_lbl,
                'Pemenang_Konfigurasi': f"[{win['Family']}] {win['Config']}",
                'CV5_F1 (%)': round(win['CV5_F1 (%)'], 2),
                'CV5_MCC': round(win['CV5_MCC'], 4),
                'CV5_BalAcc (%)': round(win['CV5_BalAcc (%)'], 2),
                'CV5_ROC_AUC': round(win['CV5_ROC_AUC'], 4),
                'Test_Acc (%)': round(mt['Acc'], 2),
                'Test_Rec (%)': round(mt['Rec'], 2),
                'Test_Spe (%)': round(mt['Spe'], 2),
                'Test_F1 (%)': round(mt['F1'], 2),
                'Test_BalAcc (%)': round(mt['BalAcc'], 2),
                'Test_MCC': round(mt['MCC'], 4),
                'Test_ROC_AUC': round(mt['AUC'], 4),
            })

    df_c09 = pd.DataFrame(out_rows)
    df_c09.to_csv(os.path.join(OUT_DIR, 'c09_selection_metric_comparison.csv'), index=False)
    print(df_c09[['Keluarga_Model', 'Metrik_Seleksi_CV5', 'Pemenang_Konfigurasi', 'Test_Acc (%)', 'Test_Spe (%)', 'Test_F1 (%)', 'Test_MCC']].to_string(index=False))
    print(f"C09 done in {time.time()-t0:.2f}s")
    return df_c09


# ==============================================================================
# C10: Pengukuran Latensi batch=1 (>= 100 -> 200 pengulangan pada citra nyata)
# ==============================================================================
def run_c10(df):
    print("\n=== [C10] Pengukuran Latensi batch=1 (200 Pengulangan pada Citra Nyata) ===")
    te = df[df['split'] == 'test'].reset_index(drop=True)
    tv = df[df['split'].isin(['train', 'val'])].reset_index(drop=True)
    rng = np.random.default_rng(42)
    sample_paths = rng.choice(te['abs_path'].values, size=200, replace=False)

    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']

    # Warm-up 20 images
    preproc_ms, glcm_ms = [], []
    feats_200 = []
    for i in range(20):
        g = cv2.resize(cv2.imread(sample_paths[i], cv2.IMREAD_GRAYSCALE), (150, 150), interpolation=cv2.INTER_AREA)
        gl = graycomatrix(g, distances=[1], angles=angles, levels=256, symmetric=True, normed=True)
        _ = [graycoprops(gl, p).mean() for p in props]

    # Measured 200 repeats
    for p in sample_paths:
        t_a = time.perf_counter()
        raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        res = cv2.resize(raw, (150, 150), interpolation=cv2.INTER_AREA)
        t_b = time.perf_counter()
        gl = graycomatrix(res, distances=[1], angles=angles, levels=256, symmetric=True, normed=True)
        vec = np.array([[graycoprops(gl, pr).mean() for pr in props]], dtype=np.float64)
        t_c = time.perf_counter()
        preproc_ms.append((t_b - t_a) * 1000.0)
        glcm_ms.append((t_c - t_b) * 1000.0)
        feats_200.append(vec)

    # Fit 8 models on full train+val (note: RF single-thread n_jobs=1 for deterministic single-request latency)
    X_full, y_full = tv[FEAT_COLS].values, tv['label'].values
    svm = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', probability=True, random_state=42))])
    svm_bal = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', class_weight='balanced', probability=True, random_state=42))])
    rf = Pipeline([('s', StandardScaler()), ('m', RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=1))])
    knn = Pipeline([('s', StandardScaler()), ('m', KNeighborsClassifier(n_neighbors=11, n_jobs=1))])
    lr = Pipeline([('s', StandardScaler()), ('m', LogisticRegression(C=1.0, max_iter=1000, random_state=42))])
    hgb = Pipeline([('s', StandardScaler()), ('m', HistGradientBoostingClassifier(max_depth=None, learning_rate=0.05, max_iter=200, random_state=42))])
    v3 = VotingClassifier([('svm', svm), ('rf', rf), ('knn', knn)], voting='soft')
    v5 = VotingClassifier([('svm', svm), ('rf', rf), ('knn', knn), ('lr', lr), ('hgb', hgb)], voting='soft')

    models_list = [
        ('SVM Tuned (RBF, C=100)', svm),
        ("SVM Tuned (class_weight='balanced')", svm_bal),
        ('Random Forest Tuned (n=300)', rf),
        ('KNN Tuned (k=11)', knn),
        ('Logistic Regression (C=1.0)', lr),
        ('HistGradientBoosting (d=None)', hgb),
        ('Soft Voting (3 Model: SVM+RF+KNN)', v3),
        ('Expanded Soft Voting (5 Model)', v5),
    ]

    hw_info = f"{platform.system()} {platform.machine()} | Python {platform.python_version()}"
    rows = []

    def add_stat_row(tahap, arr_ms):
        a = np.array(arr_ms)
        rows.append({
            'Tahap / Model': tahap,
            'N_Repeats': len(a),
            'Mean (ms)': round(float(a.mean()), 4),
            'SD (ms)': round(float(a.std(ddof=1)), 4),
            'Median (ms)': round(float(np.median(a)), 4),
            'IQR (ms)': round(float(np.percentile(a, 75) - np.percentile(a, 25)), 4),
            'P95 (ms)': round(float(np.percentile(a, 95)), 4),
            'Lingkungan': hw_info,
        })

    add_stat_row('1. Pra-pengolahan (Load Grayscale + Resize 150x150)', preproc_ms)
    add_stat_row('2. Ekstraksi GLCM-6 (Ng=256, 4 sudut)', glcm_ms)
    ext_total = np.array(preproc_ms) + np.array(glcm_ms)
    add_stat_row('3. Total Pra-pengolahan + Ekstraksi GLCM-6', ext_total)

    for mname, clf in models_list:
        clf.fit(X_full, y_full)
        for j in range(20):
            _ = clf.predict_proba(feats_200[j])
        inf_ms = []
        for vec in feats_200:
            t0 = time.perf_counter()
            _ = clf.predict_proba(vec)
            t1 = time.perf_counter()
            inf_ms.append((t1 - t0) * 1000.0)
        add_stat_row(f"4. Inferensi Model Only: {mname}", inf_ms)
        add_stat_row(f"5. End-to-End Total: {mname}", ext_total + np.array(inf_ms))

    df_c10 = pd.DataFrame(rows)
    df_c10.to_csv(os.path.join(OUT_DIR, 'c10_latency_200_repeats.csv'), index=False)
    print(df_c10[['Tahap / Model', 'N_Repeats', 'Mean (ms)', 'SD (ms)', 'Median (ms)', 'P95 (ms)']].to_string(index=False))
    return df_c10


def main():
    t_all = time.time()
    df = pd.read_csv(os.path.join(OUT_DIR, 'glcm_features_150x150.csv'))
    assert len(df) == 5856

    run_c01(df)
    run_c03b()
    run_c04(df)
    run_c05(df)

    model_res = get_p2_models_probs(df)
    run_c06(model_res)
    run_c07(model_res)
    run_c09(df)
    run_c10(df)

    print(f"\n=== SELURUH CHECKLIST EKSPERIMEN (C01-C10) SELESAI dalam {time.time()-t_all:.2f}s ===")


if __name__ == '__main__':
    main()
