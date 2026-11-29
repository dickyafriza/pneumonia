"""
Eksperimen Tambahan Revisi Jurnal SISTEMASI (E1, E2, E3, E5, E7, E9, E10, #35)
Seluruh keluaran disimpan di folder terpisah `experiments_revisi/` agar artefak model
Streamlit (.pkl) dan naskah/suplemen lama tidak tertimpa.
"""

import os
import re
import time
import zipfile
import warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim_fn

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
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    brier_score_loss,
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


def compute_metrics(y_true, y_pred, y_prob=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y_true) * 100.0
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    spe = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
    npv = (tn / (tn + fn) * 100.0) if (tn + fn) > 0 else 0.0
    f1 = (2 * tp / (2 * tp + fp + fn) * 100.0) if (2 * tp + fp + fn) > 0 else 0.0
    bal = (rec + spe) / 2.0
    mcc = matthews_corrcoef(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan
    ap = average_precision_score(y_true, y_prob) if y_prob is not None else np.nan
    return {
        'Accuracy (%)': round(acc, 2),
        'Precision/PPV (%)': round(prec, 2),
        'Recall/Sen (%)': round(rec, 2),
        'Specificity (%)': round(spe, 2),
        'NPV (%)': round(npv, 2),
        'F1-Score (%)': round(f1, 2),
        'Balanced Accuracy (%)': round(bal, 2),
        'MCC': round(float(mcc), 4),
        'ROC-AUC': round(float(auc), 4) if not np.isnan(auc) else np.nan,
        'PR-AUC': round(float(ap), 4) if not np.isnan(ap) else np.nan,
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
    }


def compute_ece_mce(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b1 == 1.0:
            mask = (y_prob >= b0) & (y_prob <= b1)
        else:
            mask = (y_prob >= b0) & (y_prob < b1)
        cnt = mask.sum()
        if cnt > 0:
            acc_bin = y_true[mask].mean()
            conf_bin = y_prob[mask].mean()
            diff = abs(acc_bin - conf_bin)
            ece += (cnt / n) * diff
            if diff > mce:
                mce = diff
    return float(ece), float(mce)


def load_img_150(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (150, 150), interpolation=cv2.INTER_AREA)


# ==============================================================================
# E1: Verifikasi pHash & SSIM (Seluruh 5.856 citra)
# ==============================================================================
def run_e1(df):
    print("\n=== [E1] Menjalankan Verifikasi pHash & SSIM ===")
    t0 = time.time()
    n = len(df)
    hashes = np.array([int(x) for x in df['phash_int']], dtype=np.uint64)
    is_test = (df['split'].values == 'test')
    labels = df['label'].values
    pids = df['patient_id'].values
    shas = df['sha256'].values
    im_nums = df['im_num'].values
    cls_arr = df['cls'].values

    thresholds = [0, 2, 4, 6, 8, 10]
    counts = {
        th: {
            'total': 0, 'cross_split': 0, 'intra_trainval': 0, 'intra_test': 0,
            'cross_class': 0, 'same_pid': 0, 'diff_pid': 0, 'cross_split_diff_pid': 0
        } for th in thresholds
    }

    cross_pairs_dh8 = []
    sha_pairs = []
    normal_im_cross_pairs = []

    for i in range(n - 1):
        xor_arr = hashes[i] ^ hashes[i+1:]
        dists = np.bitwise_count(xor_arr)

        same_sha = (shas[i] == shas[i+1:])
        for off in np.where(same_sha)[0]:
            j = i + 1 + int(off)
            sha_pairs.append((i, j, int(dists[off])))

        # Check NORMAL numeric IM- cross-split match (IM-XXXX vs NORMAL2-IM-XXXX)
        if cls_arr[i] == 'NORMAL':
            m_norm_cross = (cls_arr[i+1:] == 'NORMAL') & (im_nums[i] == im_nums[i+1:]) & (is_test[i] != is_test[i+1:])
            for off in np.where(m_norm_cross)[0]:
                j = i + 1 + int(off)
                normal_im_cross_pairs.append((i, j, int(dists[off])))

        # Filter d <= 10
        idx_10 = np.where(dists <= 10)[0]
        if len(idx_10) == 0:
            continue
        d_sub = dists[idx_10]
        j_sub = i + 1 + idx_10
        same_split_test = is_test[i] & is_test[j_sub]
        same_split_tv = (~is_test[i]) & (~is_test[j_sub])
        cross_sp = (is_test[i] != is_test[j_sub])
        cross_cl = (labels[i] != labels[j_sub])
        same_pid = (pids[i] == pids[j_sub])

        for th in thresholds:
            m = d_sub <= th
            if not np.any(m):
                continue
            counts[th]['total'] += int(np.sum(m))
            counts[th]['cross_split'] += int(np.sum(m & cross_sp))
            counts[th]['intra_trainval'] += int(np.sum(m & same_split_tv))
            counts[th]['intra_test'] += int(np.sum(m & same_split_test))
            counts[th]['cross_class'] += int(np.sum(m & cross_cl))
            counts[th]['same_pid'] += int(np.sum(m & same_pid))
            counts[th]['diff_pid'] += int(np.sum(m & (~same_pid)))
            counts[th]['cross_split_diff_pid'] += int(np.sum(m & cross_sp & (~same_pid)))

        # Store cross-split pairs with d_H <= 8
        m8 = cross_sp & (d_sub <= 8)
        for off_idx in np.where(m8)[0]:
            j = int(j_sub[off_idx])
            dh = int(d_sub[off_idx])
            if is_test[i]:
                cross_pairs_dh8.append((j, i, dh))  # (train_idx, test_idx, dh)
            else:
                cross_pairs_dh8.append((i, j, dh))

    # Cache loaded 150x150 images for fast SSIM
    img_cache = {}
    def get_img(idx):
        if idx not in img_cache:
            img_cache[idx] = load_img_150(df.iloc[idx]['abs_path'])
        return img_cache[idx]

    # SSIM for SHA-256 pairs
    sha_rows = []
    for i, j, dh in sha_pairs:
        s = float(ssim_fn(get_img(i), get_img(j), data_range=255))
        sha_rows.append({
            'file_1': df.iloc[i]['file_path'], 'file_2': df.iloc[j]['file_path'],
            'split_1': df.iloc[i]['split'], 'split_2': df.iloc[j]['split'],
            'cls_1': df.iloc[i]['cls'], 'cls_2': df.iloc[j]['cls'],
            'pid_1': df.iloc[i]['patient_id'], 'pid_2': df.iloc[j]['patient_id'],
            'd_H': dh, 'SSIM_150': round(s, 6)
        })
    df_sha = pd.DataFrame(sha_rows)
    df_sha.to_csv(os.path.join(OUT_DIR, 'e1_sha256_duplicate_pairs.csv'), index=False)

    # SSIM for cross-split near duplicates (all d_H <= 6, or all d_H <= 8 if <= 4000)
    cross_pairs_dh8.sort(key=lambda x: x[2])
    max_ssim_eval = len(cross_pairs_dh8) if len(cross_pairs_dh8) <= 4000 else sum(1 for x in cross_pairs_dh8 if x[2] <= 6)
    max_ssim_eval = max(max_ssim_eval, min(1500, len(cross_pairs_dh8)))
    cross_rows = []
    for tr_i, te_i, dh in cross_pairs_dh8[:max_ssim_eval]:
        s = float(ssim_fn(get_img(tr_i), get_img(te_i), data_range=255))
        cross_rows.append({
            'train_file': df.iloc[tr_i]['file_path'],
            'test_file': df.iloc[te_i]['file_path'],
            'train_cls': df.iloc[tr_i]['cls'],
            'test_cls': df.iloc[te_i]['cls'],
            'train_pid': df.iloc[tr_i]['patient_id'],
            'test_pid': df.iloc[te_i]['patient_id'],
            'same_pid': bool(df.iloc[tr_i]['patient_id'] == df.iloc[te_i]['patient_id']),
            'same_sha256': bool(df.iloc[tr_i]['sha256'] == df.iloc[te_i]['sha256']),
            'd_H': dh,
            'SSIM_150': round(s, 4),
        })
    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(os.path.join(OUT_DIR, 'e1_cross_split_near_duplicates.csv'), index=False)

    # SSIM for NORMAL numeric IM-XXXX cross-split matches
    norm_rows = []
    for i, j, dh in normal_im_cross_pairs:
        s = float(ssim_fn(get_img(i), get_img(j), data_range=255))
        norm_rows.append({
            'file_1': df.iloc[i]['file_path'], 'file_2': df.iloc[j]['file_path'],
            'pid_1': df.iloc[i]['patient_id'], 'pid_2': df.iloc[j]['patient_id'],
            'im_num': df.iloc[i]['im_num'],
            'd_H': dh, 'SSIM_150': round(s, 4)
        })
    df_norm_audit = pd.DataFrame(norm_rows)
    df_norm_audit.to_csv(os.path.join(OUT_DIR, 'e1_normal_prefix_audit.csv'), index=False)

    summary_rows = []
    for th in thresholds:
        c = counts[th]
        summary_rows.append({
            'Threshold_pHash': f"d_H <= {th}" if th > 0 else "d_H == 0",
            'Total_Pairs': c['total'],
            'Intra_TrainVal': c['intra_trainval'],
            'Intra_Test': c['intra_test'],
            'Cross_Split_P2': c['cross_split'],
            'Cross_Split_Diff_PID': c['cross_split_diff_pid'],
            'Same_PID_Pairs': c['same_pid'],
            'Diff_PID_Pairs': c['diff_pid'],
            'Cross_Class_Pairs': c['cross_class'],
        })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(OUT_DIR, 'e1_phash_ssim_summary.csv'), index=False)

    print(df_sum.to_string(index=False))
    print(f"SHA-256 identical pairs: {len(df_sha)} | SSIM min={df_sha['SSIM_150'].min():.4f}, max={df_sha['SSIM_150'].max():.4f}")
    if len(df_cross) > 0:
        hi_ssim = df_cross[df_cross['SSIM_150'] >= 0.85]
        hi_diff_pid = hi_ssim[~hi_ssim['same_pid']]
        print(f"Cross-split d_H<=8 evaluated SSIM ({len(df_cross)} pairs): SSIM>=0.85={len(hi_ssim)}, of which diff_pid={len(hi_diff_pid)}")
    if len(df_norm_audit) > 0:
        print(f"NORMAL IM-XXXX cross-split audit ({len(df_norm_audit)} pairs): min d_H={df_norm_audit['d_H'].min()}, mean d_H={df_norm_audit['d_H'].mean():.2f}, max SSIM={df_norm_audit['SSIM_150'].max():.4f}, mean SSIM={df_norm_audit['SSIM_150'].mean():.4f}")
    print(f"E1 done in {time.time()-t0:.2f}s")
    return df_cross, df_sha, df_norm_audit


# ==============================================================================
# E2: Audit 170 Pasien Overlap P2 + 20 Pasang Visual Montage
# ==============================================================================
def run_e2(df):
    print("\n=== [E2] Menjalankan Audit Overlap P2 (170 Pasien & 20 Pasang) ===")
    t0 = time.time()
    tv = df[df['split'].isin(['train', 'val'])].reset_index(drop=True)
    te = df[df['split'] == 'test'].reset_index(drop=True)

    tv_pneu_pids = set(tv[tv['cls'] == 'PNEUMONIA']['patient_id'])
    te_pneu_pids = set(te[te['cls'] == 'PNEUMONIA']['patient_id'])
    overlap_pids = sorted(tv_pneu_pids & te_pneu_pids)
    ov_test_imgs = te[(te['cls'] == 'PNEUMONIA') & (te['patient_id'].isin(overlap_pids))]
    print(f"Overlapping Pneumonia PIDs: {len(overlap_pids)} / {len(te_pneu_pids)} ({len(overlap_pids)/len(te_pneu_pids)*100:.2f}%)")
    print(f"Overlapping Test Images by PID: {len(ov_test_imgs)} / {len(te)} ({len(ov_test_imgs)/len(te)*100:.2f}%)")

    # Find closest train-test pair per overlapping PID
    img_cache = {}
    def get_img(path):
        if path not in img_cache:
            img_cache[path] = load_img_150(path)
        return img_cache[path]

    all_rows = []
    for pid in overlap_pids:
        tr_sub = tv[tv['patient_id'] == pid]
        te_sub = te[te['patient_id'] == pid]
        best = None
        for _, r_tr in tr_sub.iterrows():
            h1 = np.uint64(int(r_tr['phash_int']))
            for _, r_te in te_sub.iterrows():
                h2 = np.uint64(int(r_te['phash_int']))
                dh = int(np.bitwise_count(h1 ^ h2))
                same_sha = (r_tr['sha256'] == r_te['sha256'])
                # Compute SSIM directly since total intra-PID candidate pairs are small
                s = float(ssim_fn(get_img(r_tr['abs_path']), get_img(r_te['abs_path']), data_range=255))
                cand = {
                    'patient_id': pid,
                    'n_train_imgs': len(tr_sub),
                    'n_test_imgs': len(te_sub),
                    'train_file': r_tr['file_path'],
                    'test_file': r_te['file_path'],
                    'train_abs': r_tr['abs_path'],
                    'test_abs': r_te['abs_path'],
                    'subtype_train': 'bacteria' if 'bacteria' in r_tr['filename'] else 'virus',
                    'subtype_test': 'bacteria' if 'bacteria' in r_te['filename'] else 'virus',
                    'same_sha256': same_sha,
                    'd_H': dh,
                    'SSIM_150': round(s, 4),
                }
                if best is None or (cand['d_H'], -cand['SSIM_150']) < (best['d_H'], -best['SSIM_150']):
                    best = cand
        all_rows.append(best)

    df_170 = pd.DataFrame(all_rows).sort_values(['SSIM_150', 'd_H'], ascending=[False, True]).reset_index(drop=True)
    df_170_save = df_170.drop(columns=['train_abs', 'test_abs'])
    df_170_save.to_csv(os.path.join(OUT_DIR, 'e2_p2_overlap_all170.csv'), index=False)

    # Select 20 pairs evenly stratified across sorted SSIM ranks (4 quartiles * 5)
    idxs = np.linspace(0, len(df_170) - 1, 20, dtype=int)
    df_20 = df_170.iloc[idxs].reset_index(drop=True)
    df_20.drop(columns=['train_abs', 'test_abs']).to_csv(os.path.join(OUT_DIR, 'e2_p2_overlap_20pairs.csv'), index=False)

    # Render 20-pair visual montage (5 rows x 8 cols: 4 pairs per row, each pair = Train | Test)
    fig, axes = plt.subplots(5, 8, figsize=(20, 14.5))
    for k, row in df_20.iterrows():
        r = k // 4
        c = (k % 4) * 2
        img_tr = get_img(row['train_abs'])
        img_te = get_img(row['test_abs'])
        axes[r, c].imshow(img_tr, cmap='gray')
        axes[r, c].set_title(f"{row['patient_id']}\nTrain ({row['subtype_train'][:4]})", fontsize=8, fontweight='bold')
        axes[r, c].axis('off')
        axes[r, c+1].imshow(img_te, cmap='gray')
        axes[r, c+1].set_title(f"dH={row['d_H']} | SSIM={row['SSIM_150']:.3f}\nTest ({row['subtype_test'][:4]})", fontsize=8, color='#1b4f72', fontweight='bold')
        axes[r, c+1].axis('off')

    fig.suptitle(
        'Verifikasi Visual 20 Pasang Tumpang Tindih Pasien (P2 Train+Val vs Test) Lintas Kuartil SSIM & pHash',
        fontsize=13, fontweight='bold', y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig_path = os.path.join(OUT_DIR, 'fig_e2_overlap_20pairs.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"170 PID closest pairs: d_H median={df_170['d_H'].median():.1f}, min={df_170['d_H'].min()}, max={df_170['d_H'].max()} | SSIM mean={df_170['SSIM_150'].mean():.4f}, max={df_170['SSIM_150'].max():.4f}")
    print(f"Saved 20 pairs & visual figure -> {fig_path} in {time.time()-t0:.2f}s")
    return df_170, df_20


# ==============================================================================
# E3: 10-Split P1 & P3 + 100x Prevalence-Matched Subsampling (All Metrics)
# ==============================================================================
def make_p1_split(df, seed):
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tv_idx, te_idx = next(sss1.split(df, df['label']))
    tv_df = df.iloc[tv_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=584/len(tv_df), random_state=seed)
    tr_rel, va_rel = next(sss2.split(tv_df, tv_df['label']))
    return tv_idx[tr_rel], tv_idx[va_rel], te_idx


def make_p3_split(df, seed):
    # Strictly group by patient_id, stratified by patient label
    pat_df = df.groupby('patient_id', as_index=False)['label'].max()
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tv_p, te_p = next(sss1.split(pat_df, pat_df['label']))
    tv_pat_df = pat_df.iloc[tv_p]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.15/0.85, random_state=seed)
    tr_p_rel, va_p_rel = next(sss2.split(tv_pat_df, tv_pat_df['label']))
    tr_pids = set(tv_pat_df.iloc[tr_p_rel]['patient_id'])
    va_pids = set(tv_pat_df.iloc[va_p_rel]['patient_id'])
    te_pids = set(pat_df.iloc[te_p]['patient_id'])
    assert len(tr_pids & te_pids) == 0 and len(va_pids & te_pids) == 0 and len(tr_pids & va_pids) == 0
    tr_idx = np.where(df['patient_id'].isin(tr_pids))[0]
    va_idx = np.where(df['patient_id'].isin(va_pids))[0]
    te_idx = np.where(df['patient_id'].isin(te_pids))[0]
    return tr_idx, va_idx, te_idx


def build_base_models(probability=True):
    svm = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', probability=probability, random_state=42))])
    rf = Pipeline([('s', StandardScaler()), ('m', RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1))])
    knn = Pipeline([('s', StandardScaler()), ('m', KNeighborsClassifier(n_neighbors=11))])
    voting = VotingClassifier([('svm', svm), ('rf', rf), ('knn', knn)], voting='soft')
    return svm, rf, knn, voting


def run_e3(df):
    print("\n=== [E3] Menjalankan 10-Split P1 & P3 + Subsampling 100x ===")
    t0 = time.time()
    seeds = [42, 123, 456, 789, 2026, 101, 202, 303, 404, 505]
    X_all = df[FEAT_COLS].values
    y_all = df['label'].values
    pids_all = df['patient_id'].values

    detail_rows = []
    subsample_preds = {'P1': [], 'P3': []}

    for seed in seeds:
        for proto, splitter in [('P1 (Acak Citra 70:10:20)', make_p1_split), ('P3 (Ketat Pasien 70:15:15)', make_p3_split)]:
            tr_idx, va_idx, te_idx = splitter(df, seed)
            tv_idx = np.concatenate([tr_idx, va_idx])
            leak_pids = len(set(pids_all[tv_idx]) & set(pids_all[te_idx]))
            leak_imgs = int(np.sum(np.isin(pids_all[te_idx], pids_all[tv_idx])))

            svm, _, _, voting = build_base_models(probability=True)
            for mname, clf in [('SVM Tuned (RBF, C=100)', svm), ('Soft Voting Ensemble', voting)]:
                clf.fit(X_all[tv_idx], y_all[tv_idx])
                yp = clf.predict(X_all[te_idx])
                ypr = clf.predict_proba(X_all[te_idx])[:, 1]
                met = compute_metrics(y_all[te_idx], yp, ypr)
                met.update({
                    'Protokol': proto,
                    'Seed': seed,
                    'Model': mname,
                    'N_TrainVal': len(tv_idx),
                    'N_Test': len(te_idx),
                    'Test_Prevalence (%)': round(float(y_all[te_idx].mean()*100), 2),
                    'Patient_Leak_PIDs': leak_pids,
                    'Patient_Leak_Imgs': leak_imgs,
                })
                detail_rows.append(met)
                if mname == 'Soft Voting Ensemble':
                    tag = 'P1' if proto.startswith('P1') else 'P3'
                    subsample_preds[tag].append((seed, y_all[te_idx], yp, ypr))

    df_det = pd.DataFrame(detail_rows)
    df_det.to_csv(os.path.join(OUT_DIR, 'e3_10split_p1_p3_detail.csv'), index=False)

    # Summary across 10 seeds
    metric_cols = ['Accuracy (%)', 'Precision/PPV (%)', 'Recall/Sen (%)', 'Specificity (%)', 'NPV (%)', 'F1-Score (%)', 'Balanced Accuracy (%)', 'MCC', 'ROC-AUC']
    sum_rows = []
    for (proto, mname), g in df_det.groupby(['Protokol', 'Model']):
        row = {'Protokol': proto, 'Model': mname, 'N_Splits': len(g)}
        for col in metric_cols:
            mu, sd = g[col].mean(), g[col].std(ddof=1)
            row[f"{col} Mean ± SD"] = f"{mu:.2f} ± {sd:.2f}" if col not in ('MCC', 'ROC-AUC') else f"{mu:.4f} ± {sd:.4f}"
        sum_rows.append(row)
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(OUT_DIR, 'e3_10split_p1_p3_summary.csv'), index=False)

    # 100x Prevalence-matched subsampling (exact 5:3 = 62.50% ratio, N<=624)
    def run_subsampling(y_t, y_p, n_draws=100, seed_base=42):
        rng = np.random.default_rng(seed_base)
        pos_idx = np.where(y_t == 1)[0]
        neg_idx = np.where(y_t == 0)[0]
        k = min(78, len(neg_idx) // 3, len(pos_idx) // 5)
        n_pos, n_neg = 5 * k, 3 * k
        recs = []
        for _ in range(n_draws):
            s_pos = rng.choice(pos_idx, size=n_pos, replace=False)
            s_neg = rng.choice(neg_idx, size=n_neg, replace=False)
            sel = np.concatenate([s_pos, s_neg])
            recs.append(compute_metrics(y_t[sel], y_p[sel]))
        return pd.DataFrame(recs)

    sub_rows = []
    for tag in ['P1', 'P3']:
        # Single seed=42 (100x)
        _, y_t42, y_p42, _ = subsample_preds[tag][0]
        df_s42 = run_subsampling(y_t42, y_p42, n_draws=100, seed_base=42)
        # Pooled 10 splits x 10 draws = 100
        pooled_dfs = []
        for k_idx, (sd, y_tk, y_pk, _) in enumerate(subsample_preds[tag]):
            pooled_dfs.append(run_subsampling(y_tk, y_pk, n_draws=10, seed_base=1000 + sd))
        df_pool = pd.concat(pooled_dfs, ignore_index=True)

        for label_s, dsub in [(f"{tag} Seed=42 (100x Subsampling 62.5%)", df_s42), (f"{tag} Pooled 10-Split (10x10=100x Subsampling 62.5%)", df_pool)]:
            r = {'Skema Subsampling': label_s, 'N_Draws': len(dsub), 'N_Uji': 624, 'Prevalensi (%)': 62.50}
            for col in ['Accuracy (%)', 'Precision/PPV (%)', 'Recall/Sen (%)', 'Specificity (%)', 'NPV (%)', 'F1-Score (%)', 'Balanced Accuracy (%)', 'MCC']:
                vals = dsub[col].values
                mu, sd = vals.mean(), vals.std(ddof=1)
                lo, hi = np.percentile(vals, [2.5, 97.5])
                if col == 'MCC':
                    r[col] = f"{mu:.4f} ± {sd:.4f} [{lo:.4f}, {hi:.4f}]"
                else:
                    r[col] = f"{mu:.2f} ± {sd:.2f} [{lo:.2f}, {hi:.2f}]"
            sub_rows.append(r)

    df_sub = pd.DataFrame(sub_rows)
    df_sub.to_csv(os.path.join(OUT_DIR, 'e3_subsampling_100x_full_metrics.csv'), index=False)

    print(df_sum[['Protokol', 'Model', 'Accuracy (%) Mean ± SD', 'Recall/Sen (%) Mean ± SD', 'Specificity (%) Mean ± SD', 'F1-Score (%) Mean ± SD', 'Balanced Accuracy (%) Mean ± SD']].to_string(index=False))
    print("\n--- 100x Prevalence-Matched Subsampling (62.5%) ---")
    print(df_sub[['Skema Subsampling', 'Accuracy (%)', 'Recall/Sen (%)', 'Specificity (%)', 'F1-Score (%)', 'Balanced Accuracy (%)']].to_string(index=False))
    print(f"E3 done in {time.time()-t0:.2f}s")
    return df_det, df_sum, df_sub


# ==============================================================================
# E5 & E9: Kurva ROC/PR + Bootstrap CI + Model Tambahan + Kalibrasi (Brier, ECE)
# ==============================================================================
def bootstrap_auc_ap(y_true, y_prob, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs, aps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_prob[idx]
        aucs.append(roc_auc_score(yt, yp))
        aps.append(average_precision_score(yt, yp))
    return (np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)), (np.percentile(aps, 2.5), np.percentile(aps, 97.5))


def run_e5_e9(df):
    print("\n=== [E5 & E9] Menjalankan ROC/PR Curves, Model Tambahan, & Kalibrasi ===")
    t0 = time.time()
    tv = df[df['split'].isin(['train', 'val'])].reset_index(drop=True)
    te = df[df['split'] == 'test'].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(sgkf.split(tv, tv['label'], tv['patient_id']))

    X_tr, y_tr = tv.iloc[tr_idx][FEAT_COLS].values, tv.iloc[tr_idx]['label'].values
    X_va, y_va = tv.iloc[va_idx][FEAT_COLS].values, tv.iloc[va_idx]['label'].values
    X_full, y_full = tv[FEAT_COLS].values, tv['label'].values
    X_te, y_te = te[FEAT_COLS].values, te['label'].values

    # Quick validation selection for LogisticRegression & HistGradientBoosting
    best_lr_c, best_lr_f1 = 1.0, -1
    for c_lr in [0.01, 0.1, 1.0, 10.0, 100.0]:
        lr = Pipeline([('s', StandardScaler()), ('m', LogisticRegression(C=c_lr, max_iter=1000, random_state=42))])
        lr.fit(X_tr, y_tr)
        f1v = f1_score(y_va, lr.predict(X_va))
        if f1v > best_lr_f1:
            best_lr_f1, best_lr_c = f1v, c_lr

    best_hgb_cfg, best_hgb_f1 = {'max_depth': 3, 'learning_rate': 0.05}, -1
    for md in [3, 5, None]:
        for l_rate in [0.05, 0.1]:
            hgb = Pipeline([('s', StandardScaler()), ('m', HistGradientBoostingClassifier(max_depth=md, learning_rate=l_rate, max_iter=200, random_state=42))])
            hgb.fit(X_tr, y_tr)
            f1v = f1_score(y_va, hgb.predict(X_va))
            if f1v > best_hgb_f1:
                best_hgb_f1 = f1v
                best_hgb_cfg = {'max_depth': md, 'learning_rate': l_rate}

    print(f"Tuned extra models on Val(1047): LR C={best_lr_c} (Val F1={best_lr_f1*100:.2f}%), HGB {best_hgb_cfg} (Val F1={best_hgb_f1*100:.2f}%)")

    def make_8_models():
        svm = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', probability=True, random_state=42))])
        svm_bal = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', class_weight='balanced', probability=True, random_state=42))])
        rf = Pipeline([('s', StandardScaler()), ('m', RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1))])
        knn = Pipeline([('s', StandardScaler()), ('m', KNeighborsClassifier(n_neighbors=11))])
        lr = Pipeline([('s', StandardScaler()), ('m', LogisticRegression(C=best_lr_c, max_iter=1000, random_state=42))])
        hgb = Pipeline([('s', StandardScaler()), ('m', HistGradientBoostingClassifier(max_depth=best_hgb_cfg['max_depth'], learning_rate=best_hgb_cfg['learning_rate'], max_iter=200, random_state=42))])
        v3 = VotingClassifier([('svm', svm), ('rf', rf), ('knn', knn)], voting='soft')
        v5 = VotingClassifier([('svm', svm), ('rf', rf), ('knn', knn), ('lr', lr), ('hgb', hgb)], voting='soft')
        return [
            ('SVM Tuned (RBF, C=100)', svm),
            ("SVM Tuned (class_weight='balanced')", svm_bal),
            ('Random Forest Tuned (n=300)', rf),
            ('KNN Tuned (k=11)', knn),
            (f'Logistic Regression (C={best_lr_c})', lr),
            (f"HistGradientBoosting (d={best_hgb_cfg['max_depth']})", hgb),
            ('Soft Voting (3 Model: SVM+RF+KNN)', v3),
            ('Expanded Soft Voting (5 Model)', v5),
        ]

    e9_rows = []
    e5_rows = []
    test_probs_dict = {}

    # Evaluate on Val (fit on sub-train 4,185) and Official Test (fit on full train+val 5,232)
    for split_name, X_fit, y_fit, X_ev, y_ev in [
        ('Validation (N=1047)', X_tr, y_tr, X_va, y_va),
        ('Test_Official_P2 (N=624)', X_full, y_full, X_te, y_te),
    ]:
        models = make_8_models()
        for mname, clf in models:
            clf.fit(X_fit, y_fit)
            yp = clf.predict(X_ev)
            yprob = clf.predict_proba(X_ev)[:, 1]
            met = compute_metrics(y_ev, yp, yprob)
            brier = float(brier_score_loss(y_ev, yprob))
            ece, mce = compute_ece_mce(y_ev, yprob, n_bins=10)
            (auc_lo, auc_hi), (ap_lo, ap_hi) = bootstrap_auc_ap(y_ev, yprob, n_boot=1000, seed=42)
            met.update({
                'Split': split_name,
                'Model': mname,
                'ROC-AUC 95% CI': f"[{auc_lo:.4f}, {auc_hi:.4f}]",
                'PR-AUC 95% CI': f"[{ap_lo:.4f}, {ap_hi:.4f}]",
                'Brier Score': round(brier, 4),
                'ECE (10-bin)': round(ece, 4),
                'MCE (10-bin)': round(mce, 4),
            })
            e9_rows.append(met)
            e5_rows.append({
                'Split': split_name,
                'Model': mname,
                'ROC-AUC': met['ROC-AUC'],
                'ROC-AUC 95% CI': met['ROC-AUC 95% CI'],
                'PR-AUC (AP)': met['PR-AUC'],
                'PR-AUC 95% CI': met['PR-AUC 95% CI'],
                'Accuracy (%)': met['Accuracy (%)'],
                'F1-Score (%)': met['F1-Score (%)'],
            })
            if split_name.startswith('Test'):
                test_probs_dict[mname] = yprob

    df_e9 = pd.DataFrame(e9_rows)
    df_e5 = pd.DataFrame(e5_rows)
    df_e9.to_csv(os.path.join(OUT_DIR, 'e9_models_calibration_metrics.csv'), index=False)
    df_e5.to_csv(os.path.join(OUT_DIR, 'e5_roc_pr_metrics.csv'), index=False)

    # Plot E5: ROC and PR curves on Official P2 Test
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))
    colors = ['#1f77b4', '#17becf', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#d62728', '#000000']
    for (mname, yprob), col in zip(test_probs_dict.items(), colors):
        fpr, tpr, _ = roc_curve(y_te, yprob)
        roc_v = roc_auc_score(y_te, yprob)
        prec_c, rec_c, _ = precision_recall_curve(y_te, yprob)
        ap_v = average_precision_score(y_te, yprob)
        lw = 2.2 if 'Voting' in mname or 'SVM' in mname else 1.5
        ls = '-' if 'Expanded' not in mname else '--'
        short = mname.replace(' (RBF, C=100)', '').replace(' (3 Model: SVM+RF+KNN)', ' (3M)').replace(' (n=300)', '').replace(' (k=11)', '')
        ax1.plot(fpr, tpr, color=col, lw=lw, ls=ls, label=f"{short} (AUC={roc_v:.3f})")
        ax2.plot(rec_c, prec_c, color=col, lw=lw, ls=ls, label=f"{short} (AP={ap_v:.3f})")

    ax1.plot([0, 1], [0, 1], 'k:', alpha=0.5, label='Acak (AUC=0.500)')
    ax1.set_xlabel('False Positive Rate (1 - Spesifisitas)')
    ax1.set_ylabel('True Positive Rate (Recall / Sensitivitas)')
    ax1.set_title('(a) Kurva ROC pada Uji Resmi P2 (N = 624)')
    ax1.legend(loc='lower right', fontsize=8, frameon=True)
    ax1.grid(alpha=0.3)

    ax2.axhline(0.625, color='gray', ls=':', lw=1.2, label='Baseline Prevalensi (0.625)')
    ax2.set_xlabel('Recall (Sensitivitas)')
    ax2.set_ylabel('Precision (PPV)')
    ax2.set_title('(b) Kurva Precision-Recall pada Uji Resmi P2 (N = 624)')
    ax2.set_ylim(0.55, 1.02)
    ax2.legend(loc='lower left', fontsize=8, frameon=True)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    p_e5 = os.path.join(OUT_DIR, 'fig_e5_roc_pr_curves.png')
    plt.savefig(p_e5, dpi=300, bbox_inches='tight')
    plt.close()

    # Plot E9: Calibration Reliability Diagram on Official P2 Test
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    bins = np.linspace(0.0, 1.0, 11)
    for (mname, yprob), col in zip(test_probs_dict.items(), colors):
        brier = brier_score_loss(y_te, yprob)
        ece, _ = compute_ece_mce(y_te, yprob, n_bins=10)
        xs, ys = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (yprob >= b0) & (yprob <= b1 if b1 == 1.0 else yprob < b1)
            if mask.sum() > 0:
                xs.append(yprob[mask].mean())
                ys.append(y_te[mask].mean())
        short = mname.replace(' (RBF, C=100)', '').replace(' (3 Model: SVM+RF+KNN)', ' (3M)').replace(' (n=300)', '').replace(' (k=11)', '')
        ax1.plot(xs, ys, marker='o', markersize=4, lw=1.6, color=col, label=f"{short} (Brier={brier:.3f}, ECE={ece:.3f})")
        ax2.hist(yprob, bins=15, range=(0, 1), histtype='step', lw=1.5, color=col, label=short)

    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.6, label='Kalibrasi Sempurna')
    ax1.set_xlabel('Rata-rata Probabilitas Prediksi')
    ax1.set_ylabel('Fraksi Kelas Positif (Pneumonia)')
    ax1.set_title('(a) Reliability Diagram pada Uji Resmi P2 (10 Bin)')
    ax1.legend(loc='upper left', fontsize=7.5, frameon=True)
    ax1.grid(alpha=0.3)

    ax2.set_xlabel('Probabilitas Prediksi Pneumonia')
    ax2.set_ylabel('Jumlah Sampel Uji')
    ax2.set_title('(b) Distribusi Probabilitas Prediksi (N = 624)')
    ax2.legend(loc='upper left', fontsize=7.5, frameon=True)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    p_e9 = os.path.join(OUT_DIR, 'fig_e9_calibration_curves.png')
    plt.savefig(p_e9, dpi=300, bbox_inches='tight')
    plt.close()

    print(df_e9[df_e9['Split'] == 'Test_Official_P2 (N=624)'][['Model', 'Accuracy (%)', 'Specificity (%)', 'F1-Score (%)', 'MCC', 'ROC-AUC', 'PR-AUC', 'Brier Score', 'ECE (10-bin)']].to_string(index=False))
    print(f"E5 & E9 done in {time.time()-t0:.2f}s")
    return df_e5, df_e9


# ==============================================================================
# E7: Permutation Feature Importance (PFI) Validasi (1047) vs Uji Resmi (624)
# ==============================================================================
def run_e7(df):
    print("\n=== [E7] Menjalankan PFI Validasi (1047) vs Uji Resmi (624) ===")
    t0 = time.time()
    tv = df[df['split'].isin(['train', 'val'])].reset_index(drop=True)
    te = df[df['split'] == 'test'].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(sgkf.split(tv, tv['label'], tv['patient_id']))

    X_tr, y_tr = tv.iloc[tr_idx][FEAT_COLS].values, tv.iloc[tr_idx]['label'].values
    X_va, y_va = tv.iloc[va_idx][FEAT_COLS].values, tv.iloc[va_idx]['label'].values
    X_te, y_te = te[FEAT_COLS].values, te['label'].values

    svm = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', probability=False, random_state=42))])
    svm.fit(X_tr, y_tr)

    rng = np.random.default_rng(42)
    n_rep = 30

    def eval_pfi(X_eval, y_eval, groups):
        base_pred = svm.predict(X_eval)
        base_f1 = f1_score(y_eval, base_pred) * 100.0
        base_acc = accuracy_score(y_eval, base_pred) * 100.0
        out = {}
        for gname, col_idxs in groups:
            f1_drops, acc_drops = [], []
            for _ in range(n_rep):
                Xp = X_eval.copy()
                perm = rng.permutation(len(X_eval))
                Xp[:, col_idxs] = Xp[perm][:, col_idxs]
                pp = svm.predict(Xp)
                f1_drops.append(base_f1 - f1_score(y_eval, pp) * 100.0)
                acc_drops.append(base_acc - accuracy_score(y_eval, pp) * 100.0)
            out[gname] = (np.mean(f1_drops), np.std(f1_drops, ddof=1), np.mean(acc_drops), np.std(acc_drops, ddof=1))
        return base_f1, base_acc, out

    indiv_groups = [(c, [i]) for i, c in enumerate(FEAT_COLS)]
    _, _, pfi_va = eval_pfi(X_va, y_va, indiv_groups)
    _, _, pfi_te = eval_pfi(X_te, y_te, indiv_groups)

    rho_f1, p_rho = spearmanr([pfi_va[c][0] for c in FEAT_COLS], [pfi_te[c][0] for c in FEAT_COLS])

    ind_rows = []
    for c in FEAT_COLS:
        ind_rows.append({
            'Fitur': c,
            'Val_F1_Drop_Mean (%)': round(pfi_va[c][0], 3),
            'Val_F1_Drop_SD (%)': round(pfi_va[c][1], 3),
            'Val_Acc_Drop_Mean (%)': round(pfi_va[c][2], 3),
            'Test_F1_Drop_Mean (%)': round(pfi_te[c][0], 3),
            'Test_F1_Drop_SD (%)': round(pfi_te[c][1], 3),
            'Test_Acc_Drop_Mean (%)': round(pfi_te[c][2], 3),
            'Spearman_Rho_Val_vs_Test_F1': round(float(rho_f1), 4),
            'Spearman_p_value': round(float(p_rho), 4),
        })
    df_ind = pd.DataFrame(ind_rows).sort_values('Val_F1_Drop_Mean (%)', ascending=False).reset_index(drop=True)
    df_ind.to_csv(os.path.join(OUT_DIR, 'e7_val_vs_test_pfi_individual.csv'), index=False)

    # Grouped PFI
    corr_groups = [
        ('Grup Kontras Lokal {Contrast, Dissimilarity, Homogeneity}', [0, 1, 2]),
        ('Grup Keteraturan & Energi {ASM, Energy}', [3, 5]),
        ('Grup Korelasi Linear {Correlation}', [4]),
    ]
    _, _, gp_va = eval_pfi(X_va, y_va, corr_groups)
    _, _, gp_te = eval_pfi(X_te, y_te, corr_groups)
    grp_rows = []
    for gname, _ in corr_groups:
        grp_rows.append({
            'Kelompok Fitur': gname,
            'Val_F1_Drop_Mean (%)': round(gp_va[gname][0], 3),
            'Val_F1_Drop_SD (%)': round(gp_va[gname][1], 3),
            'Val_Acc_Drop_Mean (%)': round(gp_va[gname][2], 3),
            'Test_F1_Drop_Mean (%)': round(gp_te[gname][0], 3),
            'Test_F1_Drop_SD (%)': round(gp_te[gname][1], 3),
            'Test_Acc_Drop_Mean (%)': round(gp_te[gname][2], 3),
        })
    df_grp = pd.DataFrame(grp_rows)
    df_grp.to_csv(os.path.join(OUT_DIR, 'e7_val_vs_test_pfi_grouped.csv'), index=False)

    # Drop-Column Importance
    base_va_f1 = f1_score(y_va, svm.predict(X_va)) * 100.0
    base_te_f1 = f1_score(y_te, svm.predict(X_te)) * 100.0
    base_va_acc = accuracy_score(y_va, svm.predict(X_va)) * 100.0
    base_te_acc = accuracy_score(y_te, svm.predict(X_te)) * 100.0

    drop_rows = [{
        'Konfigurasi': 'Model Lengkap (6 Fitur GLCM)',
        'Val_Acc (%)': round(base_va_acc, 2), 'Val_F1 (%)': round(base_va_f1, 2), 'Val_Delta_F1 (%)': 0.0,
        'Test_Acc (%)': round(base_te_acc, 2), 'Test_F1 (%)': round(base_te_f1, 2), 'Test_Delta_F1 (%)': 0.0,
    }]
    for gname, drop_cols in corr_groups:
        keep_cols = [i for i in range(6) if i not in drop_cols]
        s_sub = Pipeline([('s', StandardScaler()), ('m', SVC(C=100, kernel='rbf', probability=False, random_state=42))])
        s_sub.fit(X_tr[:, keep_cols], y_tr)
        pv = s_sub.predict(X_va[:, keep_cols])
        pt = s_sub.predict(X_te[:, keep_cols])
        va_f1, te_f1 = f1_score(y_va, pv)*100.0, f1_score(y_te, pt)*100.0
        drop_rows.append({
            'Konfigurasi': f"Tanpa {gname}",
            'Val_Acc (%)': round(accuracy_score(y_va, pv)*100.0, 2),
            'Val_F1 (%)': round(va_f1, 2),
            'Val_Delta_F1 (%)': round(va_f1 - base_va_f1, 2),
            'Test_Acc (%)': round(accuracy_score(y_te, pt)*100.0, 2),
            'Test_F1 (%)': round(te_f1, 2),
            'Test_Delta_F1 (%)': round(te_f1 - base_te_f1, 2),
        })
    df_drop = pd.DataFrame(drop_rows)
    df_drop.to_csv(os.path.join(OUT_DIR, 'e7_val_vs_test_drop_column.csv'), index=False)

    # Plot E7 comparison chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    y_pos = np.arange(len(df_ind))
    h = 0.36
    ax1.barh(y_pos - h/2, df_ind['Val_F1_Drop_Mean (%)'], h, xerr=df_ind['Val_F1_Drop_SD (%)'], capsize=3, color='#2b5c8f', label='Validasi Tetap (N=1.047)')
    ax1.barh(y_pos + h/2, df_ind['Test_F1_Drop_Mean (%)'], h, xerr=df_ind['Test_F1_Drop_SD (%)'], capsize=3, color='#e26d2d', label='Uji Resmi P2 (N=624)')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_ind['Fitur'].str.capitalize())
    ax1.invert_yaxis()
    ax1.set_xlabel('Penurunan F1-Score (%)')
    ax1.set_title(f'(a) PFI Individual (Spearman ρ = {rho_f1:.3f}, p = {p_rho:.4f})')
    ax1.legend(loc='lower right', fontsize=8.5)
    ax1.grid(axis='x', alpha=0.3)

    yg = np.arange(len(df_grp))
    ax2.barh(yg - h/2, df_grp['Val_F1_Drop_Mean (%)'], h, xerr=df_grp['Val_F1_Drop_SD (%)'], capsize=3, color='#2b5c8f', label='Validasi Tetap (N=1.047)')
    ax2.barh(yg + h/2, df_grp['Test_F1_Drop_Mean (%)'], h, xerr=df_grp['Test_F1_Drop_SD (%)'], capsize=3, color='#e26d2d', label='Uji Resmi P2 (N=624)')
    ax2.set_yticks(yg)
    ax2.set_yticklabels(['Kontras Lokal\n{Con, Dis, Hom}', 'Keteraturan\n{ASM, Ene}', 'Korelasi\n{Corr}'])
    ax2.invert_yaxis()
    ax2.set_xlabel('Penurunan F1-Score (%)')
    ax2.set_title('(b) Grouped PFI (Mengatasi Multikolinieritas)')
    ax2.legend(loc='lower right', fontsize=8.5)
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    p_e7 = os.path.join(OUT_DIR, 'fig_e7_pfi_val_vs_test.png')
    plt.savefig(p_e7, dpi=300, bbox_inches='tight')
    plt.close()

    print(df_ind[['Fitur', 'Val_F1_Drop_Mean (%)', 'Test_F1_Drop_Mean (%)', 'Spearman_Rho_Val_vs_Test_F1']].to_string(index=False))
    print(df_grp.to_string(index=False))
    print(f"E7 done in {time.time()-t0:.2f}s")
    return df_ind, df_grp, df_drop


# ==============================================================================
# E10: Perluasan Grid Search SVM hingga C = 1000 & 3000
# ==============================================================================
def run_e10(df):
    print("\n=== [E10] Menjalankan Perluasan Grid SVM hingga C=1000 & C=3000 ===")
    t0 = time.time()
    tv = df[df['split'].isin(['train', 'val'])].reset_index(drop=True)
    te = df[df['split'] == 'test'].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(tv, tv['label'], tv['patient_id']))
    tr0, va0 = folds[0]

    X_tv, y_tv = tv[FEAT_COLS].values, tv['label'].values
    X_te, y_te = te[FEAT_COLS].values, te['label'].values

    C_grid = [0.1, 1, 10, 100, 300, 1000, 3000]
    gamma_grid = ['scale', 'auto', 0.01, 0.1, 1.0]
    cw_grid = [None, 'balanced']

    rows = []
    for cw in cw_grid:
        cw_lbl = 'none' if cw is None else 'balanced'
        for C_val in C_grid:
            for gam in gamma_grid:
                cv_accs, cv_f1s = [], []
                for f_tr, f_va in folds:
                    clf_cv = Pipeline([('s', StandardScaler()), ('m', SVC(C=C_val, kernel='rbf', gamma=gam, class_weight=cw, probability=False, random_state=42))])
                    clf_cv.fit(X_tv[f_tr], y_tv[f_tr])
                    pf = clf_cv.predict(X_tv[f_va])
                    cv_accs.append(accuracy_score(y_tv[f_va], pf)*100.0)
                    cv_f1s.append(f1_score(y_tv[f_va], pf)*100.0)

                # Fixed Val (Fold 0)
                clf_v = Pipeline([('s', StandardScaler()), ('m', SVC(C=C_val, kernel='rbf', gamma=gam, class_weight=cw, probability=False, random_state=42))])
                clf_v.fit(X_tv[tr0], y_tv[tr0])
                pv = clf_v.predict(X_tv[va0])
                m_va = compute_metrics(y_tv[va0], pv)

                # Official Test (refit on full train+val)
                clf_t = Pipeline([('s', StandardScaler()), ('m', SVC(C=C_val, kernel='rbf', gamma=gam, class_weight=cw, probability=False, random_state=42))])
                clf_t.fit(X_tv, y_tv)
                pt = clf_t.predict(X_te)
                m_te = compute_metrics(y_te, pt)

                rows.append({
                    'class_weight': cw_lbl,
                    'C': C_val,
                    'gamma': str(gam),
                    'CV5_Acc_Mean (%)': round(float(np.mean(cv_accs)), 2),
                    'CV5_Acc_SD (%)': round(float(np.std(cv_accs, ddof=1)), 2),
                    'CV5_F1_Mean (%)': round(float(np.mean(cv_f1s)), 2),
                    'CV5_F1_SD (%)': round(float(np.std(cv_f1s, ddof=1)), 2),
                    'Val_Acc (%)': m_va['Accuracy (%)'],
                    'Val_F1 (%)': m_va['F1-Score (%)'],
                    'Val_Spe (%)': m_va['Specificity (%)'],
                    'Val_MCC': m_va['MCC'],
                    'Test_Acc (%)': m_te['Accuracy (%)'],
                    'Test_F1 (%)': m_te['F1-Score (%)'],
                    'Test_Rec (%)': m_te['Recall/Sen (%)'],
                    'Test_Spe (%)': m_te['Specificity (%)'],
                    'Test_MCC': m_te['MCC'],
                })

    df_e10 = pd.DataFrame(rows)
    df_e10.to_csv(os.path.join(OUT_DIR, 'e10_svm_grid_c1000.csv'), index=False)

    # Best gamma per (class_weight, C) selected by CV5_F1_Mean
    best_per_c = []
    for cw_lbl in ['none', 'balanced']:
        sub = df_e10[df_e10['class_weight'] == cw_lbl]
        for C_val in C_grid:
            sc = sub[sub['C'] == C_val].sort_values(['Val_F1 (%)', 'CV5_F1_Mean (%)'], ascending=False).iloc[0]
            best_per_c.append(sc)
    df_best = pd.DataFrame(best_per_c)

    # Plot C sensitivity for gamma='scale' (canonical default) and best-gamma on Val
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for ax, cw_lbl, title in [
        (ax1, 'none', "(a) SVM RBF tanpa Penyeimbangan (class_weight=None)"),
        (ax2, 'balanced', "(b) SVM RBF Seimbang (class_weight='balanced')"),
    ]:
        s_scale = df_e10[(df_e10['class_weight'] == cw_lbl) & (df_e10['gamma'] == 'scale')].sort_values('C')
        x_vals = np.arange(len(C_grid))
        ax.plot(x_vals, s_scale['Val_F1 (%)'], marker='o', lw=2, color='#2b5c8f', label='Val Tetap F1 (γ=scale)')
        ax.errorbar(x_vals, s_scale['CV5_F1_Mean (%)'], yerr=s_scale['CV5_F1_SD (%)'], marker='s', lw=1.8, capsize=3, color='#2ca02c', label='CV 5-Fold F1 ± SD (γ=scale)')
        ax.plot(x_vals, s_scale['Test_F1 (%)'], marker='^', lw=2, ls='--', color='#e26d2d', label='Uji Resmi P2 F1 (γ=scale)')
        ax.axvline(C_grid.index(100), color='gray', ls=':', lw=1.3, label='C = 100 (Batas Naskah Awal)')
        ax.set_xticks(x_vals)
        ax.set_xticklabels([str(c) for c in C_grid])
        ax.set_xlabel('Parameter Regularisasi C')
        ax.set_ylabel('F1-Score (%)')
        ax.set_title(title)
        ax.set_ylim(78, 95)
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    p_e10 = os.path.join(OUT_DIR, 'fig_e10_svm_c_sensitivity.png')
    plt.savefig(p_e10, dpi=300, bbox_inches='tight')
    plt.close()

    print("--- E10 Summary (gamma='scale') ---")
    print(df_e10[df_e10['gamma'] == 'scale'][['class_weight', 'C', 'CV5_F1_Mean (%)', 'Val_F1 (%)', 'Val_Acc (%)', 'Test_Acc (%)', 'Test_F1 (%)', 'Test_Spe (%)', 'Test_MCC']].to_string(index=False))
    print("\n--- E10 Best per C (selected by Val F1) ---")
    print(df_best[['class_weight', 'C', 'gamma', 'CV5_F1_Mean (%)', 'Val_F1 (%)', 'Test_Acc (%)', 'Test_F1 (%)', 'Test_Spe (%)']].to_string(index=False))
    print(f"E10 done in {time.time()-t0:.2f}s")
    return df_e10


# ==============================================================================
# #35: Manifest ID & Bundle Supplementary Package
# ==============================================================================
def run_35_manifest_and_zip(df):
    print("\n=== [#35] Menyusun Manifest Partisi Dataset & Bundel Suplemen ===")
    # P1 split seed=42
    tr1, va1, te1 = make_p1_split(df, 42)
    p1_assign = np.empty(len(df), dtype=object)
    p1_assign[tr1] = 'train'
    p1_assign[va1] = 'val'
    p1_assign[te1] = 'test'

    # P2 split seed=42
    tv_mask = df['split'].isin(['train', 'val']).values
    tv_indices = np.where(tv_mask)[0]
    te_indices = np.where(~tv_mask)[0]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr2_rel, va2_rel = next(sgkf.split(df.iloc[tv_indices], df.iloc[tv_indices]['label'], df.iloc[tv_indices]['patient_id']))
    p2_assign = np.empty(len(df), dtype=object)
    p2_assign[tv_indices[tr2_rel]] = 'train'
    p2_assign[tv_indices[va2_rel]] = 'val'
    p2_assign[te_indices] = 'test'

    # P3 split seed=42
    tr3, va3, te3 = make_p3_split(df, 42)
    p3_assign = np.empty(len(df), dtype=object)
    p3_assign[tr3] = 'train'
    p3_assign[va3] = 'val'
    p3_assign[te3] = 'test'

    tv_pids = set(df.iloc[tv_indices]['patient_id'])
    te_pids = set(df.iloc[te_indices]['patient_id'])
    ov_pids = tv_pids & te_pids

    manifest = pd.DataFrame({
        'file_path': df['file_path'],
        'filename': df['filename'],
        'official_folder': df['split'],
        'label': df['label'],
        'label_name': df['cls'],
        'patient_id': df['patient_id'],
        'im_numeric_id': df['im_num'],
        'sha256': df['sha256'],
        'phash_hex': df['phash_hex'],
        'p1_split_seed42': p1_assign,
        'p2_split_seed42': p2_assign,
        'p3_split_seed42': p3_assign,
        'p2_patient_overlap_flag': df['patient_id'].isin(ov_pids),
    })
    manifest_path = os.path.join(OUT_DIR, 'appendix_35_dataset_partition_manifest.csv')
    manifest.to_csv(manifest_path, index=False)
    print(f"Manifest saved: {manifest_path} ({len(manifest)} rows)")

    # Build combined Supplementary_Materials_Revisi_Lengkap.zip inside experiments_revisi/
    zip_out = os.path.join(OUT_DIR, 'Supplementary_Materials_Revisi_Lengkap.zip')
    orig_zip = os.path.join(BASE_DIR, 'Supplementary_Materials.zip')
    with zipfile.ZipFile(zip_out, 'w', zipfile.ZIP_DEFLATED) as zout:
        # Copy original supplementary tables/figures under original_supplementary/
        if os.path.exists(orig_zip):
            with zipfile.ZipFile(orig_zip, 'r') as zin:
                for item in zin.infolist():
                    zout.writestr(f"original/{item.filename}", zin.read(item.filename))
        # Add all new experiment CSVs and PNGs
        for fn in sorted(os.listdir(OUT_DIR)):
            if fn.endswith(('.csv', '.png')) and fn != 'glcm_features_150x150.csv':
                zout.write(os.path.join(OUT_DIR, fn), arcname=f"revisi_experiments/{fn}")
        zout.write(os.path.join(OUT_DIR, 'glcm_features_150x150.csv'), arcname='revisi_experiments/glcm_features_150x150.csv')
        zout.write(os.path.join(BASE_DIR, 'run_revisi_experiments.py'), arcname='code/run_revisi_experiments.py')
        zout.write(os.path.join(BASE_DIR, 'app.py'), arcname='code/app.py')

    print(f"Combined supplementary archive created: {zip_out} ({os.path.getsize(zip_out)/1024/1024:.2f} MB)")


def main():
    t_start = time.time()
    df = pd.read_csv(os.path.join(OUT_DIR, 'glcm_features_150x150.csv'))
    assert len(df) == 5856, f"Expected 5856 rows, got {len(df)}"
    run_e1(df)
    run_e2(df)
    run_e3(df)
    run_e5_e9(df)
    run_e7(df)
    run_e10(df)
    run_35_manifest_and_zip(df)
    print(f"\n=== SELURUH EKSPERIMEN (E1, E2, E3, E5, E7, E9, E10, #35) SELESAI dalam {time.time()-t_start:.2f}s ===")


if __name__ == '__main__':
    main()
