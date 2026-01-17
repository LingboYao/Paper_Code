# Enhanced Separator Design Clustering with Updated Table Structure
# Optimized for new anode/cathode separated features

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import VarianceThreshold
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
import os
from datetime import datetime
warnings.filterwarnings('ignore')

# Replace print with a safe wrapper to avoid UnicodeEncodeError on Windows (GBK)
_orig_print = print
def _print_safe(*args, **kwargs):
    try:
        return _orig_print(*args, **kwargs)
    except UnicodeEncodeError:
        safe_args = []
        for a in args:
            s = str(a)
            s = s.encode('ascii', 'ignore').decode()
            safe_args.append(s)
        return _orig_print(*safe_args, **kwargs)
print = _print_safe

# Set style
sns.set_style("whitegrid")
plt.rcParams.update({
    'font.size': 18,
    'axes.titlesize': 18,
    'axes.labelsize': 18,
    'axes.titleweight': 'bold',
    'axes.labelweight': 'bold',
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 18
})

def main():
    """
    Main function: Enhanced clustering with updated table structure
    """
    print("Starting clustering analysis with updated table structure...")
    
    # Read Excel file
    file_path = r"E:\DATA\ZAMAZBZI\InterphaseData\KnowledgeDistillation\SeparatorKnowledge2.xlsx"
    
    try:
        df = pd.read_excel(file_path, sheet_name=0)
        print(f"✓ Successfully read data from: {file_path}")
        print(f"✓ Data shape: {df.shape}")
        print(f"✓ Columns: {list(df.columns)}")
        
        # Display column structure
        print("\nColumn structure overview:")
        for col in df.columns:
            print(f"  {col}: {df[col].dtype}, {df[col].notna().sum()} non-null values")
        
    except Exception as e:
        print(f"✗ Error reading Excel file: {e}")
        return
    
    # Data cleaning and preparation
    df_cleaned = clean_data_updated(df)
    if df_cleaned is None:
        print("✗ Data cleaning failed")
        return
    
    # Extract features with new column structure
    X_features, feature_names = extract_features_updated_structure(df_cleaned)
    
    if X_features is None:
        print("✗ Feature extraction failed")
        return
    
    # Perform clustering
    results = perform_enhanced_clustering(X_features, df_cleaned, feature_names)
    
    # Add results to dataframe
    df_cleaned['cluster'] = results['cluster_labels']
    
    # Generate comprehensive visualizations
    generate_updated_visualizations(df_cleaned, results)
    
    # Display detailed analysis
    analyze_updated_clusters(df_cleaned)
    
    # Export transformed features and SVD info along with CSV results
    export_detailed_results(df_cleaned, results)
    
    print("\n🎯 Clustering analysis with updated structure complete!")

def clean_data_updated(df):
    """
    Clean and prepare data with updated column structure
    """
    print("\n=== Data Preparation ===")
    
    # Create a copy
    df_clean = df.copy()
    
    # Strip column names
    df_clean.columns = df_clean.columns.str.strip()
    
    # Display available columns
    print("Available columns:")
    for i, col in enumerate(df_clean.columns):
        print(f"  {i+1}. {col}")
    
    # Handle missing values for key columns
    numeric_cols = ['Capacity Retention Rate', 'Rate Retention Rate']
    for col in numeric_cols:
        if col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                print(f"✓ Filled {col} with median: {median_val:.3f}")
    
    # Handle conductivity columns (both anode and cathode)
    conductivity_cols = ['Anodic Electrical Conductivity', 'Cathodic Electrical Conductivity']
    for col in conductivity_cols:
        if col in df_clean.columns:
            # Try numeric conversion first
            try:
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                print(f"✓ Treated {col} as numeric, filled with median: {median_val:.3f}")
            except:
                # Keep as categorical if numeric conversion fails
                mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
                df_clean[col].fillna(mode_val, inplace=True)
                print(f"✓ Treated {col} as categorical, filled with mode: {mode_val}")
    
    # Handle categorical columns
    categorical_cols = [
        'Cathode', 'Separator Name', 'Anodic Component', 'Anodic Materials Types',
        'Cathodic Component', 'Cathodic Materials Types', 'Modification Types'
    ]
    
    for col in categorical_cols:
        if col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
                df_clean[col].fillna(mode_val, inplace=True)
                print(f"✓ Filled {col} with mode: {mode_val}")
    
    # Description and Title
    text_cols = ['Description', 'Title']
    for col in text_cols:
        if col in df_clean.columns:
            df_clean[col].fillna('', inplace=True)
    
    print(f"✓ Cleaned data shape: {df_clean.shape}")
    return df_clean

def extract_features_updated_structure(df):
    """
    Extract features from updated table structure with anode/cathode separation
    """
    print("\n=== Feature Extraction from Updated Structure ===")
    
    features_list = []
    feature_names = []
    
    # 1. Performance metrics (core features)
    perf_cols = ['Capacity Retention Rate', 'Rate Retention Rate']
    if all(col in df.columns for col in perf_cols):
        perf_features = df[perf_cols].values
        features_list.append(perf_features)
        feature_names.extend(perf_cols)
        print("✓ Added performance metrics")
    
    # 2. Modification Types (equivalent to previous Interphase Types)
    if 'Modification Types' in df.columns:
        # Create enhanced encoding with Dual modification emphasis
        modification_dummies = pd.get_dummies(df['Modification Types'], prefix='Modification')
        
        # Emphasize Dual modification type
        if 'Modification_Dual' in modification_dummies.columns:
            modification_dummies['Modification_Dual'] = modification_dummies['Modification_Dual'] * 3.0
        
        features_list.append(modification_dummies.values)
        feature_names.extend(modification_dummies.columns.tolist())
        print(f"✓ Added Modification Types: {modification_dummies.shape[1]} categories")
        
        # Display distribution
        mod_dist = df['Modification Types'].value_counts()
        print("Modification Types distribution:")
        for mod_type, count in mod_dist.items():
            percentage = (count / len(df)) * 100
            print(f"  {mod_type}: {count} papers ({percentage:.1f}%)")
    
    # 3. Anode and Cathode Materials (separated features)
    materials_features = []
    
    # Anode materials
    if 'Anodic Materials Types' in df.columns:
        anode_dummies = pd.get_dummies(df['Anodic Materials Types'], prefix='Anode_Material')
        materials_features.append(anode_dummies.values)
        feature_names.extend(anode_dummies.columns.tolist())
        print(f"✓ Added Anodic Materials: {anode_dummies.shape[1]} categories")
    
    # Cathode materials
    if 'Cathodic Materials Types' in df.columns:
        cathode_dummies = pd.get_dummies(df['Cathodic Materials Types'], prefix='Cathode_Material')
        materials_features.append(cathode_dummies.values)
        feature_names.extend(cathode_dummies.columns.tolist())
        print(f"✓ Added Cathodic Materials: {cathode_dummies.shape[1]} categories")
    
    # Combine materials features with moderate weight
    if materials_features:
        materials_combined = np.hstack(materials_features) * 0.8  # Moderate weight
        features_list.append(materials_combined)
    
    # 4. Electrical Conductivity (anode and cathode separately)
    conductivity_features = []
    
    # Anode conductivity
    if 'Anodic Electrical Conductivity' in df.columns:
        try:
            anode_cond = pd.to_numeric(df['Anodic Electrical Conductivity'], errors='coerce')
            if not anode_cond.isnull().all():
                anode_cond_scaled = (anode_cond - anode_cond.mean()) / (anode_cond.std() if anode_cond.std() != 0 else 1.0)
                anode_cond_scaled = anode_cond_scaled * 1.5  # Moderate emphasis
                conductivity_features.append(anode_cond_scaled.values.reshape(-1, 1))
                feature_names.append('Anodic_Conductivity')
                print("✓ Added Anodic Electrical Conductivity as numeric feature")
        except:
            anode_cond_dummies = pd.get_dummies(df['Anodic Electrical Conductivity'], prefix='Anode_Cond')
            conductivity_features.append(anode_cond_dummies.values)
            feature_names.extend(anode_cond_dummies.columns.tolist())
            print(f"✓ Added Anodic Electrical Conductivity as categorical: {anode_cond_dummies.shape[1]} categories")
    
    # Cathode conductivity
    if 'Cathodic Electrical Conductivity' in df.columns:
        try:
            cathode_cond = pd.to_numeric(df['Cathodic Electrical Conductivity'], errors='coerce')
            if not cathode_cond.isnull().all():
                cathode_cond_scaled = (cathode_cond - cathode_cond.mean()) / (cathode_cond.std() if cathode_cond.std() != 0 else 1.0)
                cathode_cond_scaled = cathode_cond_scaled * 1.5  # Moderate emphasis
                conductivity_features.append(cathode_cond_scaled.values.reshape(-1, 1))
                feature_names.append('Cathodic_Conductivity')
                print("✓ Added Cathodic Electrical Conductivity as numeric feature")
        except:
            cathode_cond_dummies = pd.get_dummies(df['Cathodic Electrical Conductivity'], prefix='Cathode_Cond')
            conductivity_features.append(cathode_cond_dummies.values)
            feature_names.extend(cathode_cond_dummies.columns.tolist())
            print(f"✓ Added Cathodic Electrical Conductivity as categorical: {cathode_cond_dummies.shape[1]} categories")
    
    if conductivity_features:
        conductivity_combined = np.hstack(conductivity_features)
        features_list.append(conductivity_combined)
    
    # 5. Components (Anodic and Cathodic)
    component_features = []
    
    if 'Anodic Component' in df.columns:
        anode_comp_dummies = pd.get_dummies(df['Anodic Component'], prefix='Anode_Comp')
        component_features.append(anode_comp_dummies.values)
        feature_names.extend(anode_comp_dummies.columns.tolist())
        print(f"✓ Added Anodic Component: {anode_comp_dummies.shape[1]} categories")
    
    if 'Cathodic Component' in df.columns:
        cathode_comp_dummies = pd.get_dummies(df['Cathodic Component'], prefix='Cathode_Comp')
        component_features.append(cathode_comp_dummies.values)
        feature_names.extend(cathode_comp_dummies.columns.tolist())
        print(f"✓ Added Cathodic Component: {cathode_comp_dummies.shape[1]} categories")
    
    if component_features:
        components_combined = np.hstack(component_features) * 0.6  # Lower weight
        features_list.append(components_combined)
    
    # 6. Cathode type
    if 'Cathode' in df.columns:
        cathode_dummies = pd.get_dummies(df['Cathode'], prefix='Cathode')
        features_list.append(cathode_dummies.values * 0.7)  # Moderate weight
        feature_names.extend(cathode_dummies.columns.tolist())
        print(f"✓ Added Cathode type: {cathode_dummies.shape[1]} categories")
    
    # 7. Separator Name (low weight - mostly descriptive)
    if 'Separator Name' in df.columns:
        separator_dummies = pd.get_dummies(df['Separator Name'], prefix='Separator')
        features_list.append(separator_dummies.values * 0.4)  # Low weight
        feature_names.extend(separator_dummies.columns.tolist())
        print(f"✓ Added Separator Name: {separator_dummies.shape[1]} categories")
    
    # 8. Description (TF-IDF with emphasis)
    if 'Description' in df.columns:
        vectorizer = TfidfVectorizer(
            max_features=25,
            stop_words='english',
            ngram_range=(1, 2)
        )
        desc_features = vectorizer.fit_transform(df['Description']).toarray()
        desc_features = desc_features * 1.6  # Strong emphasis on description
        features_list.append(desc_features)
        
        tfidf_names = vectorizer.get_feature_names_out()
        desc_feature_names = [f'Desc_{name}' for name in tfidf_names]
        feature_names.extend(desc_feature_names)
        print(f"✓ Added Description: {desc_features.shape[1]} TF-IDF features")
        if len(tfidf_names) > 0:
            print(f"  Top terms: {list(tfidf_names[:5])}")
    
    # Combine all features
    if features_list:
        X = np.hstack(features_list)
        print(f"\n✓ Total features extracted: {X.shape[1]}")
        print(f"✓ Feature matrix shape: {X.shape}")
        return X, feature_names
    else:
        print("✗ No features could be extracted")
        return None, []

def perform_enhanced_clustering(X, df, feature_names):
    """
    Enhanced clustering with improved PCA prep to maximize cumulative explained variance:
      - Remove near-constant features (VarianceThreshold)
      - Compress TF-IDF (Desc_) using TruncatedSVD to capture its variance
      - Recompute PCA on transformed matrix and pick candidate n_components that reach
        several cumulative explained-variance thresholds (e.g., 60/70/80/90%)
      - Search clustering configs on each candidate representation and pick best by combined score
    """
    print("\n=== Enhanced Clustering (PCA-optimized) ===")
    n_samples, n_features = X.shape
    X_proc = X.astype(float).copy()

    # Identify feature groups
    perf_idx = [i for i, n in enumerate(feature_names) if n in ['Capacity Retention Rate', 'Rate Retention Rate']]
    desc_idx = [i for i, n in enumerate(feature_names) if n.startswith('Desc_')]
    cond_idx = [i for i, n in enumerate(feature_names) if 'Conductivity' in n]
    other_idx = [i for i in range(len(feature_names)) if i not in (perf_idx + desc_idx + cond_idx)]

    # Standardize numeric performance and conductivity groups separately (preserve one-hot/TF-IDF weights)
    if perf_idx:
        scaler_perf = StandardScaler()
        X_proc[:, perf_idx] = scaler_perf.fit_transform(X_proc[:, perf_idx])
    if cond_idx:
        scaler_cond = StandardScaler()
        X_proc[:, cond_idx] = scaler_cond.fit_transform(X_proc[:, cond_idx])

    # 1) Remove near-constant features globally (keep mapping)
    try:
        vt = VarianceThreshold(threshold=1e-6)
        X_vt = vt.fit_transform(X_proc)
        kept_mask = vt.get_support()
        kept_feature_names = [fn for fn, k in zip(feature_names, kept_mask) if k]
        X_proc = X_vt
        print(f"  VarianceThreshold: kept {X_proc.shape[1]} / {n_features} features")
    except Exception:
        kept_feature_names = feature_names.copy()
        print("  VarianceThreshold failed — proceeding without filter")

    # 2) If TF-IDF (Desc_) present, compress it with TruncatedSVD to preserve explained variance
    #    Build matrix by splitting kept features back into groups by name
    desc_indices_in_kept = [i for i, fn in enumerate(kept_feature_names) if fn.startswith('Desc_')]
    non_desc_indices = [i for i in range(len(kept_feature_names)) if i not in desc_indices_in_kept]

    X_non_desc = X_proc[:, non_desc_indices] if len(non_desc_indices) > 0 else np.zeros((n_samples, 0))
    X_desc = X_proc[:, desc_indices_in_kept] if len(desc_indices_in_kept) > 0 else None

    if X_desc is not None and X_desc.shape[1] > 0:
        # choose up to 10 SVD components or fewer if features smaller
        max_svd = min(10, X_desc.shape[1])
        # Fit full SVD once to get explained ratios per singular vector
        svd = TruncatedSVD(n_components=max_svd, random_state=42)
        X_desc_s = svd.fit_transform(X_desc)
        cum_var = np.cumsum(svd.explained_variance_ratio_)
        # pick number of SVD components to reach 90% (or max)
        svd_target_k = int(np.searchsorted(cum_var, 0.90) + 1) if cum_var.size > 0 else max_svd
        svd_k = max(1, min(max_svd, svd_target_k))
        # Refit with svd_k to get compact representation
        svd_final = TruncatedSVD(n_components=svd_k, random_state=42)
        X_desc_comp = svd_final.fit_transform(X_desc)
        # optional mild scaling to control relative weight vs other features
        X_desc_comp = X_desc_comp * 1.0
        # capture svd info for export
        try:
            svd_input_feature_names = [kept_feature_names[i] for i in desc_indices_in_kept]
        except Exception:
            svd_input_feature_names = []
        svd_info = {
            'n_components': svd_k,
            'components': getattr(svd_final, 'components_', None),
            'explained_variance_ratio': getattr(svd_final, 'explained_variance_ratio_', None),
            'input_feature_names': svd_input_feature_names
        }
        print(f"  TruncatedSVD on Desc_: reduced {X_desc.shape[1]} -> {svd_k} components (cum_var[{svd_k-1}]={cum_var[min(svd_k-1,len(cum_var)-1)]:.3f})")
    else:
        X_desc_comp = np.zeros((n_samples,0))
        svd_info = None

    # Rebuild transformed feature matrix
    X_trans = np.hstack([X_non_desc, X_desc_comp]) if X_desc_comp.size else X_non_desc
    transformed_feature_names = [kept_feature_names[i] for i in non_desc_indices] + [f"Desc_svd_{i}" for i in range(X_desc_comp.shape[1])]

    # 3) Run PCA once to compute explained variance spectrum and cumulative
    try:
        pca_full = PCA(n_components=min(X_trans.shape[1], n_samples-1))
        pca_scores = pca_full.fit_transform(X_trans)
        exp_var = pca_full.explained_variance_ratio_
        cum_exp = np.cumsum(exp_var)
    except Exception:
        # fallback: use small PCA(2)
        pca_full = PCA(n_components=min(2, X_trans.shape[1]))
        pca_scores = pca_full.fit_transform(X_trans)
        exp_var = pca_full.explained_variance_ratio_
        cum_exp = np.cumsum(exp_var)

    # Decide PCA candidate dims that reach target cumulative explained variance thresholds
    targets = [0.60, 0.70, 0.80, 0.90]
    pca_candidates = [None]  # None = no PCA (use X_trans directly)
    for t in targets:
        idx = int(np.searchsorted(cum_exp, t) + 1) if cum_exp.size > 0 else None
        if idx is not None and idx <= X_trans.shape[1]:
            if idx not in pca_candidates:
                pca_candidates.append(idx)
    # also add small dims explicitly
    for small in [2, 3, 5]:
        if small <= X_trans.shape[1] and small not in pca_candidates:
            pca_candidates.append(small)
    pca_candidates = sorted([c for c in pca_candidates if c is None or c >= 2], key=lambda x: (1e9 if x is None else x))

    print(f"  PCA candidates (None means raw): {pca_candidates}")
    # Prepare clustering base configs (same as before)
    max_k = min(8, max(2, n_samples // 3))
    base_configs = []
    for k in range(2, max_k + 1):
        base_configs.append({'method': 'agglomerative', 'n_clusters': k, 'linkage': 'ward'})
        base_configs.append({'method': 'agglomerative', 'n_clusters': k, 'linkage': 'average'})
        base_configs.append({'method': 'kmeans', 'n_clusters': k, 'random_state': 42, 'n_init': 50})
        base_configs.append({'method': 'spectral', 'n_clusters': k, 'random_state': 42})

    # Search over pca_candidates and clustering configs
    best_result = None
    best_score = -1.0
    print(f"Searching {len(pca_candidates)} feature variants × {len(base_configs)} configs...")

    for pca_dim in pca_candidates:
        if pca_dim is None:
            X_try = X_trans
            pca_info = None
        else:
            try:
                pca_tmp = PCA(n_components=pca_dim, random_state=42)
                X_try = pca_tmp.fit_transform(X_trans)
                pca_info = {'pca': pca_tmp, 'n_components': pca_dim, 'explained_variance': pca_tmp.explained_variance_ratio_}
            except Exception:
                continue

        for config in base_configs:
            try:
                if config['method'] == 'agglomerative':
                    model = AgglomerativeClustering(n_clusters=config['n_clusters'], linkage=config['linkage'])
                    labels = model.fit_predict(X_try)
                elif config['method'] == 'kmeans':
                    model = KMeans(n_clusters=config['n_clusters'], random_state=config['random_state'], n_init=config.get('n_init', 15))
                    labels = model.fit_predict(X_try)
                elif config['method'] == 'spectral':
                    model = SpectralClustering(n_clusters=config['n_clusters'], random_state=config['random_state'], affinity='nearest_neighbors', n_init=10)
                    labels = model.fit_predict(X_try)
                else:
                    continue

                unique_labels = np.unique(labels)
                sil_score = silhouette_score(X_try, labels) if len(unique_labels) > 1 and len(unique_labels) < n_samples else -1.0
                modification_score = calculate_modification_grouping_score(df, labels) if 'Modification Types' in df.columns else 0.0
                sizes = np.array([np.sum(labels == c) for c in unique_labels])
                min_size = max(2, int(0.06 * n_samples))
                small_penalty = np.sum(np.maximum(0, min_size - sizes)) / (min_size * max(1, len(sizes)))

                # Combined score: favor high cum-explained if pca used + silhouette + grouping
                pca_explained_score = (np.sum(pca_info['explained_variance']) if pca_dim and pca_info else (np.sum(exp_var[:2]) if exp_var.size>=2 else np.sum(exp_var)))
                combined_score = 0.45 * modification_score + 0.40 * max(sil_score, 0) + 0.15 * pca_explained_score - 0.2 * small_penalty

                if combined_score > best_score:
                    best_score = combined_score
                    # prepare 2D visualization projection
                    if pca_dim and pca_dim >= 2 and pca_info:
                        proj_pca = pca_info['pca'].transform(X_trans)[:, :2]
                        explained = pca_info['pca'].explained_variance_ratio_[:2]
                    else:
                        pca_vis = PCA(n_components=2)
                        proj_pca = pca_vis.fit_transform(X_try)
                        explained = pca_vis.explained_variance_ratio_

                    best_result = {
                        'cluster_labels': labels,
                        'model': model,
                        'config': config,
                        'pca_dim_used': pca_dim,
                        'silhouette_score': sil_score,
                        'modification_score': modification_score,
                        'small_cluster_penalty': small_penalty,
                        'combined_score': combined_score,
                        'X_pca': proj_pca,
                        'explained_variance': explained
                    }
            except Exception:
                continue

    if best_result is None:
        print("Warning: fallback to KMeans(k=3)")
        model = KMeans(n_clusters=min(3, n_samples), random_state=42)
        labels = model.fit_predict(X_trans)
        pca_vis = PCA(n_components=2)
        proj_pca = pca_vis.fit_transform(X_trans)
        best_result = {
            'cluster_labels': labels,
            'model': model,
            'config': {'method': 'kmeans', 'n_clusters': len(np.unique(labels))},
            'pca_dim_used': None,
            'silhouette_score': silhouette_score(X_trans, labels) if len(np.unique(labels))>1 else -1,
            'modification_score': calculate_modification_grouping_score(df, labels) if 'Modification Types' in df.columns else 0,
            'small_cluster_penalty': 0,
            'combined_score': 0,
            'X_pca': proj_pca,
            'explained_variance': pca_vis.explained_variance_ratio_
        }

    print("\nSelected clustering summary:")
    print(f"  Method: {best_result['config']['method']}, clusters: {best_result['config']['n_clusters']}")
    print(f"  PCA dim used for clustering: {best_result['pca_dim_used']}")
    print(f"  Silhouette score: {best_result['silhouette_score']:.3f}")
    print(f"  Modification grouping score: {best_result['modification_score']:.3f}")
    print(f"  Combined score: {best_result['combined_score']:.3f}")
    print(f"  Explained variance (for viz first 2 PCs): {best_result['explained_variance']}")

    # attach transformed matrix and feature names for downstream visualization
    try:
        best_result['X_trans'] = X_trans
        best_result['feature_names_transformed'] = transformed_feature_names
        best_result['svd_info'] = svd_info if 'svd_info' in locals() else None
    except Exception:
        best_result['X_trans'] = None
        best_result['feature_names_transformed'] = []
        best_result['svd_info'] = None

    # compute linkage matrix for dendrogram (use ward on transformed features)
    try:
        lm = linkage(X_trans, method='ward')
        best_result['linkage_matrix'] = lm
        # hierarchical params and optional condensed distances (if small)
        hier_params = {'method': 'ward', 'metric': 'euclidean'}
        try:
            from scipy.spatial.distance import pdist
            # only compute pdist for reasonably small n to avoid memory blowup
            if X_trans.shape[0] <= 1000:
                condensed = pdist(X_trans)
                best_result['condensed_distances'] = condensed
                hier_params['condensed_distances_computed'] = True
            else:
                best_result['condensed_distances'] = None
                hier_params['condensed_distances_computed'] = False
        except Exception:
            best_result['condensed_distances'] = None
            hier_params['condensed_distances_computed'] = False
        best_result['hierarchical_params'] = hier_params
    except Exception:
        best_result['linkage_matrix'] = None
        best_result['condensed_distances'] = None
        best_result['hierarchical_params'] = None

    return best_result

def calculate_modification_grouping_score(df, labels):
    """
    Calculate how well Dual modification designs are grouped together
    """
    if 'Modification Types' not in df.columns:
        return 0
    
    cluster_analysis = pd.DataFrame({
        'cluster': labels,
        'modification_type': df['Modification Types']
    })
    
    dual_purities = []
    
    for cluster_id in np.unique(labels):
        cluster_data = cluster_analysis[cluster_analysis['cluster'] == cluster_id]
        total_in_cluster = len(cluster_data)
        
        if total_in_cluster == 0:
            continue
            
        dual_in_cluster = len(cluster_data[cluster_data['modification_type'] == 'Dual'])
        dual_purity = dual_in_cluster / total_in_cluster
        
        total_dual = len(cluster_analysis[cluster_analysis['modification_type'] == 'Dual'])
        if total_dual > 0:
            dual_coverage = dual_in_cluster / total_dual
        else:
            dual_coverage = 0
            
        cluster_score = dual_purity * dual_coverage
        dual_purities.append(cluster_score)
    
    return max(dual_purities) if dual_purities else 0

def generate_updated_visualizations(df, results):
    """
    Generate single-output figures (one file per plot). Avoid multi-panel group figures.
    Improved: larger/bold fonts, clearer PCA legend (no colorbar), custom palette for performance scatter,
    cluster centroid & size annotation, enhanced labels, swapped axes + errorbars + 95% CI ellipses + R^2.
    """
    import os
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse
    from scipy import stats as _stats

    out_dir = 'figures_updated260107'
    os.makedirs(out_dir, exist_ok=True)
    print("\n=== Generating Updated Visualizations (single-figure outputs) ===")

    def save_fig(fig, filename):
        path = os.path.join(out_dir, filename)
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"✓ Saved: {path}")

    # common styling helpers
    title_kw = {'fontsize': 18, 'fontweight': 'bold'}
    label_kw = {'fontsize': 18, 'fontweight': 'bold'}
    annot_kw = {'fontsize': 18, 'fontweight': 'bold', 'color': 'black'}

    # prepare consistent palette for clusters (will be used for both PCA and performance plots)
    unique_clusters = np.unique(results['cluster_labels']).astype(int)
    n_clusters = len(unique_clusters)
    preferred_palette = ['#17becf', '#1f77b4', '#8fd19e', '#7f7f7f']  # blue, cyan, light green, gray
    if n_clusters > len(preferred_palette):
        extra = sns.color_palette('tab20', n_colors=n_clusters - len(preferred_palette))
        palette_list = preferred_palette + [tuple(c) for c in extra]
    else:
        palette_list = preferred_palette[:n_clusters]
    palette_dict = {int(c): palette_list[i % len(palette_list)] for i, c in enumerate(unique_clusters)}

    def _draw_confidence_ellipse(x, y, ax, n_std=2.4477, facecolor='none', edgecolor='k', lw=1.5, alpha=0.25):
        """
        Draw confidence ellipse for (x,y). n_std ~ 2.4477 for 95% CI (chi2 df=2 ~5.991 -> sqrt ~2.4477)
        """
        if len(x) < 2:
            return
        cov = np.cov(x, y)
        if np.any(np.isnan(cov)) or cov.shape != (2, 2):
            return
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        width, height = 2 * n_std * np.sqrt(vals)
        ell = Ellipse(xy=(np.mean(x), np.mean(y)), width=width, height=height,
                      angle=angle, facecolor=facecolor, edgecolor=edgecolor, lw=lw, alpha=alpha)
        ax.add_patch(ell)

    # 1. PCA clusters (single) - use same palette_dict, centroid markers, cluster sizes
    fig, ax = plt.subplots(figsize=(10, 8))
    Xp = results['X_pca']
    labels = np.array(results['cluster_labels']).astype(int)
    colors = [palette_dict.get(int(c), (0.6, 0.6, 0.6)) for c in labels]
    ax.scatter(Xp[:, 0], Xp[:, 1], c=colors, s=160, alpha=0.9, edgecolors='k', linewidths=0.9, zorder=2)
    for c in unique_clusters:
        mask = labels == int(c)
        if mask.sum() == 0:
            continue
        cx, cy = Xp[mask].mean(axis=0)
        # removed sample count from label per request
        ax.scatter(cx, cy, marker='X', s=300, c=[palette_dict[int(c)]], edgecolor='k', linewidth=1.6, zorder=5)
        ax.text(cx, cy, f'  C{int(c)}', ha='left', va='center', **annot_kw)
        _draw_confidence_ellipse(Xp[mask, 0], Xp[mask, 1], ax, n_std=2.4477, facecolor=palette_dict[int(c)], edgecolor=None, alpha=0.12)
    ax.set_xlabel(f'PC1 ({results["explained_variance"][0]*100:.1f}%)', **label_kw)
    ax.set_ylabel(f'PC2 ({results["explained_variance"][1]*100:.1f}%)', **label_kw)
    ax.set_title('PCA Projection: Clusters', **title_kw)
    # bold and enlarge tick labels
    ax.tick_params(axis='both', which='major', labelsize=20)
    plt.setp(ax.get_xticklabels(), fontweight='bold')
    plt.setp(ax.get_yticklabels(), fontweight='bold')
    # thicken axes spines
    for spine in ax.spines.values():
        spine.set_linewidth(3.0)
    # move legend inside the plot area
    handles = [Line2D([0], [0], marker='o', color='w', label=f'Cluster {int(c)}', markerfacecolor=palette_dict[int(c)], markersize=12, markeredgecolor='k') for c in unique_clusters]
    ax.legend(handles=handles, title='Cluster', loc='upper left', frameon=True, fontsize=16)
    save_fig(fig, 'pca_clusters.png')
    
    # 2. Performance scatter (swap axes: x=Rate Retention Rate, y=Capacity Retention Rate)
    if 'Capacity Retention Rate' in df.columns and 'Rate Retention Rate' in df.columns:
        x_col = 'Rate Retention Rate'
        y_col = 'Capacity Retention Rate'
        fig, ax = plt.subplots(figsize=(10, 8))
        df_plot = df.copy()
        df_plot['cluster'] = df_plot['cluster'].astype(int)
        for c in unique_clusters:
            mask = df_plot['cluster'] == int(c)
            if mask.sum() == 0:
                continue
            ax.scatter(df_plot.loc[mask, x_col], df_plot.loc[mask, y_col],
                       color=palette_dict[int(c)], label=f'C{int(c)} (n={mask.sum()})',
                       s=100, edgecolor='k', linewidth=0.6, alpha=0.9, zorder=2)
            mean_x = df_plot.loc[mask, x_col].mean()
            mean_y = df_plot.loc[mask, y_col].mean()
            std_x = df_plot.loc[mask, x_col].std()
            std_y = df_plot.loc[mask, y_col].std()
            # keep errorbars and central marker, but remove textual mean annotation per request
            ax.errorbar(mean_x, mean_y, xerr=std_x, yerr=std_y, fmt='none', ecolor='k', elinewidth=1.5, capsize=6, alpha=0.95, zorder=4)
            ax.scatter(mean_x, mean_y, marker='X', s=260, c=[palette_dict[int(c)]], edgecolor='k', linewidth=1.6, zorder=5)
            _draw_confidence_ellipse(df_plot.loc[mask, x_col].values, df_plot.loc[mask, y_col].values, ax,
                                     n_std=2.4477, facecolor=palette_dict[int(c)], edgecolor=None, alpha=0.12)
        # Global regression and stats
        x_all = pd.to_numeric(df_plot[x_col], errors='coerce')
        y_all = pd.to_numeric(df_plot[y_col], errors='coerce')
        valid_mask = x_all.notna() & y_all.notna()
        if valid_mask.sum() >= 2:
            lr = _stats.linregress(x_all[valid_mask], y_all[valid_mask])
            r2 = lr.rvalue ** 2 if not np.isnan(lr.rvalue) else np.nan
            xs = np.linspace(x_all[valid_mask].min(), x_all[valid_mask].max(), 200)
            ys = lr.intercept + lr.slope * xs
            ax.plot(xs, ys, color='black', lw=2.0, linestyle='--', label=f'Fit: y={lr.slope:.3f}x+{lr.intercept:.3f}')
            stats_text = f'R\u00b2={r2:.3f}\npearson r={lr.rvalue:.3f}\np={lr.pvalue:.3e}'
            ax.text(0.98, 0.02, stats_text, transform=ax.transAxes, ha='right', va='bottom', fontsize=18, bbox=dict(facecolor='white', alpha=0.85))
        ax.set_xlabel(x_col, **label_kw)
        ax.set_ylabel(y_col, **label_kw)
        ax.set_title(f'{y_col} vs {x_col} (by cluster)', **title_kw)
        # bold and enlarge tick labels
        ax.tick_params(axis='both', which='major', labelsize=18)
        plt.setp(ax.get_xticklabels(), fontweight='bold')
        plt.setp(ax.get_yticklabels(), fontweight='bold')
        # thicken axes spines
        for spine in ax.spines.values():
            spine.set_linewidth(3.0)
        # move legend inside
        ax.legend(title='Cluster', loc='upper left', frameon=True, fontsize=16)
        save_fig(fig, 'performance_scatter_by_cluster.png')

    # remaining single-figure plots keep existing behavior but benefit from global font settings
    # 3. Modification type distribution by cluster (stacked percent) - single
    if 'Modification Types' in df.columns:
        cross_tab = pd.crosstab(df['cluster'], df['Modification Types'])
        cross_tab_pct = cross_tab.div(cross_tab.sum(axis=1), axis=0) * 100
        fig, ax = plt.subplots(figsize=(9, 6))
        cross_tab_pct.plot(kind='bar', stacked=True, ax=ax, colormap='tab20')
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Modification Types distribution by Cluster (%)')
        ax.legend(title='Modification Types', bbox_to_anchor=(1.02, 1), loc='upper left')
        save_fig(fig, 'modification_distribution_by_cluster.png')
    
    # 4. Anodic Materials by cluster (single)
    if 'Anodic Materials Types' in df.columns:
        anode_counts = df.groupby(['cluster', 'Anodic Materials Types']).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(10, 6))
        anode_counts.plot(kind='bar', stacked=True, ax=ax, colormap='Blues')
        ax.set_title('Anodic Materials Types by Cluster (count)')
        ax.set_ylabel('Count')
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        save_fig(fig, 'anodic_materials_by_cluster.png')
    
    # 5. Cathodic Materials by cluster (single)
    if 'Cathodic Materials Types' in df.columns:
        cathode_counts = df.groupby(['cluster', 'Cathodic Materials Types']).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(10, 6))
        cathode_counts.plot(kind='bar', stacked=True, ax=ax, colormap='Reds')
        ax.set_title('Cathodic Materials Types by Cluster (count)')
        ax.set_ylabel('Count')
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        save_fig(fig, 'cathodic_materials_by_cluster.png')
    
    # 6. Anode vs Cathode Conductivity scatter (if numeric)
    try:
        if ('Anodic Electrical Conductivity' in df.columns) and ('Cathodic Electrical Conductivity' in df.columns):
            an = pd.to_numeric(df['Anodic Electrical Conductivity'], errors='coerce')
            ca = pd.to_numeric(df['Cathodic Electrical Conductivity'], errors='coerce')
            valid = ~an.isna() & ~ca.isna()
            if valid.sum() > 2:
                fig, ax = plt.subplots(figsize=(8, 6))
                sc = ax.scatter(an[valid], ca[valid], c=df.loc[valid, 'cluster'], cmap='tab10', s=90, alpha=0.85)
                ax.set_xlabel('Anodic Electrical Conductivity')
                ax.set_ylabel('Cathodic Electrical Conductivity')
                ax.set_title('Anode vs Cathode Conductivity (colored by cluster)')
                plt.colorbar(sc, ax=ax, label='Cluster')
                save_fig(fig, 'anode_vs_cathode_conductivity.png')
    except Exception:
        pass
    
    # 7. Modification performance bar (Capacity retention mean ± std) - single
    if 'Modification Types' in df.columns and 'Capacity Retention Rate' in df.columns:
        mod_perf = df.groupby('Modification Types')['Capacity Retention Rate'].agg(['mean', 'std', 'count']).sort_values('mean', ascending=False)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(mod_perf.index, mod_perf['mean'], yerr=mod_perf['std'], capsize=6, color=plt.cm.Pastel1(range(len(mod_perf))))
        ax.set_ylabel('Capacity Retention Rate (mean ± std)')
        ax.set_title('Capacity Retention by Modification Type')
        save_fig(fig, 'modification_capacity_bar.png')
    
    # 8. Cluster size distribution (single)
    fig, ax = plt.subplots(figsize=(7, 5))
    sizes = df['cluster'].value_counts().sort_index()
    bars = ax.bar([f'Cluster {i}' for i in sizes.index], sizes.values, color=plt.cm.tab10(range(len(sizes))))
    ax.set_title('Cluster Size Distribution')
    ax.set_ylabel('Number of papers')
    for bar, cnt in zip(bars, sizes.values):
        ax.text(bar.get_x() + bar.get_width()/2, cnt + 0.1, str(cnt), ha='center', va='bottom')
    save_fig(fig, 'cluster_size_distribution.png')
    
    # 9. Hierarchical and cluster diagnostic visualizations (single-file outputs)
    # 9a. Dendrogram (if linkage matrix available)
    try:
        lm = results.get('linkage_matrix', None)
        if lm is not None:
            fig, ax = plt.subplots(figsize=(14, 6))
            ddata = dendrogram(lm, color_threshold=None, leaf_rotation=90., leaf_font_size=18., ax=ax)
            try:
                icoords = ddata.get('icoord', [])
                dcoords = ddata.get('dcoord', [])
                colors = ddata.get('color_list', [])
                for i, (xseg, yseg) in enumerate(zip(icoords, dcoords)):
                    # default orientation in this block is horizontal leaves (rotation=90)
                    is_root = (i == (len(icoords) - 1))
                    col = 'k' if is_root else (colors[i] if i < len(colors) else 'k')
                    ax.plot(xseg, yseg, color=col, linewidth=3.0, solid_capstyle='round', zorder=10)
            except Exception:
                pass

            # bold axis tick labels
            try:
                for tl in ax.get_xticklabels():
                    tl.set_fontsize(18)
                    tl.set_fontweight('bold')
                for tl in ax.get_yticklabels():
                    tl.set_fontsize(18)
                    tl.set_fontweight('bold')
            except Exception:
                pass

            # bold spines (background frame)
            try:
                for spine in ax.spines.values():
                    spine.set_linewidth(2.5)
            except Exception:
                pass

            # add legend for clusters
            try:
                if 'palette_dict' in locals():
                    from matplotlib.lines import Line2D
                    uniq = sorted(np.unique(results['cluster_labels']))
                    handles = [Line2D([0], [0], color=palette_dict.get(int(c), (0.6,0.6,0.6)), lw=6) for c in uniq]
                    labels = [f'C{int(c)}' for c in uniq]
                    lg = ax.legend(handles, labels, title='Cluster', loc='upper left', fontsize=20, title_fontsize=20, prop={'weight':'bold', 'size':20})
                    try:
                        lg.get_frame().set_linewidth(2.0)
                    except Exception:
                        pass
            except Exception:
                pass
            ax.set_title('Hierarchical Clustering Dendrogram', **title_kw)
            ax.set_xlabel('Sample index', **label_kw)
            ax.set_ylabel('Distance', **label_kw)
            save_fig(fig, 'dendrogram.png')
    except Exception:
        pass

    # 9b. Silhouette plot per-sample (requires transformed features)
    try:
        from sklearn.metrics import silhouette_samples
        X_for_sil = results.get('X_trans', None)
        if X_for_sil is not None and X_for_sil.shape[0] >= 3:
            labels_s = np.array(results['cluster_labels']).astype(int)
            if len(np.unique(labels_s)) > 1:
                sil_vals = silhouette_samples(X_for_sil, labels_s)
                fig, ax = plt.subplots(figsize=(10, 6))
                y_lower = 10
                for i, c in enumerate(sorted(np.unique(labels_s))):
                    ith_cluster_sil_vals = sil_vals[labels_s == c]
                    ith_cluster_sil_vals.sort()
                    size_cluster = ith_cluster_sil_vals.shape[0]
                    if size_cluster == 0:
                        continue
                    y_upper = y_lower + size_cluster
                    color = palette_dict.get(int(c), (0.6,0.6,0.6))
                    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_sil_vals, facecolor=color, alpha=0.8)
                    ax.text(-0.02, y_lower + 0.5 * size_cluster, f'C{int(c)}', va='center', fontsize=12, fontweight='bold')
                    y_lower = y_upper + 10
                ax.set_xlabel('Silhouette coefficient values', **label_kw)
                ax.set_ylabel('Cluster', **label_kw)
                ax.set_title('Silhouette Plot for the clusters', **title_kw)
                ax.axvline(x=np.mean(sil_vals), color='red', linestyle='--', linewidth=2)
                save_fig(fig, 'silhouette_plot.png')
    except Exception:
        pass

    # 9c. Cluster centroids heatmap (on transformed features)
    try:
        Xc = results.get('X_trans', None)
        fnames = results.get('feature_names_transformed', [])
        labels_h = np.array(results['cluster_labels']).astype(int)
        if Xc is not None and Xc.shape[1] > 0:
            centroids = []
            cluster_ids = sorted(np.unique(labels_h))
            for c in cluster_ids:
                mask = labels_h == int(c)
                if mask.sum() == 0:
                    centroids.append(np.zeros(Xc.shape[1]))
                else:
                    centroids.append(Xc[mask].mean(axis=0))
            centroids = np.vstack(centroids)
            cdf = pd.DataFrame(centroids, index=[f'Cluster {int(c)}' for c in cluster_ids], columns=fnames if fnames else [f'F{i}' for i in range(centroids.shape[1])])
            fig, ax = plt.subplots(figsize=(max(10, cdf.shape[1]//2), max(3, cdf.shape[0]*0.8)))
            sns.heatmap(cdf, cmap='vlag', center=0, cbar_kws={'label': 'Feature mean'}, ax=ax)
            ax.set_title('Cluster Centroids (transformed feature space)', **title_kw)
            ax.set_ylabel('Cluster', **label_kw)
            save_fig(fig, 'cluster_centroids_heatmap.png')
    except Exception:
        pass
    
    print("✓ All single-figure visualizations generated (fonts enlarged, legends improved)")
    
def analyze_updated_clusters(df):
    """
    Detailed analysis of clusters with updated structure
    """
    print("\n" + "="*70)
    print("CLUSTER ANALYSIS - UPDATED STRUCTURE")
    print("="*70)
    
    n_clusters = len(df['cluster'].unique())
    print(f"Total clusters: {n_clusters}")
    
    # Overall statistics
    print(f"\nOverall Dataset:")
    print(f"  Total papers: {len(df)}")
    
    if 'Modification Types' in df.columns:
        mod_dist = df['Modification Types'].value_counts()
        for mod_type, count in mod_dist.items():
            percentage = (count / len(df)) * 100
            print(f"  {mod_type}: {count} papers ({percentage:.1f}%)")
    
    # Analyze each cluster in detail
    dual_clusters = []
    uniform_clusters = []
    mixed_clusters = []
    
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        cluster_size = len(cluster_data)
        
        print(f"\n{'='*50}")
        print(f"CLUSTER {cluster_id} ANALYSIS")
        print(f"{'='*50}")
        print(f"Size: {cluster_size} papers ({cluster_size/len(df)*100:.1f}% of total)")
        
        # Modification type analysis
        if 'Modification Types' in df.columns:
            mod_dist = cluster_data['Modification Types'].value_counts()
            print(f"\nModification Type Distribution:")
            for mod_type, count in mod_dist.items():
                percentage = (count / cluster_size) * 100
                print(f"  {mod_type}: {count} papers ({percentage:.1f}%)")
            
            # Classify cluster
            dominant_mod = mod_dist.index[0]
            dominant_percentage = (mod_dist.iloc[0] / cluster_size) * 100
            
            if dominant_percentage >= 75:
                if dominant_mod == 'Dual':
                    print(f"  → Classification: Dual Modification Dominant")
                    dual_clusters.append(cluster_id)
                elif dominant_mod == 'Uniform':
                    print(f"  → Classification: Uniform Modification Dominant")
                    uniform_clusters.append(cluster_id)
            else:
                print(f"  → Classification: Mixed Modification Types")
                mixed_clusters.append(cluster_id)
        
        # Performance analysis
        if 'Capacity Retention Rate' in df.columns and 'Rate Retention Rate' in df.columns:
            cap_stats = cluster_data['Capacity Retention Rate'].describe()
            rate_stats = cluster_data['Rate Retention Rate'].describe()
            
            print(f"\nPerformance Analysis:")
            print(f"  Capacity Retention: {cap_stats['mean']:.3f} ± {cap_stats['std']:.3f}")
            print(f"  Rate Retention: {rate_stats['mean']:.3f} ± {rate_stats['std']:.3f}")
            
            # Performance tier
            avg_perf = (cap_stats['mean'] + rate_stats['mean']) / 2
            if avg_perf >= 0.90:
                tier = "EXCELLENT"
            elif avg_perf >= 0.85:
                tier = "GOOD"
            elif avg_perf >= 0.80:
                tier = "AVERAGE"
            else:
                tier = "NEEDS IMPROVEMENT"
            
            print(f"  Overall Performance: {tier} (avg: {avg_perf:.3f})")
        
        # Materials analysis
        materials_analysis = []
        if 'Anodic Materials Types' in df.columns:
            anode_materials = cluster_data['Anodic Materials Types'].value_counts()
            if len(anode_materials) > 0:
                top_anode = anode_materials.index[0]
                top_percentage = (anode_materials.iloc[0] / cluster_size) * 100
                materials_analysis.append(f"Anode: {top_anode} ({top_percentage:.1f}%)")
        
        if 'Cathodic Materials Types' in df.columns:
            cathode_materials = cluster_data['Cathodic Materials Types'].value_counts()
            if len(cathode_materials) > 0:
                top_cathode = cathode_materials.index[0]
                top_percentage = (cathode_materials.iloc[0] / cluster_size) * 100
                materials_analysis.append(f"Cathode: {top_cathode} ({top_percentage:.1f}%)")
        
        if materials_analysis:
            print(f"\nDominant Materials:")
            for analysis in materials_analysis:
                print(f"  {analysis}")
        
        # Conductivity analysis
        conductivity_analysis = []
        for cond_col, label in [('Anodic Electrical Conductivity', 'Anode'), 
                               ('Cathodic Electrical Conductivity', 'Cathode')]:
            if cond_col in df.columns:
                try:
                    conductivity = pd.to_numeric(cluster_data[cond_col], errors='coerce')
                    if not conductivity.isnull().all():
                        cond_mean = conductivity.mean()
                        cond_std = conductivity.std()
                        conductivity_analysis.append(f"{label}: {cond_mean:.3f} ± {cond_std:.3f}")
                except:
                    cond_mode = cluster_data[cond_col].mode()
                    if len(cond_mode) > 0:
                        conductivity_analysis.append(f"{label}: {cond_mode.iloc[0]}")
        
        if conductivity_analysis:
            print(f"\nElectrical Conductivity:")
            for analysis in conductivity_analysis:
                print(f"  {analysis}")
        
        # Representative papers
        if 'Title' in df.columns and cluster_size > 0:
            print(f"\nRepresentative Papers:")
            for i, title in enumerate(cluster_data['Title'].head(2)):
                short_title = title[:60] + "..." if len(title) > 60 else title
                print(f"  {i+1}. {short_title}")
    
    # Summary analysis
    print(f"\n{'='*70}")
    print("SUMMARY ANALYSIS")
    print(f"{'='*70}")
    
    if dual_clusters:
        print(f"✓ Dual Modification dominant clusters: {dual_clusters}")
    else:
        print("⚠ No pure Dual Modification clusters identified")
    
    if uniform_clusters:
        print(f"✓ Uniform Modification dominant clusters: {uniform_clusters}")
    
    if mixed_clusters:
        print(f"✓ Mixed Modification clusters: {mixed_clusters}")
    
    # Performance comparison
    if 'Modification Types' in df.columns and 'Capacity Retention Rate' in df.columns:
        dual_perf = df[df['Modification Types'] == 'Dual']['Capacity Retention Rate'].mean()
        uniform_perf = df[df['Modification Types'] == 'Uniform']['Capacity Retention Rate'].mean()
        
        if not pd.isna(dual_perf) and not pd.isna(uniform_perf):
            diff = dual_perf - uniform_perf
            advantage = (diff / uniform_perf) * 100 if uniform_perf != 0 else 0
            
            print(f"\nPerformance Comparison:")
            print(f"  Dual Modification: {dual_perf:.3f}")
            print(f"  Uniform Modification: {uniform_perf:.3f}")
            print(f"  Difference: {diff:+.3f}")
            
            if diff > 0:
                print(f"  → Dual Modification shows +{advantage:.1f}% advantage")
            elif diff < 0:
                print(f"  → Dual Modification shows {advantage:.1f}% disadvantage")
            else:
                print(f"  → No significant difference")
    
    # Design recommendations
    print(f"\n{'='*70}")
    print("DESIGN RECOMMENDATIONS")
    print(f"{'='*70}")
    
    if dual_clusters:
        for cluster_id in dual_clusters:
            cluster_data = df[df['cluster'] == cluster_id]
            
            print(f"\nFor Cluster {cluster_id} (Dual Modification):")
            
            # Material recommendations
            materials_rec = []
            if 'Anodic Materials Types' in cluster_data.columns:
                anode_mat = cluster_data['Anodic Materials Types'].mode()
                if len(anode_mat) > 0:
                    materials_rec.append(f"Anode: {anode_mat.iloc[0]}")
            
            if 'Cathodic Materials Types' in cluster_data.columns:
                cathode_mat = cluster_data['Cathodic Materials Types'].mode()
                if len(cathode_mat) > 0:
                    materials_rec.append(f"Cathode: {cathode_mat.iloc[0]}")
            
            if materials_rec:
                print(f"  Recommended materials: {', '.join(materials_rec)}")
            
            # Performance targets
            if 'Capacity Retention Rate' in cluster_data.columns:
                avg_cap = cluster_data['Capacity Retention Rate'].mean()
                print(f"  Target capacity: ≥ {avg_cap:.3f}")
    
    print(f"\nGeneral Design Strategy:")
    print(f"  1. For Dual Modification: Ensure synergistic anode-cathode interaction")
    print(f"  2. Material selection: Balance conductivity and stability")
    print(f"  3. Interface design: Optimize for both ion transport and reaction kinetics")
    
    # Note: exporting of transformed features and SVD handled in main after clustering

def export_detailed_results(df, results=None):
    """
    Export detailed analysis results to CSV files
    """
    import os
    from datetime import datetime
    
    # Create timestamped results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"Cluster_Analysis_Results_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    
    print(f"\nSaving results to: {results_dir}")
    
    # 1. Export cluster assignments
    cluster_file = os.path.join(results_dir, "cluster_assignments.csv")
    
    # Select relevant columns for export
    export_cols = [
        'Title', 'Capacity Retention Rate', 'Rate Retention Rate', 
        'Cathode', 'Separator Name', 'Modification Types',
        'Anodic Component', 'Anodic Materials Types', 'Anodic Electrical Conductivity',
        'Cathodic Component', 'Cathodic Materials Types', 'Cathodic Electrical Conductivity',
        'cluster'
    ]
    
    # Filter to existing columns only
    existing_cols = [col for col in export_cols if col in df.columns]
    
    if existing_cols:
        df[existing_cols].to_csv(cluster_file, index=False)
        print(f"✓ Cluster assignments saved: {cluster_file}")
    
    # 2. Export cluster statistics
    stats_file = os.path.join(results_dir, "cluster_statistics.csv")
    
    stats_data = []
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        
        stats = {
            'cluster_id': cluster_id,
            'n_papers': len(cluster_data),
            'percentage_of_total': (len(cluster_data) / len(df)) * 100
        }
        
        # Performance statistics
        perf_cols = ['Capacity Retention Rate', 'Rate Retention Rate']
        for col in perf_cols:
            if col in df.columns:
                stats.update({
                    f'{col}_mean': cluster_data[col].mean(),
                    f'{col}_std': cluster_data[col].std(),
                    f'{col}_min': cluster_data[col].min(),
                    f'{col}_max': cluster_data[col].max()
                })
        
        # Modification type statistics
        if 'Modification Types' in df.columns:
            mod_dist = cluster_data['Modification Types'].value_counts()
            for mod_type in mod_dist.index:
                stats[f'{mod_type}_count'] = mod_dist[mod_type]
                stats[f'{mod_type}_percentage'] = (mod_dist[mod_type] / len(cluster_data)) * 100
            
            if len(mod_dist) > 0:
                stats['dominant_modification'] = mod_dist.index[0]
                stats['dominant_modification_percentage'] = (mod_dist.iloc[0] / len(cluster_data)) * 100
        
        # Materials statistics
        materials_cols = ['Anodic Materials Types', 'Cathodic Materials Types']
        for col in materials_cols:
            if col in df.columns:
                mat_dist = cluster_data[col].value_counts()
                if len(mat_dist) > 0:
                    stats[f'{col}_dominant'] = mat_dist.index[0]
                    stats[f'{col}_dominant_percentage'] = (mat_dist.iloc[0] / len(cluster_data)) * 100
        
        stats_data.append(stats)
    
    stats_df = pd.DataFrame(stats_data)
    stats_df.to_csv(stats_file, index=False)
    print(f"✓ Cluster statistics saved: {stats_file}")
    
    # 3. Export modification type performance comparison
    if 'Modification Types' in df.columns and 'Capacity Retention Rate' in df.columns:
        compare_file = os.path.join(results_dir, "modification_performance_comparison.csv")
        
        performance_comparison = df.groupby('Modification Types').agg({
            'Capacity Retention Rate': ['count', 'mean', 'std', 'min', 'max'],
            'Rate Retention Rate': ['mean', 'std'] if 'Rate Retention Rate' in df.columns else None
        }).round(4)
        
        # Flatten multi-index columns
        performance_comparison.columns = ['_'.join(col).strip() for col in performance_comparison.columns.values]
        performance_comparison.to_csv(compare_file)
        print(f"✓ Modification performance comparison saved: {compare_file}")
    
    # 4. Export design recommendations
    rec_file = os.path.join(results_dir, "design_recommendations.txt")
    
    with open(rec_file, 'w', encoding='utf-8') as f:
        f.write("DESIGN RECOMMENDATIONS BASED ON CLUSTER ANALYSIS\n")
        f.write("=" * 50 + "\n\n")
        
        # Overall recommendations
        f.write("OVERALL RECOMMENDATIONS:\n")
        f.write("- For high performance: Focus on Dual Modification designs\n")
        f.write("- Material selection: Balance anode and cathode properties\n")
        f.write("- Conductivity: Optimize for both electronic and ionic transport\n\n")
        
        # Cluster-specific recommendations
        f.write("CLUSTER-SPECIFIC RECOMMENDATIONS:\n")
        
        for cluster_id in sorted(df['cluster'].unique()):
            cluster_data = df[df['cluster'] == cluster_id]
            mod_type = cluster_data['Modification Types'].mode().iloc[0] if 'Modification Types' in df.columns else "Unknown"
            
            f.write(f"\nCluster {cluster_id} ({mod_type} dominant):\n")
            f.write(f"- Size: {len(cluster_data)} papers\n")
            
            # Performance
            if 'Capacity Retention Rate' in cluster_data.columns:
                avg_cap = cluster_data['Capacity Retention Rate'].mean()
                f.write(f"- Target capacity retention: {avg_cap:.3f}\n")
            
            # Materials
            materials_info = []
            for mat_col, label in [('Anodic Materials Types', 'Anode'), 
                                  ('Cathodic Materials Types', 'Cathode')]:
                if mat_col in df.columns:
                    mat_mode = cluster_data[mat_col].mode()
                    if len(mat_mode) > 0:
                        materials_info.append(f"{label}: {mat_mode.iloc[0]}")
            
            if materials_info:
                f.write(f"- Recommended materials: {', '.join(materials_info)}\n")
    
    print(f"✓ Design recommendations saved: {rec_file}")
    # 5. Export transformed features (if provided in results)
    if results is not None:
        try:
            X_trans = results.get('X_trans', None)
            fnames = results.get('feature_names_transformed', [])
            if X_trans is not None:
                try:
                    feats_df = pd.DataFrame(X_trans, columns=fnames if len(fnames) == X_trans.shape[1] else [f'F{i}' for i in range(X_trans.shape[1])])
                except Exception:
                    feats_df = pd.DataFrame(X_trans)
                feats_file = os.path.join(results_dir, 'features_transformed.csv')
                feats_df.to_csv(feats_file, index=False)
                print(f"✓ Transformed features saved: {feats_file}")
        except Exception:
            pass

        # 6. Export SVD info (if present)
        try:
            svd_info = results.get('svd_info', None)
            if svd_info:
                comps = svd_info.get('components', None)
                iv = svd_info.get('explained_variance_ratio', None)
                input_names = svd_info.get('input_feature_names', [])
                if comps is not None:
                    try:
                        comps_df = pd.DataFrame(comps, columns=input_names if len(input_names) == comps.shape[1] else [f'InFeat{i}' for i in range(comps.shape[1])])
                    except Exception:
                        comps_df = pd.DataFrame(comps)
                    comps_file = os.path.join(results_dir, 'svd_components.csv')
                    comps_df.to_csv(comps_file)
                    print(f"✓ SVD components saved: {comps_file}")
                if iv is not None:
                    iv_df = pd.DataFrame({'explained_variance_ratio': iv})
                    iv_file = os.path.join(results_dir, 'svd_explained_variance_ratio.csv')
                    iv_df.to_csv(iv_file, index=False)
                    print(f"✓ SVD explained variance saved: {iv_file}")
        except Exception:
            pass
    # 7. Export dendrogram / hierarchical clustering data (linkage, leaves, params, optional pdist)
    if results is not None:
        try:
            lm = results.get('linkage_matrix', None)
            if lm is not None:
                # linkage matrix to CSV
                lm_df = pd.DataFrame(lm, columns=['idx1', 'idx2', 'distance', 'sample_count'])
                lm_file = os.path.join(results_dir, 'linkage_matrix.csv')
                lm_df.to_csv(lm_file, index=False)
                print(f"✓ Linkage matrix saved: {lm_file}")

                # dendrogram leaves order (no plot)
                try:
                    from scipy.cluster.hierarchy import dendrogram as _dendrogram
                    dendro = _dendrogram(lm, no_plot=True)
                    leaves = dendro.get('leaves', None)
                    icoord = dendro.get('icoord', None)
                    dcoord = dendro.get('dcoord', None)
                    if leaves is not None:
                        leaves_df = pd.DataFrame({'leaf_order': leaves})
                        leaves_file = os.path.join(results_dir, 'dendrogram_leaves.csv')
                        leaves_df.to_csv(leaves_file, index=False)
                        print(f"✓ Dendrogram leaves saved: {leaves_file}")
                    # save coordinates optionally
                    if icoord is not None and dcoord is not None:
                        coords_df = pd.DataFrame({'icoord': [str(x) for x in icoord], 'dcoord': [str(x) for x in dcoord]})
                        coords_file = os.path.join(results_dir, 'dendrogram_coords.csv')
                        coords_df.to_csv(coords_file, index=False)
                        print(f"✓ Dendrogram coordinates saved: {coords_file}")
                except Exception:
                    pass

            # hierarchical params
            hparams = results.get('hierarchical_params', None)
            if hparams is not None:
                import json
                h_file = os.path.join(results_dir, 'hierarchical_params.json')
                with open(h_file, 'w', encoding='utf-8') as hf:
                    json.dump(hparams, hf, ensure_ascii=False, indent=2)
                print(f"✓ Hierarchical clustering params saved: {h_file}")

            # condensed distances if available (save as npy and csv if small)
            cd = results.get('condensed_distances', None)
            if cd is not None:
                try:
                    import numpy as _np
                    cd_file = os.path.join(results_dir, 'condensed_distances.npy')
                    _np.save(cd_file, cd)
                    print(f"✓ Condensed pairwise distances saved (npy): {cd_file}")
                    # also CSV if not too large
                    if cd.size <= 1000000:
                        cd_csv = os.path.join(results_dir, 'condensed_distances.csv')
                        _np.savetxt(cd_csv, cd, delimiter=',')
                        print(f"✓ Condensed pairwise distances saved (csv): {cd_csv}")
                except Exception:
                    pass
        except Exception:
            pass
    print(f"\n🎯 All results successfully exported to: {results_dir}")

# Ensure main execution block is present
if __name__ == "__main__":
    main()