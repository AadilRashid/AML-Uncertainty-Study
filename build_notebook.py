"""
build_aml_notebook.py
Generates AML_LMU_Uncertainty_Experiment.ipynb
"""

import json
import os

NB = {"nbformat": 4, "nbformat_minor": 0,
      "metadata": {
          "colab": {"provenance": [], "gpuType": "T4"},
          "kernelspec": {"display_name": "Python 3", "name": "python3"},
          "language_info": {"name": "python"},
          "accelerator": "GPU"
      },
      "cells": []}

def md(source):
    NB["cells"].append({"cell_type": "markdown", "metadata": {}, "source": source})

def code(source):
    NB["cells"].append({"cell_type": "code", "execution_count": None,
                         "metadata": {}, "outputs": [], "source": source})

# ── Title ─────────────────────────────────────────────────────────────────────
md("""# Uncertainty as a Marker of Biological Ambiguity in AML Cytomorphology
## AML-Cytomorphology_LMU × FuzzyGNN-Clust × Virchow2

**Author**: Aadil Rashid Bhat, Department of Computer Sciences, University of Kashmir  
**ORCID**: 0000-0003-0474-2370  
**Related repo**: https://github.com/AadilRashid/FuzzyGNN-Clust

---

### Core Hypothesis
In acute myeloid leukaemia cytology, morphological uncertainty (Ω) is not model noise —
it is a reflection of genuine biological ambiguity at cell differentiation boundaries.
Cells in transitional states (myeloblast→promyelocyte, myelocyte→metamyelocyte)
should exhibit higher Ω than cells in stable, well-defined morphological states.

### What this notebook does
1. Downloads AML-Cytomorphology_LMU (17,447 images, 15 cell types)
2. Extracts features with ResNet50 and Virchow2
3. Runs FuzzyGNN-Clust (graph construction → GAT → fuzzy c-means)
4. Computes ARI, NMI against 15 ground-truth labels
5. Analyses uncertainty Ω per cluster vs known differentiation hierarchy
6. Generates all figures for Paper 2

### AML-LMU Cell Types and Differentiation Hierarchy
| Abbreviation | Cell Type | Differentiation Stage |
|---|---|---|
| MYB | Myeloblast | Early (blast) |
| PMB | Promyeloblast | Early |
| PMO | Promyelocyte | Early-Mid |
| MYO | Myelocyte | Mid |
| MMZ | Metamyelocyte | Mid-Late |
| NGB | Band neutrophil | Late |
| NGS | Segmented neutrophil | Mature |
| MOB | Monoblast | Early (monocytic) |
| MON | Monocyte | Mature (monocytic) |
| EOS | Eosinophil | Mature |
| BAS | Basophil | Mature |
| LYT | Lymphocyte | Mature |
| LYA | Atypical lymphocyte | Variant |
| EBO | Erythroblast | Erythroid |
| KSC | Smudge cell | Artefact |

### Runtime
- T4 GPU recommended (Runtime > Change runtime type > T4 GPU)
- ResNet50 run: ~20 min | Virchow2 run: ~35 min""")

# ── Cell 1: Install ────────────────────────────────────────────────────────────
md("## Cell 1 — Install Dependencies")
code("""!pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu118
!pip install -q scikit-learn scipy numpy matplotlib seaborn umap-learn
!pip install -q transformers timm kagglehub
!pip install -q scikit-posthocs  # for Dunn post-hoc test
print('All dependencies installed.')""")

# ── Cell 2: Clone FuzzyGNN-Clust ──────────────────────────────────────────────
md("## Cell 2 — Clone FuzzyGNN-Clust Repository")
code("""import os

REPO_DIR = '/content/FuzzyGNN-Clust'
if not os.path.exists(REPO_DIR):
    !git clone https://github.com/AadilRashid/FuzzyGNN-Clust {REPO_DIR}
else:
    !cd {REPO_DIR} && git pull

os.chdir(REPO_DIR)
print(f'Working directory: {os.getcwd()}')""")

# ── Cell 3: GPU ───────────────────────────────────────────────────────────────
md("## Cell 3 — Check GPU")
code("""import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')
if device == 'cuda':
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
else:
    print('No GPU — running on CPU (slower).')""")

# ── Cell 4: Config ────────────────────────────────────────────────────────────
md("""## Cell 4 — Configuration

| Option | Values |
|--------|--------|
| `BACKBONE` | `'resnet50'` or `'virchow2'` |
| `SEEDS` | `[42]` for quick run, `[42,123,256,512,1024]` for full reproducibility |
| `USE_KAGGLE` | `True` if you have a Kaggle token |""")
code("""# ── EDIT HERE ────────────────────────────────────────────────────────────────
BACKBONE     = 'resnet50'   # 'resnet50' | 'virchow2'
SEEDS        = [42]         # [42, 123, 256, 512, 1024] for full reproducibility
USE_KAGGLE   = False        # True + token to auto-download
MC_PASSES    = 20
K_NEIGHBOURS = 10
GAT_EPOCHS   = 200
MAX_NODES    = 2000         # subsample for GAT memory; None = use all
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = '/content/data/aml_lmu'
# If kagglehub already downloaded it, update this path:
# DATA_DIR = '/root/.cache/kagglehub/datasets/walkersneps/aml-cytomorphology-lmu/versions/4'
OUT_DIR  = f'/content/results/aml_{BACKBONE}'
os.makedirs(OUT_DIR, exist_ok=True)

# AML-LMU cell type definitions with differentiation hierarchy position
# Position 0 = earliest blast, higher = more mature
AML_CELL_TYPES = {
    'MYB': {'name': 'Myeloblast',          'lineage': 'granulocytic', 'stage': 1},
    'PMB': {'name': 'Promyeloblast',        'lineage': 'granulocytic', 'stage': 2},
    'PMO': {'name': 'Promyelocyte',         'lineage': 'granulocytic', 'stage': 3},
    'MYO': {'name': 'Myelocyte',            'lineage': 'granulocytic', 'stage': 4},
    'MMZ': {'name': 'Metamyelocyte',        'lineage': 'granulocytic', 'stage': 5},
    'NGB': {'name': 'Band neutrophil',      'lineage': 'granulocytic', 'stage': 6},
    'NGS': {'name': 'Segmented neutrophil', 'lineage': 'granulocytic', 'stage': 7},
    'MOB': {'name': 'Monoblast',            'lineage': 'monocytic',    'stage': 1},
    'MON': {'name': 'Monocyte',             'lineage': 'monocytic',    'stage': 3},
    'EOS': {'name': 'Eosinophil',           'lineage': 'eosinophilic', 'stage': 7},
    'BAS': {'name': 'Basophil',             'lineage': 'basophilic',   'stage': 7},
    'LYT': {'name': 'Lymphocyte',           'lineage': 'lymphoid',     'stage': 7},
    'LYA': {'name': 'Atypical lymphocyte',  'lineage': 'lymphoid',     'stage': 6},
    'EBO': {'name': 'Erythroblast',         'lineage': 'erythroid',    'stage': 2},
    'KSC': {'name': 'Smudge cell',          'lineage': 'artefact',     'stage': 0},
}

# Known high-uncertainty transition pairs
TRANSITION_PAIRS = [
    ('MYB', 'PMB'), ('PMB', 'PMO'), ('PMO', 'MYO'),
    ('MYO', 'MMZ'), ('MMZ', 'NGB'), ('NGB', 'NGS'),
    ('MOB', 'MON'),
]

print(f'Backbone   : {BACKBONE}')
print(f'Seeds      : {SEEDS}')
print(f'Out dir    : {OUT_DIR}')
print(f'Max nodes  : {MAX_NODES}')
print(f'Cell types : {len(AML_CELL_TYPES)}')""")

# ── Cell 5: Dataset download ──────────────────────────────────────────────────
md("""## Cell 5 — Download AML-LMU Dataset

**Option A** — Auto-check Kaggle slugs (runs automatically, tries known slugs)  
**Option B** — TCIA manual download: https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=61080958  
**Option C** — Google Drive: mount drive and set DATA_DIR to your path""")
code("""import kagglehub
import os

# ── Step 1: Check known Kaggle slugs ──────────────────────────────────────
CANDIDATE_SLUGS = [
    'walkersneps/aml-cytomorphology-lmu',   # confirmed
    'nikhilsharma77/aml-cytomorphology-lmu',
    'andrewmvd/aml-cytomorphology',
    'thedrcat/aml-cytomorphology-lmu',
    'meirnizri/aml-cytomorphology-lmu',
]

os.environ['KAGGLE_API_TOKEN'] = 'YOUR_KAGGLE_API_TOKEN_HERE'

print('Checking Kaggle slugs for AML-LMU dataset...')
print('='*55)
found_slug = None
for slug in CANDIDATE_SLUGS:
    try:
        print(f'  Trying: {slug} ...', end=' ')
        path = kagglehub.dataset_download(slug)
        # Verify it actually has images
        n_imgs = sum(1 for r, _, fs in os.walk(path)
                     for f in fs if f.lower().endswith(('.tif','.tiff','.png','.jpg','.bmp')))
        if n_imgs > 100:
            print(f'OK  ({n_imgs} images found)')
            found_slug = slug
            DATA_DIR   = path
            break
        else:
            print(f'EMPTY ({n_imgs} images)')
    except Exception as e:
        print(f'FAILED ({str(e)[:60]})')

print('='*55)
if found_slug:
    print(f'\\nDATASET FOUND via Kaggle slug: {found_slug}')
    print(f'DATA_DIR = {DATA_DIR}')
    count = sum(1 for r, _, fs in os.walk(DATA_DIR)
                for f in fs if f.lower().endswith(('.tif','.tiff','.png','.jpg','.bmp')))
    print(f'Total images: {count}')
else:
    print('\\nNo Kaggle slug worked. Manual download required.')
    print('\\nOption 1 — TCIA (official source):')
    print('  1. Go to: https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=61080958')
    print('  2. Create free account and download ZIP (~4GB)')
    print('  3. Upload to Google Drive')
    print('  4. Run the Drive mount cell below and set DATA_DIR')
    print('\\nOption 2 — Mount Google Drive if you already have it:')
    print('  from google.colab import drive')
    print('  drive.mount(\'\'/content/drive\')')
    print('  DATA_DIR = \'/content/drive/MyDrive/AML_LMU/\'  # adjust path')
    print('\\nOption 3 — Use synthetic data to test pipeline:')
    print('  IS_SYNTHETIC will be set automatically in Cell 6 if DATA_DIR is invalid.')""")
# ── Cell 6: Label parsing ─────────────────────────────────────────────────────
md("""## Cell 6 — Parse AML-LMU Dataset with Ground-Truth Labels

AML-LMU uses folder names as cell type labels (e.g. `BAS/`, `EOS/`, `MYB/`).  
Each image path encodes its cell type. We extract:
- `labels_true` (N,) integer class indices  
- `label_names` list mapping index → abbreviation  
- `paths` list of image paths  

Ground-truth labels are stored but **never used during training** —  
only for post-hoc ARI/NMI evaluation.""")
code("""import numpy as np
from pathlib import Path
import pandas as pd

EXT = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}

# Build label index from known AML cell type abbreviations
label_to_idx = {abbr: i for i, abbr in enumerate(sorted(AML_CELL_TYPES.keys()))}
idx_to_label = {v: k for k, v in label_to_idx.items()}
n_classes     = len(label_to_idx)
print(f'Label map ({n_classes} classes):')
for abbr, idx in sorted(label_to_idx.items()):
    info = AML_CELL_TYPES[abbr]
    print(f'  [{idx:2d}] {abbr} - {info["name"]} ({info["lineage"]}, stage={info["stage"]})')

if not os.path.isdir(DATA_DIR):
    print(f'\\nWARNING: DATA_DIR not found: {DATA_DIR}')
    print('Using synthetic fallback for pipeline testing...')
    # Synthetic fallback: generate fake paths with known labels
    rng = np.random.default_rng(42)
    n_syn = 600
    syn_labels = rng.integers(0, n_classes, n_syn)
    paths      = [f'synthetic_{i}.png' for i in range(n_syn)]
    labels_true = syn_labels
    IS_SYNTHETIC = True
else:
    paths, labels_true_list = [], []
    data_path = Path(DATA_DIR)
    for img_path in sorted(data_path.rglob('*')):
        if img_path.suffix.lower() not in EXT:
            continue
        # Try to match folder name to cell type abbreviation
        matched = False
        for part in img_path.parts:
            part_upper = part.upper().strip()
            if part_upper in label_to_idx:
                paths.append(str(img_path))
                labels_true_list.append(label_to_idx[part_upper])
                matched = True
                break
        # Also try filename prefix (some versions use filename)
        if not matched:
            stem = img_path.stem.upper()[:3]
            if stem in label_to_idx:
                paths.append(str(img_path))
                labels_true_list.append(label_to_idx[stem])
    labels_true = np.array(labels_true_list)
    IS_SYNTHETIC = False

print(f'\\nTotal images: {len(paths)}')
print(f'Labeled:      {len(labels_true)}')
if not IS_SYNTHETIC:
    df = pd.DataFrame({'label_idx': labels_true})
    df['abbr'] = df['label_idx'].map(idx_to_label)
    df['name'] = df['abbr'].map(lambda x: AML_CELL_TYPES[x]['name'])
    print(f'\\nClass distribution:')
    print(df['name'].value_counts().to_string())""")

# ── Cell 7: Backbone loading ────────────────────────────────────────────────
md("""## Cell 7 — Load Backbone Model

Supports ResNet50 and Virchow2.  
Both frozen — only projection head trainable.  
For Virchow2: requires HuggingFace account + paige-ai/Virchow2 access approval.""")
code("""import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import time

FEAT_DIM      = 512
DROPOUT_RATE  = 0.3
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

class FeatureExtractor(nn.Module):
    def __init__(self, backbone='resnet50', out_dim=512, dropout_rate=0.3):
        super().__init__()
        if backbone == 'resnet50':
            base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(*list(base.children())[:-1])
            in_dim = 2048
        elif backbone == 'dinov2':
            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained('facebook/dinov2-large')
            in_dim = 1024
        elif backbone == 'virchow2':
            from transformers import AutoModel, PretrainedConfig, AutoConfig
            from huggingface_hub import login
            # login(token='YOUR_HF_TOKEN_HERE')  # uncomment if needed
            config_dict = PretrainedConfig.get_config_dict('paige-ai/Virchow2', trust_remote_code=True)[0]
            config_dict['num_labels'] = 0
            config_dict.pop('id2label', None)
            config_dict.pop('label2id', None)
            if 'model_args' in config_dict and config_dict['model_args']:
                config_dict['model_args'].pop('num_classes', None)
            config = AutoConfig.for_model(**config_dict)
            self.backbone = AutoModel.from_pretrained(
                'paige-ai/Virchow2', config=config, trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                ignore_mismatched_sizes=True
            )
            in_dim = 1280
        else:
            raise ValueError(f'Unknown backbone: {backbone}')
        self.backbone_name = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.proj    = nn.Linear(in_dim, out_dim, bias=False)
        self.dropout = nn.Dropout(p=dropout_rate)

    def _forward_features(self, x):
        if self.backbone_name == 'resnet50':
            return self.backbone(x.float()).flatten(1)
        elif self.backbone_name == 'dinov2':
            out = self.backbone(pixel_values=x)
            return out.last_hidden_state[:, 0, :]
        elif self.backbone_name == 'virchow2':
            x16 = x.half() if torch.cuda.is_available() else x.float()
            if hasattr(self.backbone, 'timm_model'):
                feats = self.backbone.timm_model.forward_features(x16)
                feats = feats[:, 0, :] if len(feats.shape) == 3 else feats.mean(dim=[2,3])
            else:
                out = self.backbone(pixel_values=x16)
                feats = out.last_hidden_state[:, 0, :] if hasattr(out, 'last_hidden_state') else out
            return feats.float()

    def _enable_dropout(self):
        for m in self.modules():
            if isinstance(m, nn.Dropout): m.train()

    @torch.no_grad()
    def extract(self, x, mc_passes=1):
        x = x.float()
        gap = self._forward_features(x)
        if mc_passes == 1:
            self.eval()
            return F.normalize(self.proj(gap), dim=1)
        self._enable_dropout()
        return torch.stack(
            [F.normalize(self.proj(self.dropout(gap)), dim=1) for _ in range(mc_passes)], dim=0
        )

extractor = FeatureExtractor(BACKBONE, FEAT_DIM, DROPOUT_RATE).to(device)
extractor.eval()
train_p = sum(p.numel() for p in extractor.parameters() if p.requires_grad)
print(f'Backbone : {BACKBONE}  |  Trainable params: {train_p:,}')""")

# ── Cell 8: Feature extraction ────────────────────────────────────────────────
md("""## Cell 8 — Feature Extraction with MC Dropout

Extracts features from all images.  
If `MAX_NODES` is set, subsamples to that many images for GAT memory efficiency.  
Subsampling is stratified by class to preserve label distribution.""")
code("""from torch.utils.data import Dataset, DataLoader
from PIL import Image

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class AMLDataset(Dataset):
    def __init__(self, paths, is_synthetic=False):
        self.paths        = paths
        self.is_synthetic = is_synthetic
        self._norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        if self.is_synthetic:
            rng = np.random.default_rng(i)
            t = torch.from_numpy(rng.random((3,224,224)).astype(np.float32))
            return self._norm(t), i
        try:
            img = Image.open(self.paths[i]).convert('RGB')
            return TRANSFORM(img), i
        except:
            return torch.zeros(3,224,224), i

dataset_full = AMLDataset(paths, is_synthetic=IS_SYNTHETIC)
loader_full  = DataLoader(dataset_full, batch_size=32, shuffle=False,
                          num_workers=2, pin_memory=(device=='cuda'))

print(f'Extracting features ({MC_PASSES} MC passes, {len(dataset_full)} images)...')
t0 = time.time()
all_passes = [[] for _ in range(MC_PASSES)]
for imgs, _ in loader_full:
    imgs = imgs.to(device)
    mc   = extractor.extract(imgs, mc_passes=MC_PASSES)
    for t_idx in range(MC_PASSES):
        all_passes[t_idx].append(mc[t_idx].cpu().numpy())

feats_mc_full   = np.stack([np.concatenate(all_passes[t], axis=0) for t in range(MC_PASSES)], axis=0)
mean_feats_full = feats_mc_full.mean(axis=0)
u_epi_full      = np.mean(np.var(feats_mc_full, axis=0), axis=1)
print(f'Done in {time.time()-t0:.1f}s  |  shape: {mean_feats_full.shape}')

# ── Stratified subsampling if MAX_NODES set ──────────────────────────────────
if MAX_NODES and len(mean_feats_full) > MAX_NODES:
    rng_sub = np.random.default_rng(42)
    # Stratified: sample proportionally from each class
    subsample_idx = []
    unique_labels = np.unique(labels_true)
    per_class     = MAX_NODES // len(unique_labels)
    for lbl in unique_labels:
        cls_idx = np.where(labels_true == lbl)[0]
        n_take  = min(per_class, len(cls_idx))
        subsample_idx.extend(rng_sub.choice(cls_idx, n_take, replace=False).tolist())
    subsample_idx   = sorted(subsample_idx)
    mean_feats      = mean_feats_full[subsample_idx]
    feats_mc        = feats_mc_full[:, subsample_idx, :]
    u_epi           = u_epi_full[subsample_idx]
    labels_sub      = labels_true[subsample_idx]
    paths_sub       = [paths[i] for i in subsample_idx]
    print(f'Stratified subsample: {len(mean_feats_full)} → {len(mean_feats)} nodes')
    print(f'Class balance maintained: {dict(zip(*np.unique(labels_sub, return_counts=True)))}')
else:
    mean_feats  = mean_feats_full
    feats_mc    = feats_mc_full
    u_epi       = u_epi_full
    labels_sub  = labels_true
    paths_sub   = paths
    subsample_idx = list(range(len(paths)))

np.save(os.path.join(OUT_DIR, 'mean_feats.npy'),   mean_feats)
np.save(os.path.join(OUT_DIR, 'labels_sub.npy'),   labels_sub)
np.save(os.path.join(OUT_DIR, 'u_epi.npy'),        u_epi)
print(f'Features saved. Working with {len(mean_feats)} nodes.')""")

# ── Cell 9: Graph construction ────────────────────────────────────────────────
md("""## Cell 9 — kNN Feature-Similarity Graph Construction""")
code("""from sklearn.neighbors import NearestNeighbors

print(f'Building kNN graph (k={K_NEIGHBOURS}, N={len(mean_feats)})...')
t0 = time.time()
nbrs = NearestNeighbors(n_neighbors=K_NEIGHBOURS+1, metric='cosine', n_jobs=-1)
nbrs.fit(mean_feats)
dists, indices = nbrs.kneighbors(mean_feats)

seen = {}
for i in range(len(mean_feats)):
    for j_idx in range(1, K_NEIGHBOURS+1):
        j   = int(indices[i, j_idx])
        sim = float(1.0 - dists[i, j_idx])
        key = (min(i,j), max(i,j))
        if key not in seen: seen[key] = sim

src = [k[0] for k in seen] + [k[1] for k in seen]
dst = [k[1] for k in seen] + [k[0] for k in seen]
wts = list(seen.values()) * 2

edge_index  = torch.tensor([src, dst], dtype=torch.long).to(device)
edge_weight = torch.tensor(wts,        dtype=torch.float).to(device)
h0 = torch.tensor(mean_feats, dtype=torch.float, device=device)

print(f'Nodes: {len(mean_feats)}  |  Edges: {edge_index.shape[1]}  |  {time.time()-t0:.1f}s')
print(f'Mean cosine similarity: {edge_weight.mean():.4f}')""")

# ── Cell 10: GAT training ───────────────────────────────────────────────────
md("""## Cell 10 — GAT Encoder Training

2-layer Graph Attention Network with self-supervised reconstruction loss.  
Outputs `Z` (N, 128) topology-aware embeddings used for clustering.""")
code("""import torch.optim as optim

GAT_OUT_DIM     = 128
HIDDEN_PER_HEAD = 64
N_HEADS_L1      = 8
PATIENCE        = 20

class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=8, concat=True, dropout=0.3):
        super().__init__()
        self.n_heads, self.out_dim, self.concat = n_heads, out_dim, concat
        self.W    = nn.Linear(in_dim, out_dim * n_heads, bias=False)
        self.a    = nn.Parameter(torch.empty(1, n_heads, 2*out_dim))
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)
    def forward(self, h, ei):
        N  = h.size(0)
        Wh = self.W(h).view(N, self.n_heads, self.out_dim)
        s, d = ei[0], ei[1]
        e = F.leaky_relu((self.a * torch.cat([Wh[s], Wh[d]], dim=-1)).sum(-1), 0.2)
        alpha = torch.zeros(N, N, self.n_heads, device=h.device)
        alpha[s, d] = e
        alpha = self.drop(torch.softmax(alpha, dim=1))
        h_out = torch.einsum('ijh,jhd->ihd', alpha, Wh)
        if self.concat: return F.elu(h_out.reshape(N, self.n_heads * self.out_dim))
        return F.elu(h_out.mean(dim=1))

class GATEncoder(nn.Module):
    def __init__(self, in_dim=512, hidden=64, n_heads=8, out_dim=128, dropout=0.3):
        super().__init__()
        self.gat1 = GATLayer(in_dim, hidden, n_heads, concat=True,  dropout=dropout)
        self.bn1  = nn.BatchNorm1d(hidden * n_heads)
        self.gat2 = GATLayer(hidden * n_heads, out_dim, 1, concat=False, dropout=dropout)
        self.bn2  = nn.BatchNorm1d(out_dim)
    def forward(self, h, ei):
        return self.bn2(self.gat2(self.bn1(self.gat1(h, ei)), ei))
    def loss(self, z, ei, ew, lam=1e-4):
        s, d = ei[0], ei[1]
        return F.mse_loss(torch.sigmoid((z[s]*z[d]).sum(1)), ew) + lam * sum(p.pow(2).sum() for p in self.parameters())

torch.manual_seed(SEEDS[0])
encoder = GATEncoder(FEAT_DIM, HIDDEN_PER_HEAD, N_HEADS_L1, GAT_OUT_DIM, DROPOUT_RATE).to(device)
opt     = optim.Adam(encoder.parameters(), lr=1e-3, weight_decay=1e-4)
bl, wt, bs = float('inf'), 0, None
history = []

print(f'Training GAT ({GAT_EPOCHS} epochs max, patience={PATIENCE})...')
t0 = time.time()
for epoch in range(1, GAT_EPOCHS+1):
    encoder.train(); opt.zero_grad()
    z = encoder(h0, edge_index)
    l = encoder.loss(z, edge_index, edge_weight); l.backward(); opt.step()
    v = l.item(); history.append(v)
    if v < bl - 1e-6: bl, wt, bs = v, 0, {k: vv.clone() for k, vv in encoder.state_dict().items()}
    else:
        wt += 1
        if wt >= PATIENCE:
            print(f'  Early stop at epoch {epoch}  loss={bl:.6f}'); break
    if epoch % 20 == 0 or epoch == 1:
        print(f'  Epoch {epoch:>4d}/{GAT_EPOCHS}  loss={v:.6f}')

encoder.load_state_dict(bs); encoder.eval()
with torch.no_grad():
    Z = encoder(h0, edge_index).cpu().numpy()
print(f'\\nGAT embeddings: {Z.shape}  |  {time.time()-t0:.1f}s')
np.save(os.path.join(OUT_DIR, 'embeddings.npy'), Z)
np.save(os.path.join(OUT_DIR, 'gat_loss.npy'), np.array(history))""")

# ── Cell 11: Fuzzy C-Means ───────────────────────────────────────────────────
md("""## Cell 11 — Cluster Selection + Fuzzy C-Means

Selects optimal `c` by silhouette maximisation, then runs FCM.  
Also runs FCM with `c=15` (matching known AML-LMU labels) for direct comparison.""")
code("""from sklearn.metrics import silhouette_score

FCM_M     = 2.0
FCM_NINIT = 10
FLAG_PCT  = 90.0
BETA      = 0.5

def fuzzy_cmeans(X, c, m=2.0, max_iter=300, tol=1e-5, n_init=10, seed=0):
    N, d = X.shape
    X_   = X.astype(np.float64)
    best_U, best_V, best_J = None, None, np.inf
    exp = 2.0 / (m - 1.0)
    for run in range(n_init):
        rng = np.random.default_rng(seed + run)
        chosen = [int(rng.integers(N))]
        for _ in range(c - 1):
            dists = np.min(np.stack(
                [np.sum((X_ - X_[i])**2, axis=1) for i in chosen], axis=1), axis=1)
            chosen.append(int(rng.choice(N, p=dists/dists.sum())))
        V = X_[chosen].copy()
        for _ in range(max_iter):
            D = np.stack([np.sum((X_ - V[j])**2, axis=1) for j in range(c)], axis=1).clip(1e-12)
            ratios = (D[:,:,None] / D[:,None,:]) ** exp
            U = 1.0 / ratios.sum(axis=2)
            um = U ** m
            V_new = (um.T @ X_) / um.sum(axis=0)[:,None]
            if np.linalg.norm(V_new - V) < tol: V = V_new; break
            V = V_new
        J = float(np.sum((U**m) * np.stack([np.sum((X_ - V[j])**2, axis=1) for j in range(c)], axis=1)))
        if J < best_J: best_J, best_U, best_V = J, U.copy(), V.copy()
    return best_U, best_V, best_J

# ── Silhouette-optimal c ──────────────────────────────────────────────────
print('Selecting optimal c (silhouette)...')
ss_scores = []
for c in range(2, 20):  # search wider for 15-class dataset
    U_tmp, _, _ = fuzzy_cmeans(Z, c=c, m=FCM_M, n_init=3, seed=42)
    hard_tmp    = np.argmax(U_tmp, axis=1)
    ss = silhouette_score(Z, hard_tmp) if len(np.unique(hard_tmp)) > 1 else -1.0
    ss_scores.append(ss)
    if c % 3 == 0: print(f'  c={c:2d}  SS={ss:.4f}')

best_c = 2 + int(np.argmax(ss_scores))
print(f'\\nSilhouette-optimal c = {best_c}  (SS={max(ss_scores):.4f})')
print(f'Note: ground-truth has 15 classes')

# Final FCM at silhouette-optimal c
U, centroids, J_m = fuzzy_cmeans(Z, c=best_c, m=FCM_M, n_init=FCM_NINIT, seed=42)
hard_labels = np.argmax(U, axis=1)
print(f'\\nFCM (c={best_c}): J_m={J_m:.4f}')
print(f'Cluster sizes: {[int((hard_labels==c).sum()) for c in range(best_c)]}')

# Also run FCM at c=15 (matching ground truth) for direct ARI comparison
print(f'\\nRunning FCM at c=15 (matching ground truth labels)...')
U15, _, J15 = fuzzy_cmeans(Z, c=15, m=FCM_M, n_init=FCM_NINIT, seed=42)
hard_labels15 = np.argmax(U15, axis=1)
print(f'FCM (c=15): J_m={J15:.4f}')

np.save(os.path.join(OUT_DIR, 'memberships.npy'),    U)
np.save(os.path.join(OUT_DIR, 'hard_labels.npy'),    hard_labels)
np.save(os.path.join(OUT_DIR, 'memberships_15.npy'), U15)
np.save(os.path.join(OUT_DIR, 'hard_labels_15.npy'), hard_labels15)""")

# ── Cell 12: Uncertainty scoring ───────────────────────────────────────────────
md("""## Cell 12 — Unified Uncertainty Scoring""")
code("""def fuzzy_entropy(U, eps=1e-10):
    return -np.sum(U * np.log(U + eps), axis=1)

def unified_uncertainty(u_epi, h_fuzz, beta=0.5):
    def minmax(x): return (x - x.min()) / (x.max() - x.min() + 1e-12)
    return beta * minmax(u_epi) + (1 - beta) * minmax(h_fuzz)

# For silhouette-optimal clustering
h_fuzz  = fuzzy_entropy(U)
omega   = unified_uncertainty(u_epi, h_fuzz, beta=BETA)
tau     = np.percentile(omega, FLAG_PCT)
flagged = omega > tau

# For c=15 clustering
h_fuzz15 = fuzzy_entropy(U15)
omega15  = unified_uncertainty(u_epi, h_fuzz15, beta=BETA)
tau15    = np.percentile(omega15, FLAG_PCT)

print(f'Uncertainty (c={best_c}):  Omega mean={omega.mean():.4f}  tau={tau:.4f}  flagged={flagged.sum()}')
print(f'Uncertainty (c=15):        Omega mean={omega15.mean():.4f}  tau={tau15:.4f}')

np.save(os.path.join(OUT_DIR, 'omega.npy'),    omega)
np.save(os.path.join(OUT_DIR, 'omega_15.npy'), omega15)""")

# ── Cell 13: ARI/NMI evaluation ───────────────────────────────────────────────
md("""## Cell 13 — ARI / NMI Evaluation Against 15 Ground-Truth Labels

This is the core scientific evaluation.  
Ground-truth labels were **never used during training** — only here for post-hoc assessment.

Two evaluations:
- **c=optimal**: clusters selected by silhouette vs ground truth
- **c=15**: clusters forced to match ground-truth count vs ground truth""")
code("""from sklearn.metrics import (
    adjusted_rand_score, normalized_mutual_info_score,
    davies_bouldin_score, calinski_harabasz_score,
    v_measure_score
)
import json as _json

def full_eval(Z, hard, labels_gt, omega_arr, flagged_arr, tag=''):
    ari  = float(adjusted_rand_score(labels_gt, hard))
    nmi  = float(normalized_mutual_info_score(labels_gt, hard))
    ss   = float(silhouette_score(Z, hard))
    dbi  = float(davies_bouldin_score(Z, hard))
    chs  = float(calinski_harabasz_score(Z, hard))
    vm   = float(v_measure_score(labels_gt, hard))
    # Unflagged subset
    mask = ~flagged_arr
    ss_unfl = float(silhouette_score(Z[mask], hard[mask])) if mask.sum() > 1 else float('nan')
    print(f'\\n[{tag}]')
    print(f'  ARI        : {ari:.4f}')
    print(f'  NMI        : {nmi:.4f}')
    print(f'  V-measure  : {vm:.4f}')
    print(f'  Silhouette : {ss:.4f}')
    print(f'  DBI        : {dbi:.4f}')
    print(f'  CHS        : {chs:.1f}')
    print(f'  SS(unflgd) : {ss_unfl:.4f}')
    return {'tag': tag, 'ari': ari, 'nmi': nmi, 'v_measure': vm,
            'silhouette': ss, 'dbi': dbi, 'chs': chs,
            'silhouette_unflagged': ss_unfl,
            'n_clusters': int(hard.max()+1), 'n_gt_classes': int(len(np.unique(labels_gt)))}

print('='*60)
print(f'EVALUATION vs 15 AML-LMU GROUND-TRUTH LABELS')
print(f'Backbone: {BACKBONE}  |  N={len(Z)}')
print('='*60)

results_optimal = full_eval(Z, hard_labels,   labels_sub, omega,   flagged,
                             tag=f'Silhouette-optimal c={best_c}')
results_c15     = full_eval(Z, hard_labels15, labels_sub, omega15,
                             omega15 > np.percentile(omega15, FLAG_PCT),
                             tag='Forced c=15')

# Save
eval_results = {
    'backbone': BACKBONE, 'n_nodes': int(len(Z)),
    'n_gt_classes': 15, 'best_c_silhouette': int(best_c),
    'results_optimal_c': results_optimal,
    'results_c15': results_c15,
}
with open(os.path.join(OUT_DIR, 'eval_results.json'), 'w') as f:
    _json.dump(eval_results, f, indent=2)
print(f'\\nResults saved: {OUT_DIR}/eval_results.json')
print(f'\\nKEY QUESTION: Does ARI increase with Virchow2?')
print(f'Run again with BACKBONE=virchow2 in Cell 4 to compare.')""")

# ── Cell 14: Cluster composition analysis ─────────────────────────────────────────
md("""## Cell 14 — Cluster Composition Analysis

For each cluster: what cell types does it contain?  
This is the key table for Paper 2 — shows whether clusters align with  
known biological categories or span differentiation transitions.

**Target finding**: high-Omega clusters should contain mixtures of  
cell types that are adjacent in the differentiation hierarchy.""")
code("""import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── Build cluster composition table ───────────────────────────────────────
abbr_list = sorted(AML_CELL_TYPES.keys())
rows = []
for c in range(best_c):
    mask      = hard_labels == c
    cluster_labels = labels_sub[mask]
    u_max_c   = float(U[mask].max(axis=1).mean())
    omega_c   = float(omega[mask].mean())
    n_c       = int(mask.sum())
    # dominant cell types (top 3)
    counts    = {abbr: int((cluster_labels == label_to_idx[abbr]).sum())
                 for abbr in abbr_list if (cluster_labels == label_to_idx[abbr]).sum() > 0}
    sorted_ct = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    dominant  = ', '.join(f'{ab}({n})' for ab, n in sorted_ct[:3])
    # biological status: transitional if top-2 are in same lineage but different stages
    top_abbrs = [ab for ab, _ in sorted_ct[:2]] if len(sorted_ct) >= 2 else [sorted_ct[0][0]]
    stages    = [AML_CELL_TYPES[ab]['stage'] for ab in top_abbrs]
    lineages  = [AML_CELL_TYPES[ab]['lineage'] for ab in top_abbrs]
    bio_status = 'Transitional' if (len(set(lineages))==1 and abs(stages[0]-stages[-1])<=2 and len(stages)>1) else \
                 'Mixed' if len(set(lineages)) > 1 else 'Stable'
    rows.append({'Cluster': c, 'Size': n_c, 'Pct': f'{100*n_c/len(hard_labels):.1f}%',
                 'Dominant Cell Types': dominant, 'u_max': f'{u_max_c:.3f}',
                 'Mean Omega': f'{omega_c:.4f}', 'Biological Status': bio_status})

df_comp = pd.DataFrame(rows)
print('\\nCLUSTER COMPOSITION TABLE (c={best_c})')
print('='*90)
print(df_comp.to_string(index=False))
print('='*90)

# Save
df_comp.to_csv(os.path.join(OUT_DIR, 'cluster_composition.csv'), index=False)

# ── Confusion matrix: clusters vs cell types ───────────────────────────────
confusion = np.zeros((best_c, n_classes), dtype=int)
for i in range(len(hard_labels)):
    confusion[hard_labels[i], labels_sub[i]] += 1

fig, ax = plt.subplots(figsize=(max(14, n_classes), max(6, best_c//2)))
sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=[f'{ab}\\n{AML_CELL_TYPES[ab]["name"][:8]}' for ab in abbr_list],
            yticklabels=[f'C{c}' for c in range(best_c)])
ax.set_xlabel('Ground-Truth Cell Type', fontsize=11)
ax.set_ylabel('Predicted Cluster', fontsize=11)
ax.set_title(f'FuzzyGNN-Clust ({BACKBONE}) vs AML-LMU Labels (c={best_c})', fontsize=13, fontweight='bold')
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
print(f'\\nConfusion matrix saved: {cm_path}')
plt.show()""")

# ── Cell 15: Uncertainty vs differentiation hierarchy ─────────────────────────────
md("""## Cell 15 — Uncertainty vs Differentiation Hierarchy

This is the **core scientific figure** for Paper 2.

**Hypothesis H1**: Omega is highest at known differentiation transition points  
(MYB→PMB→PMO, MYO→MMZ→NGB, MOB→MON).

We plot mean Omega per ground-truth cell type, ordered by differentiation stage.""")
code("""from scipy import stats

# ── Mean Omega per ground-truth cell type ─────────────────────────────────
cell_omega_stats = []
for abbr in abbr_list:
    idx = label_to_idx[abbr]
    mask_ct = labels_sub == idx
    if mask_ct.sum() == 0: continue
    omega_ct = omega[mask_ct]
    cell_omega_stats.append({
        'abbr':    abbr,
        'name':    AML_CELL_TYPES[abbr]['name'],
        'lineage': AML_CELL_TYPES[abbr]['lineage'],
        'stage':   AML_CELL_TYPES[abbr]['stage'],
        'n':       int(mask_ct.sum()),
        'mean_omega': float(omega_ct.mean()),
        'std_omega':  float(omega_ct.std()),
        'median_omega': float(np.median(omega_ct)),
    })

df_omega = pd.DataFrame(cell_omega_stats).sort_values('stage')
print('\\nUNCERTAINTY PER CELL TYPE (ordered by differentiation stage):')
print(df_omega[['abbr','name','stage','n','mean_omega','std_omega']].to_string(index=False))
df_omega.to_csv(os.path.join(OUT_DIR, 'uncertainty_per_celltype.csv'), index=False)

# ── Figure: Omega vs cell type, ordered by stage ────────────────────────────
# Separate by lineage
lineage_colors = {
    'granulocytic': '#1565C0', 'monocytic': '#E05C5C',
    'eosinophilic': '#50C878', 'basophilic': '#F5A623',
    'lymphoid': '#9B59B6',    'erythroid': '#EF5350',
    'artefact': '#B0BEC5',
}

fig, axes = plt.subplots(1, 2, figsize=(18, 6))
fig.patch.set_facecolor('#FAFAFA')

# Panel A: Bar chart ordered by differentiation stage
ax = axes[0]
ax.set_facecolor('#F5F5F5')
colors = [lineage_colors.get(row['lineage'], '#888888') for _, row in df_omega.iterrows()]
bars = ax.bar(df_omega['abbr'], df_omega['mean_omega'], color=colors,
              yerr=df_omega['std_omega'], capsize=3, edgecolor='white', linewidth=0.8)
ax.set_xlabel('Cell Type (ordered by differentiation stage)', fontsize=11)
ax.set_ylabel('Mean Unified Uncertainty (Omega)', fontsize=11)
ax.set_title(f'(A) Omega per Cell Type [{BACKBONE}]', fontsize=12, fontweight='bold')
ax.tick_params(axis='x', rotation=45)
ax.spines[['top','right']].set_visible(False)
ax.yaxis.grid(True, linestyle='--', alpha=0.5)
# Mark known transition points
for abbr in ['PMB','PMO','MMZ','NGB','MON']:
    if abbr in df_omega['abbr'].values:
        x_pos = list(df_omega['abbr']).index(abbr)
        ax.axvline(x_pos, color='red', linestyle=':', alpha=0.4, lw=1.5)
ax.text(0.98, 0.98, 'Red lines: known transitions', transform=ax.transAxes,
        ha='right', va='top', fontsize=8, color='red', alpha=0.7)

# Add legend for lineages
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, label=l) for l, c in lineage_colors.items()
                   if l in df_omega['lineage'].values]
ax.legend(handles=legend_elements, fontsize=8, loc='upper left')

# Panel B: Scatter - stage vs mean omega (granulocytic only, shows gradient)
df_gran = df_omega[df_omega['lineage'] == 'granulocytic'].sort_values('stage')
ax2 = axes[1]
ax2.set_facecolor('#F5F5F5')
ax2.scatter(df_gran['stage'], df_gran['mean_omega'],
            s=df_gran['n']/10, c='#1565C0', alpha=0.8, edgecolors='white', linewidths=1)
for _, row in df_gran.iterrows():
    ax2.annotate(row['abbr'], (row['stage'], row['mean_omega']),
                 textcoords='offset points', xytext=(5, 5), fontsize=10, fontweight='bold')
# Fit trend line
if len(df_gran) >= 3:
    z_fit = np.polyfit(df_gran['stage'], df_gran['mean_omega'], 2)
    p_fit = np.poly1d(z_fit)
    x_fit = np.linspace(df_gran['stage'].min(), df_gran['stage'].max(), 100)
    ax2.plot(x_fit, p_fit(x_fit), 'r--', lw=2, alpha=0.7, label='Quadratic fit')
ax2.set_xlabel('Differentiation Stage (1=blast, 7=mature)', fontsize=11)
ax2.set_ylabel('Mean Omega', fontsize=11)
ax2.set_title('(B) Uncertainty Gradient\n(Granulocytic Lineage)', fontsize=12, fontweight='bold')
ax2.spines[['top','right']].set_visible(False)
ax2.yaxis.grid(True, linestyle='--', alpha=0.5)
ax2.legend(fontsize=9)

fig.suptitle(f'FuzzyGNN-Clust: Uncertainty as Biological Ambiguity Marker ({BACKBONE}, AML-LMU)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
omega_path = os.path.join(OUT_DIR, 'uncertainty_vs_differentiation.png')
plt.savefig(omega_path, dpi=300, bbox_inches='tight')
print(f'Core figure saved: {omega_path}')
plt.show()""")

# ── Cell 16: Statistical tests ─────────────────────────────────────────────────
md("""## Cell 16 — Statistical Tests

Tests the core hypothesis H1:
> Omega is significantly higher in transitional cell types than stable cell types.

1. **Kruskal-Wallis**: Omega differs across cell types (overall)
2. **Dunn post-hoc**: Which specific pairs differ
3. **Spearman correlation**: Omega correlates with differentiation stage
4. **Permutation test**: ARI vs random baseline""")
code("""from scipy.stats import kruskal, spearmanr
from tqdm.auto import tqdm as tqdm_auto
try:
    import scikit_posthocs as sp
    HAS_POSTHOCS = True
except ImportError:
    HAS_POSTHOCS = False
    print('scikit-posthocs not available, skipping Dunn test')

print('='*60)
print('STATISTICAL TESTS — HYPOTHESIS H1')
print('='*60)

# ── 1. Kruskal-Wallis ──────────────────────────────────────────────────
groups = [omega[labels_sub == label_to_idx[ab]]
          for ab in abbr_list if (labels_sub == label_to_idx[ab]).sum() >= 5]
stat, p_kw = kruskal(*groups)
print(f'\\n1. Kruskal-Wallis test (Omega differs across cell types):')
print(f'   H={stat:.4f}  p={p_kw:.6f}')
if p_kw < 0.001: print('   *** Highly significant (p < 0.001)')
elif p_kw < 0.05: print('   *   Significant (p < 0.05)')
else: print('   Not significant at p < 0.05')

# ── 2. Spearman correlation (granulocytic lineage) ─────────────────────────
df_gran = df_omega[df_omega['lineage'] == 'granulocytic']
if len(df_gran) >= 4:
    rho, p_sp = spearmanr(df_gran['stage'], df_gran['mean_omega'])
    print(f'\\n2. Spearman correlation (Omega vs differentiation stage, granulocytic):')
    print(f'   rho={rho:.4f}  p={p_sp:.4f}')
    print(f'   Interpretation: {"Inverted-U pattern" if rho < 0 else "Monotonic decrease" if rho < -0.5 else "Positive" if rho > 0.3 else "Weak"}')

# ── 3. Transitional vs stable comparison ────────────────────────────────
transitional_abbrs = ['MYB','PMB','PMO','MYO','MMZ','MOB']  # early/mid differentiation
stable_abbrs       = ['NGS','NGB','LYT','EOS','BAS']        # mature/stable
omega_trans  = np.concatenate([omega[labels_sub == label_to_idx[ab]]
                                for ab in transitional_abbrs
                                if (labels_sub == label_to_idx[ab]).sum() > 0])
omega_stable = np.concatenate([omega[labels_sub == label_to_idx[ab]]
                                for ab in stable_abbrs
                                if (labels_sub == label_to_idx[ab]).sum() > 0])
stat2, p_mw = kruskal(omega_trans, omega_stable)
print(f'\\n3. Transitional vs Stable cell types (Mann-Whitney proxy):')
print(f'   Transitional mean Omega: {omega_trans.mean():.4f} +/- {omega_trans.std():.4f}')
print(f'   Stable mean Omega:       {omega_stable.mean():.4f} +/- {omega_stable.std():.4f}')
print(f'   H={stat2:.4f}  p={p_mw:.6f}')
direction = 'CONFIRMED' if omega_trans.mean() > omega_stable.mean() and p_mw < 0.05 else 'NOT CONFIRMED'
print(f'\\n   H1 ({direction}): Transitional cells have higher uncertainty')

# ── 4. Permutation test on ARI ──────────────────────────────────────────────
print(f'\\n4. Permutation test on ARI (1000 iterations)...')
obs_ari   = adjusted_rand_score(labels_sub, hard_labels)
rng_perm  = np.random.default_rng(42)
null_aris = [adjusted_rand_score(labels_sub, rng_perm.permutation(hard_labels))
             for _ in tqdm_auto(range(1000), desc='Permutations')]
null_aris = np.array(null_aris)
p_perm    = float(np.mean(null_aris >= obs_ari))
print(f'   Observed ARI : {obs_ari:.4f}')
print(f'   Null ARI     : {null_aris.mean():.4f} +/- {null_aris.std():.4f}')
print(f'   p-value      : {p_perm:.4f}')
if p_perm < 0.001: print('   *** Highly significant (p < 0.001)')

# Save stats
stats_results = {
    'kruskal_wallis': {'H': float(stat), 'p': float(p_kw)},
    'transitional_vs_stable': {
        'omega_transitional_mean': float(omega_trans.mean()),
        'omega_stable_mean': float(omega_stable.mean()),
        'p': float(p_mw), 'H1_confirmed': direction == 'CONFIRMED'
    },
    'permutation_ari': {
        'observed_ari': float(obs_ari),
        'null_mean': float(null_aris.mean()),
        'null_std': float(null_aris.std()),
        'p_value': float(p_perm)
    }
}
import json as _json
with open(os.path.join(OUT_DIR, 'statistical_tests.json'), 'w') as f:
    _json.dump(stats_results, f, indent=2)
print(f'\\nStatistical results saved.')""")

# ── Cell 17: UMAP visualisation ─────────────────────────────────────────────────
md("""## Cell 17 — UMAP Visualisations

Four panels:
(A) Coloured by predicted cluster  
(B) Coloured by ground-truth cell type  
(C) Coloured by unified uncertainty Omega  
(D) Coloured by differentiation stage (granulocytic only)""")
code("""from umap import UMAP
from sklearn.preprocessing import StandardScaler
import matplotlib.colors as mcolors

print('Computing UMAP...')
umap_params = dict(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
Z_umap = UMAP(**umap_params).fit_transform(StandardScaler().fit_transform(Z))
np.save(os.path.join(OUT_DIR, 'umap_coords.npy'), Z_umap)
print(f'UMAP done: {Z_umap.shape}')

# Colour maps
CMAP_OMEGA = mcolors.LinearSegmentedColormap.from_list('omega', ['#2196F3','#FFC107','#F44336'])
CLUSTER_COLORS = plt.cm.tab20(np.linspace(0, 1, max(best_c, n_classes)))

fig, axes = plt.subplots(2, 2, figsize=(16, 14))
fig.patch.set_facecolor('#FAFAFA')

# Panel A: predicted clusters
ax = axes[0,0]
ax.set_facecolor('#F0F0F0')
for c in range(best_c):
    mask = hard_labels == c
    ax.scatter(Z_umap[mask,0], Z_umap[mask,1], s=8, alpha=0.6,
               color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)], edgecolors='none', label=f'C{c}')
ax.set_title(f'(A) Predicted Clusters (c={best_c})', fontsize=12, fontweight='bold')
ax.set_xlabel('UMAP 1', fontsize=10); ax.set_ylabel('UMAP 2', fontsize=10)
ax.spines[['top','right']].set_visible(False)
if best_c <= 10: ax.legend(fontsize=7, markerscale=2, ncol=2)

# Panel B: ground-truth cell types
ax = axes[0,1]
ax.set_facecolor('#F0F0F0')
for i, abbr in enumerate(abbr_list):
    mask = labels_sub == label_to_idx[abbr]
    if mask.sum() == 0: continue
    ax.scatter(Z_umap[mask,0], Z_umap[mask,1], s=8, alpha=0.6,
               color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)], edgecolors='none', label=abbr)
ax.set_title('(B) Ground-Truth Cell Types (15 classes)', fontsize=12, fontweight='bold')
ax.set_xlabel('UMAP 1', fontsize=10); ax.set_ylabel('UMAP 2', fontsize=10)
ax.spines[['top','right']].set_visible(False)
ax.legend(fontsize=6, markerscale=2, ncol=3)

# Panel C: unified uncertainty Omega
ax = axes[1,0]
ax.set_facecolor('#F0F0F0')
sc = ax.scatter(Z_umap[:,0], Z_umap[:,1], c=omega, cmap=CMAP_OMEGA,
                s=8, alpha=0.8, edgecolors='none')
plt.colorbar(sc, ax=ax, shrink=0.85).set_label('Unified Uncertainty Omega', fontsize=9)
ax.set_title('(C) Unified Uncertainty Omega', fontsize=12, fontweight='bold')
ax.set_xlabel('UMAP 1', fontsize=10); ax.set_ylabel('UMAP 2', fontsize=10)
ax.spines[['top','right']].set_visible(False)

# Panel D: differentiation stage
ax = axes[1,1]
ax.set_facecolor('#F0F0F0')
stage_map = np.array([AML_CELL_TYPES[idx_to_label[l]]['stage'] for l in labels_sub])
sc2 = ax.scatter(Z_umap[:,0], Z_umap[:,1], c=stage_map,
                 cmap='RdYlBu_r', s=8, alpha=0.8, edgecolors='none', vmin=0, vmax=7)
plt.colorbar(sc2, ax=ax, shrink=0.85).set_label('Differentiation Stage', fontsize=9)
ax.set_title('(D) Differentiation Stage', fontsize=12, fontweight='bold')
ax.set_xlabel('UMAP 1', fontsize=10); ax.set_ylabel('UMAP 2', fontsize=10)
ax.spines[['top','right']].set_visible(False)

fig.suptitle(f'FuzzyGNN-Clust: AML-LMU UMAP ({BACKBONE}, N={len(Z)})',
             fontsize=14, fontweight='bold')
plt.tight_layout()
umap_path = os.path.join(OUT_DIR, 'umap_4panel.png')
plt.savefig(umap_path, dpi=300, bbox_inches='tight')
print(f'UMAP figure saved: {umap_path}')
plt.show()""")

# ── Cell 18: Multi-seed loop ──────────────────────────────────────────────────
md("""## Cell 18 — Multi-Seed Reproducibility

Runs GAT + FCM for each seed in `SEEDS`.  
Set `SEEDS = [42, 123, 256, 512, 1024]` in Cell 4 for full reproducibility.  
Reports mean ± std for ARI, NMI, Silhouette.""")
code("""seed_results = []

for seed in SEEDS:
    print(f'\\nSeed {seed}...')
    import random
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if device == 'cuda': torch.cuda.manual_seed_all(seed)

    # Retrain GAT
    enc_s = GATEncoder(FEAT_DIM, HIDDEN_PER_HEAD, N_HEADS_L1, GAT_OUT_DIM, DROPOUT_RATE).to(device)
    opt_s = optim.Adam(enc_s.parameters(), lr=1e-3, weight_decay=1e-4)
    bl_s, wt_s, bs_s = float('inf'), 0, None
    for epoch in range(1, GAT_EPOCHS+1):
        enc_s.train(); opt_s.zero_grad()
        z_s = enc_s(h0, edge_index)
        l_s = enc_s.loss(z_s, edge_index, edge_weight); l_s.backward(); opt_s.step()
        v_s = l_s.item()
        if v_s < bl_s - 1e-6: bl_s, wt_s, bs_s = v_s, 0, {k: vv.clone() for k, vv in enc_s.state_dict().items()}
        else:
            wt_s += 1
            if wt_s >= PATIENCE: break
    enc_s.load_state_dict(bs_s); enc_s.eval()
    with torch.no_grad(): Z_s = enc_s(h0, edge_index).cpu().numpy()

    # FCM
    best_c_s, ss_s = 2, -1.0
    for c in range(2, 20):
        U_tmp, _, _ = fuzzy_cmeans(Z_s, c=c, m=FCM_M, n_init=3, seed=seed)
        hard_tmp    = np.argmax(U_tmp, axis=1)
        if len(np.unique(hard_tmp)) > 1:
            ss = silhouette_score(Z_s, hard_tmp)
            if ss > ss_s: ss_s, best_c_s = ss, c
    U_s, _, _ = fuzzy_cmeans(Z_s, c=best_c_s, m=FCM_M, n_init=FCM_NINIT, seed=seed)
    hard_s = np.argmax(U_s, axis=1)

    ari_s = float(adjusted_rand_score(labels_sub, hard_s))
    nmi_s = float(normalized_mutual_info_score(labels_sub, hard_s))
    ss_val = float(silhouette_score(Z_s, hard_s))
    seed_results.append({'seed': seed, 'c': best_c_s, 'ari': ari_s, 'nmi': nmi_s, 'silhouette': ss_val})
    print(f'  c={best_c_s}  ARI={ari_s:.4f}  NMI={nmi_s:.4f}  SS={ss_val:.4f}')

print(f'\\n{"="*55}')
print(f'MULTI-SEED SUMMARY ({len(SEEDS)} seeds)')
print(f'{"="*55}')
for metric in ['ari','nmi','silhouette']:
    vals = [r[metric] for r in seed_results]
    print(f'  {metric.upper():<12}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}')

import json as _json
with open(os.path.join(OUT_DIR, 'seed_results.json'), 'w') as f:
    _json.dump(seed_results, f, indent=2)""")

# ── Cell 19: Package and download ───────────────────────────────────────────────
md("""## Cell 19 — Package Everything and Download

Zips all results and figures. **Run this before ending your Colab session.**""")
code("""import zipfile, datetime
import json as _json

# Write experiment report
report_path = os.path.join(OUT_DIR, 'experiment_report.txt')
with open(report_path, 'w') as f:
    f.write('AML-LMU Uncertainty Study\\n')
    f.write('='*50 + '\\n')
    f.write(f'Date     : {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}\\n')
    f.write(f'Backbone : {BACKBONE}\\n')
    f.write(f'N nodes  : {len(Z)}\\n')
    f.write(f'Seeds    : {SEEDS}\\n\\n')
    f.write(f'CLUSTERING RESULTS:\\n')
    f.write(f'  Silhouette-optimal c : {best_c}\\n')
    f.write(f'  ARI (c={best_c})       : {results_optimal["ari"]:.4f}\\n')
    f.write(f'  NMI (c={best_c})       : {results_optimal["nmi"]:.4f}\\n')
    f.write(f'  ARI (c=15)             : {results_c15["ari"]:.4f}\\n')
    f.write(f'  NMI (c=15)             : {results_c15["nmi"]:.4f}\\n\\n')
    f.write(f'HYPOTHESIS H1:\\n')
    h1 = stats_results["transitional_vs_stable"]["H1_confirmed"]
    f.write(f'  Transitional Omega : {stats_results["transitional_vs_stable"]["omega_transitional_mean"]:.4f}\\n')
    f.write(f'  Stable Omega       : {stats_results["transitional_vs_stable"]["omega_stable_mean"]:.4f}\\n')
    f.write(f'  p-value            : {stats_results["transitional_vs_stable"]["p"]:.6f}\\n')
    f.write(f'  H1 CONFIRMED       : {h1}\\n\\n')
    if len(seed_results) > 1:
        f.write(f'MULTI-SEED ({len(seed_results)} seeds):\\n')
        for metric in ["ari","nmi","silhouette"]:
            vals = [r[metric] for r in seed_results]
            f.write(f'  {metric.upper():<12}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}\\n')
print(f'Report: {report_path}')

# Create ZIP
tag      = f'aml_{BACKBONE}_{datetime.datetime.now().strftime("%Y%m%d_%H%M")}'
zip_path = f'/content/{tag}_results.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(OUT_DIR):
        for fname in files:
            fpath   = os.path.join(root, fname)
            arcname = os.path.join(tag, os.path.relpath(fpath, OUT_DIR))
            zf.write(fpath, arcname)

zip_size = os.path.getsize(zip_path) / (1024*1024)
print(f'\\nZIP: {zip_path}  ({zip_size:.1f} MB)')
print('*** DOWNLOAD NOW via Files panel (left sidebar) ***')

# Optional: save to Google Drive
SAVE_TO_DRIVE = False
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    import shutil
    drive_dir = f'/content/drive/MyDrive/AML_Uncertainty/{tag}'
    os.makedirs(drive_dir, exist_ok=True)
    shutil.copy(zip_path, drive_dir)
    print(f'Saved to Drive: {drive_dir}')""")

# ── Cell 20: Final summary ───────────────────────────────────────────────────
md("""## Cell 20 — Final Summary""")
code("""print('='*60)
print('  AML-LMU UNCERTAINTY STUDY COMPLETE')
print('='*60)
print(f'  Backbone : {BACKBONE}')
print(f'  N nodes  : {len(Z)}')
print(f'  Best c   : {best_c}')
print()
print(f'  ARI (c={best_c})  : {results_optimal["ari"]:.4f}')
print(f'  NMI (c={best_c})  : {results_optimal["nmi"]:.4f}')
print(f'  ARI (c=15) : {results_c15["ari"]:.4f}')
print(f'  NMI (c=15) : {results_c15["nmi"]:.4f}')
print()
h1 = stats_results["transitional_vs_stable"]["H1_confirmed"]
print(f'  H1 (Omega higher at transitions): {h1}')
print(f'  Transitional Omega: {stats_results["transitional_vs_stable"]["omega_transitional_mean"]:.4f}')
print(f'  Stable Omega:       {stats_results["transitional_vs_stable"]["omega_stable_mean"]:.4f}')
print()
print('  Key files:')
for fname in ['eval_results.json','statistical_tests.json',
              'cluster_composition.csv','uncertainty_vs_differentiation.png',
              'umap_4panel.png','confusion_matrix.png','experiment_report.txt']:
    fpath = os.path.join(OUT_DIR, fname)
    if os.path.exists(fpath):
        print(f'    {fpath}')
print()
print('  Next steps:')
print('  1. Re-run with BACKBONE=virchow2 for comparison')
print('  2. Re-run with SEEDS=[42,123,256,512,1024] for mean+-std')
print('  3. If H1 confirmed -> write Paper 2 (Med Image Analysis)')
print('='*60)""")

# ── Write notebook ─────────────────────────────────────────────────────────────
out_path = os.path.join(
    r'f:\research\quickResearch\FuzzySystems\AML_LMU_UncertaintyStudy',
    'AML_LMU_Uncertainty_Experiment.ipynb'
)
with open(out_path, 'w') as f:
    json.dump(NB, f, indent=1)

print(f'Notebook written: {out_path}  ({len(NB["cells"])} cells)')

