# Phase Update Plan: Cross-Attention Fusion & PAVS XAI

## Executive Summary

This document outlines the comprehensive architectural upgrade from **static concatenation-based fusion** to **dynamic Cross-Attention fusion** with **Physics-Anchored Visual Saliency (PAVS)** explainability. This upgrade transforms the pipeline from a traditional multi-modal classifier into a state-of-the-art, interpretable deep learning architecture suitable for top-tier IEEE publication.

---

## 📋 Overview of Changes

| Phase       | Status                  | Change Type                | Impact Level |
| ----------- | ----------------------- | -------------------------- | ------------ |
| **Phase 1** | ✅ No Changes           | -                          | None         |
| **Phase 2** | 🔄 Modified             | Extract spatial tokens     | High         |
| **Phase 3** | ❌ **DELETED**          | Fusion moves to Phase 6    | Critical     |
| **Phase 4** | ✅ No Changes           | -                          | None         |
| **Phase 5** | ✅ No Changes           | -                          | None         |
| **Phase 6** | 🔄 **Complete Rewrite** | Cross-Attention + PAVS     | Critical     |
| **Phase 7** | 🔄 Modified             | Two-input inference + PAVS | High         |

---

## 🔧 Detailed Phase-by-Phase Updates

### **Phase 1: Physics Feature Extraction**

**Status:** ✅ NO CHANGES REQUIRED

**Current Output:**

- File: `Phase_1/physics_features.csv`
- Shape: `(4309, 12)` columns
- Contains: density, area_ratio, mean_aspect_ratio, avg_intensity, etc.

**Action:** Keep existing code and output files unchanged.

---

### **Phase 2: DINOv3 Spatial Token Extraction**

**Status:** 🔄 REQUIRES MODIFICATION

#### Current Behavior:

```python
# OLD CODE (DO NOT USE)
outputs = model(pixel_values=images)
embeddings = outputs.pooler_output  # Shape: [Batch, 768]
np.save("dinov3_embeddings.npy", embeddings)
```

#### New Behavior:

```python
# NEW CODE (IMPLEMENT THIS)
outputs = model(pixel_values=images)
# Extract last_hidden_state and remove CLS token (index 0)
spatial_tokens = outputs.last_hidden_state[:, 1:, :]  # Shape: [Batch, 196, 384]
# For ConvNeXt-Tiny: 14x14 grid = 196 patches, 384 channels
np.save("Phase_2/dinov3_spatial_tokens.npy", spatial_tokens.cpu().numpy())
```

#### Key Changes:

1. **DO NOT use** `outputs.pooler_output` (the 768D global pooled vector)
2. **USE** `outputs.last_hidden_state[:, 1:, :]` to preserve spatial information
3. **Output Shape:** `(4309, 196, 384)` instead of `(4309, 768)`
4. **File Size:** Will increase from ~13 MB to ~50 MB

#### Validation Checklist:

- [ ] Verify output shape is `(4309, 196, 384)`
- [ ] Confirm no CLS token in output (we drop index 0)
- [ ] Test that `spatial_tokens[0, 0, :].shape == (384,)` (first patch)
- [ ] Verify `spatial_tokens[0].reshape(14, 14, 384).shape` works correctly

---

### **Phase 3: Multi-Modal Feature Fusion**

**Status:** ❌ **DEPRECATED - DELETE THIS PHASE**

#### Why We're Deleting It:

- **Old Approach:** Static concatenation (`np.hstack`) creates a fixed `(4309, 775)` array
- **Problem:** Cross-Attention has trainable weights ($W_q, W_k, W_v$) that must be updated during backpropagation
- **Solution:** Fusion must happen **inside** the PyTorch model in Phase 6, not as a pre-processing step

#### Actions Required:

1. ❌ Delete `Phase_3/phase3.ipynb`
2. ❌ Delete `Phase_3/fused_features_scaled.npy`
3. ✅ Keep `Phase_1/physics_features.csv` (we still need the 7 physics features)
4. ✅ Keep `Phase_2/dinov3_spatial_tokens.npy` (we need the spatial tokens)

#### What Replaces It:

The fusion logic moves to **Phase 6** as a `CrossAttentionFusion` layer inside the neural network.

---

### **Phase 4: ANFIS Pseudo-Labeling**

**Status:** ✅ NO CHANGES REQUIRED

**Current Output:**

- File: `Phase_4/physics_features_with_mci.csv`
- Contains: Original physics features + continuous MCI (0.0 to 1.0)

**Why No Changes:**

- ANFIS operates **only** on deterministic physics features (density, area_ratio, etc.)
- It does NOT depend on DINOv3 embeddings or fusion strategy
- The fuzzy logic rules remain mathematically identical

**Action:** Keep existing code and output files unchanged.

---

### **Phase 5: Ground Truth Discretization**

**Status:** ✅ NO CHANGES REQUIRED

**Current Output:**

- File: `Phase_5/final_labeled_dataset.csv`
- Shape: `(4309, 17)` columns
- Contains: Physics features + MCI + Contamination_Class (Few/Medium/Large) + Soft probabilities (Prob_Few, Prob_Medium, Prob_Large)

**Why No Changes:**

- Soft-label probabilities are generated from ANFIS MCI values
- Independent of the deep learning architecture
- The classification targets remain identical

**Action:** Keep existing code and output files unchanged.

---

### **Phase 6: Deep Learning Classification & PAVS XAI**

**Status:** 🔄 **COMPLETE REWRITE REQUIRED**

This is the most critical phase. We are replacing a simple MLP with a sophisticated Cross-Attention architecture.

#### 6.1 New Model Architecture: PAVS_CrossAttentionModel

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PAVS_CrossAttentionModel(nn.Module):
    def __init__(self, physics_dim=7, visual_dim=384, d_model=128, num_classes=3):
        super().__init__()
        self.d_model = d_model

        # 1. Physics Queries (7 physics features → d_model)
        self.query_proj = nn.Linear(physics_dim, d_model)

        # 2. Visual Keys & Values (384D patches → d_model)
        self.key_proj = nn.Linear(visual_dim, d_model)
        self.value_proj = nn.Linear(visual_dim, d_model)

        # 3. Classification Head
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, x_phy, x_vis_spatial, return_attention=False):
        """
        x_phy: [Batch, 7] - Physics features
        x_vis_spatial: [Batch, 196, 384] - DINOv3 spatial patches
        """
        B = x_phy.size(0)

        # QUERIES (Physics)
        Q = self.query_proj(x_phy)  # [Batch, d_model]
        Q = Q.unsqueeze(1)  # [Batch, 1, d_model]

        # KEYS & VALUES (Visual Patches)
        K = self.key_proj(x_vis_spatial)  # [Batch, 196, d_model]
        V = self.value_proj(x_vis_spatial)  # [Batch, 196, d_model]

        # CROSS ATTENTION
        attn_scores = torch.bmm(Q, K.transpose(1, 2)) / (self.d_model ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)  # [Batch, 1, 196]

        attended_vis = torch.bmm(attn_weights, V)  # [Batch, 1, d_model]
        attended_vis = self.norm(attended_vis.squeeze(1))  # [Batch, d_model]

        # CLASSIFICATION
        logits = self.classifier(attended_vis)

        if return_attention:
            return logits, attn_weights.squeeze(1)  # [Batch, 196]

        return logits
```

#### 6.2 New DataLoader (Two-Input Format)

```python
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd

class MicroplasticDataset(Dataset):
    def __init__(self, physics_csv, spatial_npy, labels_csv, train=True):
        # Load physics features (7 columns)
        self.physics_df = pd.read_csv(physics_csv)
        selected_features = ['density', 'area_ratio', 'mean_aspect_ratio',
                           'avg_intensity', 'max_fiber_length', 'total_fiber_area',
                           'fiber_count']
        self.physics = self.physics_df[selected_features].values.astype(np.float32)

        # Load spatial tokens
        self.spatial_tokens = np.load(spatial_npy)  # Shape: (4309, 196, 384)

        # Load soft labels
        self.labels_df = pd.read_csv(labels_csv)
        self.soft_labels = self.labels_df[['Prob_Few', 'Prob_Medium', 'Prob_Large']].values.astype(np.float32)

        # Apply StandardScaler individually to each modality
        from sklearn.preprocessing import StandardScaler
        self.physics_scaler = StandardScaler()
        self.physics = self.physics_scaler.fit_transform(self.physics)

        self.spatial_scaler = StandardScaler()
        # Reshape for scaling: (4309, 196, 384) → (4309*196, 384)
        B, N, D = self.spatial_tokens.shape
        self.spatial_tokens = self.spatial_scaler.fit_transform(
            self.spatial_tokens.reshape(-1, D)
        ).reshape(B, N, D)

    def __len__(self):
        return len(self.physics_df)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.physics[idx]),      # [7]
            torch.tensor(self.spatial_tokens[idx]),  # [196, 384]
            torch.tensor(self.soft_labels[idx])   # [3]
        )

# Create DataLoaders
train_dataset = MicroplasticDataset(
    physics_csv='Phase_1/physics_features.csv',
    spatial_npy='Phase_2/dinov3_spatial_tokens.npy',
    labels_csv='Phase_5/final_labeled_dataset.csv',
    train=True
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
```

#### 6.3 New Training Loop with Soft Labels

```python
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

# Initialize model
model = PAVS_CrossAttentionModel(
    physics_dim=7,
    visual_dim=384,
    d_model=128,
    num_classes=3
).to(device)

# Loss function (KL Divergence for soft labels)
criterion = nn.KLDivLoss(reduction='batchmean')

# Optimizer with weight decay (L2 regularization)
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

# Training loop
best_val_loss = float('inf')
patience_counter = 0
max_patience = 10

for epoch in range(150):
    model.train()
    train_loss = 0.0

    for x_phy, x_vis, y_soft in train_loader:
        x_phy, x_vis, y_soft = x_phy.to(device), x_vis.to(device), y_soft.to(device)

        optimizer.zero_grad()
        logits = model(x_phy, x_vis)

        # KL Divergence requires log_softmax
        loss = criterion(F.log_softmax(logits, dim=1), y_soft)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        train_loss += loss.item()

    # Validation loop (similar structure)
    # ...

    scheduler.step(val_loss)

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'Phase_6/best_pavs_model.pth')
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= max_patience:
            print(f"Early stopping at epoch {epoch}")
            break
```

#### 6.4 PAVS Heatmap Generation

```python
import cv2
import numpy as np
from scipy.ndimage import zoom
import matplotlib.pyplot as plt

def generate_pavs_heatmap(original_image, attention_weights_1d, img_size=(224, 224)):
    """
    Generate Physics-Anchored Visual Saliency heatmap.

    Args:
        original_image: Raw UV image (numpy array)
        attention_weights_1d: Attention weights from model [196]
        img_size: Target image size for upsampling

    Returns:
        overlay: Original image with heatmap overlay
        heatmap: 2D attention map
    """
    # 1. Reshape 1D attention (196) → 14x14 grid
    spatial_attn = attention_weights_1d.reshape(14, 14)

    # 2. Normalize to [0, 1]
    spatial_attn = (spatial_attn - spatial_attn.min()) / (spatial_attn.max() - spatial_attn.min() + 1e-8)

    # 3. Upsample to original resolution
    zoom_factor = (img_size[0] / 14, img_size[1] / 14)
    heatmap = zoom(spatial_attn, zoom_factor, order=3)

    # 4. Apply colormap
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # 5. Overlay on original image
    if len(original_image.shape) == 2:
        original_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2BGR)

    overlay = cv2.addWeighted(original_image, 0.6, heatmap_color, 0.4, 0)

    return overlay, heatmap

# Example usage in inference
model.eval()
with torch.no_grad():
    x_phy = torch.tensor(physics_features[idx:idx+1]).to(device)
    x_vis = torch.tensor(spatial_tokens[idx:idx+1]).to(device)

    logits, attn_weights = model(x_phy, x_vis, return_attention=True)

    overlay, heatmap = generate_pavs_heatmap(
        original_image=raw_uv_images[idx],
        attention_weights_1d=attn_weights[0].cpu().numpy()
    )

    cv2.imwrite(f"Xai/pavs_sample_{idx}.png", overlay)
```

#### 6.5 Updated Ablation Study

You must re-run these baselines for fair comparison:

| Model                               | Inputs                          | Expected Accuracy    |
| ----------------------------------- | ------------------------------- | -------------------- |
| **Physics Only**                    | 7 features                      | ~44-46%              |
| **Visual Only (Pooled)**            | 768D global vector              | ~78-80%              |
| **Visual Only (Spatial)**           | 196×384 tokens + simple pooling | ~80-82%              |
| **Simple Concatenation**            | 7 + 768 = 775D                  | ~85.94% (old result) |
| **PAVS Cross-Attention (Proposed)** | Two-input Cross-Attention       | **~88-91%** (target) |

---

### **Phase 7: Deployment & WLL Inference**

**Status:** 🔄 REQUIRES MODIFICATION

#### Current Behavior:

```python
# OLD CODE (DO NOT USE)
fused_features = np.load('Phase_3/fused_features_scaled.npy')  # (1292, 775)
predictions = model(torch.tensor(fused_features))
```

#### New Behavior:

```python
# NEW CODE (IMPLEMENT THIS)
import pandas as pd
import numpy as np
import torch

# 1. Load WLL images and extract features SEPARATELY
wll_physics = extract_physics_features('WLL_PHASE/')  # Shape: (1292, 7)
wll_spatial = extract_dinov3_spatial('WLL_PHASE/')    # Shape: (1292, 196, 384)

# 2. Apply SAME scalers from training
wll_physics_scaled = train_dataset.physics_scaler.transform(wll_physics)
B, N, D = wll_spatial.shape
wll_spatial_scaled = train_dataset.spatial_scaler.transform(
    wll_spatial.reshape(-1, D)
).reshape(B, N, D)

# 3. Inference with two inputs
model.load_state_dict(torch.load('Phase_6/best_pavs_model.pth'))
model.eval()

predictions = []
with torch.no_grad():
    for i in range(len(wll_physics_scaled)):
        x_phy = torch.tensor(wll_physics_scaled[i:i+1]).to(device)
        x_vis = torch.tensor(wll_spatial_scaled[i:i+1]).to(device)

        logits = model(x_phy, x_vis)
        pred_class = torch.argmax(logits, dim=1).item()
        predictions.append(pred_class)

# 4. Save results
class_names = ['Few', 'Medium', 'Large']
results_df = pd.DataFrame({
    'image_id': range(len(predictions)),
    'predicted_class': [class_names[p] for p in predictions]
})
results_df.to_csv('WLL_PHASE/well_predictions_pavs.csv', index=False)

print(f"Predictions: Few={predictions.count(0)}, Medium={predictions.count(1)}, Large={predictions.count(2)}")
```

#### PAVS Visualization for WLL Images:

```python
# Generate PAVS heatmaps for WLL samples
for i in range(min(10, len(wll_physics_scaled))):  # Visualize first 10
    x_phy = torch.tensor(wll_physics_scaled[i:i+1]).to(device)
    x_vis = torch.tensor(wll_spatial_scaled[i:i+1]).to(device)

    with torch.no_grad():
        logits, attn_weights = model(x_phy, x_vis, return_attention=True)

    overlay, _ = generate_pavs_heatmap(
        original_image=wll_images[i],
        attention_weights_1d=attn_weights[0].cpu().numpy()
    )

    cv2.imwrite(f"Xai/wll_pavs_sample_{i}.png", overlay)
```

---

## 📊 Expected Results & Validation Metrics

### Performance Targets

| Metric                   | Current (Concatenation) | Target (PAVS Cross-Attention) |
| ------------------------ | ----------------------- | ----------------------------- |
| **Validation Accuracy**  | 85.94%                  | **≥88.5%**                    |
| **Validation Loss**      | 0.3404                  | **≤0.28**                     |
| **Parameters**           | ~45K                    | **~65K**                      |
| **Training Time/Epoch**  | ~2s                     | **~3.5s**                     |
| **Inference Time/Image** | ~0.5ms                  | **~0.8ms**                    |

### Explainability Improvements

| Feature                     | SHAP (Old)             | PAVS (New)                |
| --------------------------- | ---------------------- | ------------------------- |
| **Spatial Resolution**      | Feature-level only     | **14×14 → Full image**    |
| **Physics-Awareness**       | Indirect               | **Explicit (7 heatmaps)** |
| **Computation Overhead**    | High (2^N evaluations) | **None (built-in)**       |
| **Visual Interpretability** | Bar charts only        | **Heatmap overlays**      |

---

## ✅ Pre-Flight Checklist

Before running the updated pipeline, verify:

### Phase 2

- [ ] `dinov3_spatial_tokens.npy` exists with shape `(4309, 196, 384)`
- [ ] No CLS token in output (verify `spatial_tokens[0].shape == (196, 384)`)
- [ ] File size is ~50 MB (not 13 MB)

### Phase 3

- [ ] `Phase_3/` folder is deleted or archived
- [ ] No code references `fused_features_scaled.npy`

### Phase 6

- [ ] `PAVS_CrossAttentionModel` class is implemented
- [ ] DataLoader yields tuples `(x_phy, x_vis, y_soft)`
- [ ] Training loop uses `KLDivLoss` for soft labels
- [ ] Early stopping patience is set to 10
- [ ] Gradient clipping is enabled (`max_norm=1.0`)
- [ ] PAVS heatmap generation function works

### Phase 7

- [ ] WLL inference loads two separate feature files
- [ ] Scalers from training are applied to WLL data
- [ ] PAVS heatmaps are generated for WLL samples

---

## 📝 IEEE Paper Updates Required

### Abstract

Replace:

> "These independent spaces are fused together using simple concatenation..."

With:

> "These independent spaces are fused using a novel Cross-Attention mechanism where deterministic physics features act as queries to dynamically re-weight implicit visual embeddings..."

### Section III-C (Methodology)

Add new subsection:

> **C. Cross-Attention Multi-Modal Fusion**  
> _Unlike traditional early-fusion concatenation, we employ a Cross-Attention mechanism..._

### Section III-D (XAI)

Add new subsection:

> **D. Physics-Anchored Visual Saliency (PAVS)**  
> _To ensure transparency, we introduce PAVS, an intrinsic XAI framework..._

### Section IV-C (Results)

Update ablation table to include:

- Simple Concatenation (baseline)
- Cross-Attention (proposed)
- Visualize PAVS heatmaps vs Grad-CAM

---

## 🚀 Execution Timeline

| Day       | Task                                             |
| --------- | ------------------------------------------------ |
| **Day 1** | Update Phase 2 to extract spatial tokens         |
| **Day 2** | Delete Phase 3, implement PAVS model in Phase 6  |
| **Day 3** | Implement two-input DataLoader and training loop |
| **Day 4** | Train model, monitor validation metrics          |
| **Day 5** | Generate PAVS heatmaps, update Phase 7 inference |
| **Day 6** | Run ablation studies, compare with baselines     |
| **Day 7** | Write IEEE paper sections, create figures        |

---

## 🆘 Troubleshooting Guide

### Issue: CUDA Out of Memory

**Solution:** Reduce batch size from 32 to 16 or 8. Spatial tokens are memory-intensive.

### Issue: Attention Weights are Uniform

**Solution:**

1. Check that physics features are properly normalized
2. Increase learning rate temporarily
3. Verify gradients are flowing: `print(model.query_proj.weight.grad)`

### Issue: Overfitting

**Solution:**

1. Increase Dropout from 0.4 to 0.5
2. Increase weight decay from 1e-5 to 1e-4
3. Add more aggressive data augmentation in Phase 1

### Issue: PAVS Heatmaps are Blurry

**Solution:**

1. Verify spatial tokens shape is `(196, 384)` not `(768,)`
2. Check zoom interpolation order (use `order=3` for bicubic)
3. Ensure attention weights are normalized before reshaping

---

## 📚 References for IEEE Paper

1. **Cross-Attention:** Vaswani et al., "Attention Is All You Need," NeurIPS 2017.
2. **DINOv3:** Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," TMLR 2024.
3. **Grad-CAM:** Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks," ICCV 2017.
4. **ANFIS:** Jang, "ANFIS: Adaptive-Network-based Fuzzy Inference System," IEEE Trans. Syst., Man, Cybern. 1993.

---

**Document Version:** 1.0  
**Last Updated:** June 18, 2026  
**Author:** Microplastic Analysis Team  
**Status:** Ready for Implementation
