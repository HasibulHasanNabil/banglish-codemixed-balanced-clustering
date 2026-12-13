# banglish-codemixed-balanced-clustering
# Retraining-Free Context-Smoothed Balanced Clustering for Informal Banglish and Code-Mixed Sentiment Representations

A modular, retraining-free unsupervised clustering framework designed for informal **Banglish (Romanized Bengali)**, **Bengali script**, and **Bengali–English code-mixed** sentiment representations. Instead of fine-tuning heavy transformer models, this pipeline refines frozen pretrained embeddings on the unit hypersphere ($\mathbb{S}^{d-1}$) using approximate nearest-neighbor context smoothing and capacity-constrained balanced cluster assignment.

---

## 📌 Key Highlights

- **Retraining-Free Design:** Operates directly on embeddings extracted from frozen pretrained encoders (e.g., XLM-RoBERTa, BanglaBERT, Sentence-BERT) without costly GPU fine-tuning or domain overfitting.
- **Unit-Hypersphere Projection ($\mathbb{S}^{d-1}$):** Applies $\ell_2$ normalization so directional semantic alignment is measured directly via inner products.
- **Approximate Nearest-Neighbor Context Smoothing:** Uses **FAISS** and **HNSW** indexing to aggregate local neighbor context, pulling dispersed phonetic and code-mixed variants together while suppressing local outlier noise.
- **Capacity-Constrained Balanced Assignment:** Regulates cluster cardinality bounds to mitigate cluster size skew, fragmentation, and boundary ambiguity.
- **Principled Extrinsic Evaluation:** Evaluates cluster purity and completeness using item-level **BCubed Precision ($P_B$)**, **BCubed Recall ($R_B$)**, and **BCubed F1-Score ($F_{1,B}$)**.

---

## 🧠 Why Retraining-Free?

1. **Compute & Memory Efficiency:** Avoids repeated GPU-intensive fine-tuning across noisy multi-script social media corpora.
2. **Reduced Overfitting Risk:** Prevents overfitting to platform-specific slang, informal spellings, or label skew in a single dataset.
3. **Cross-Encoder Reusability:** Keeps the underlying encoder weights frozen so the same smoothing and balanced clustering pipeline can be applied seamlessly across multiple pretrained backbones and corpus scales.

---

## ⚙️ Methodology Overview

![Architecture Diagram](figures/fig1_architecture.png)

1. **Frozen Embedding Extraction & $\ell_2$ Normalization:** Extract raw representations $h_i = f_\theta(x_i) \in \mathbb{R}^d$ and project them onto the unit hypersphere:
   $$z_i = \frac{h_i}{\Vert{}h_i\Vert{}_2} \in \mathbb{S}^{d-1}$$
2. **Neighborhood Context Smoothing:** Retrieve top-$k$ neighbors $\mathcal{N}_k(i)$ via FAISS/HNSW and compute smoothed unit vectors:
   $$\tilde{z}_i = \frac{w_0 z_i + \sum_{j \in \mathcal{N}_k(i)} w_{ij} z_j}{\left\Vert{} w_0 z_i + \sum_{j \in \mathcal{N}_k(i)} w_{ij} z_j \right\Vert{}_2}$$
3. **Balanced Cluster Assignment:** Assign smoothed vectors to $C$ spherical centroids $\{\mu_c\}_{c=1}^{C}$ subject to lower and upper cluster capacity bounds $[l_c, u_c]$.
4. **Evaluation:** Measure extrinsic clustering performance using BCubed $P_B$, $R_B$, $F_{1,B}$, cluster balance, multi-seed stability, and runtime/memory scaling.

---

## 📂 Repository Structure

```text
context-smoothed-balanced-clustering-banglish/
├── data/
│   └── README.md                  # Instructions for preparing BnSentMix & BLUGE
├── figures/
│   ├── fig1_architecture.png      # Pipeline architecture diagram
│   ├── fig2_geometric.png         # Unit hypersphere smoothing illustration
│   ├── fig3_multi_encoder.png     # Cross-encoder comparison plot
│   ├── fig4_ablation_stability.png# Ablation and multi-seed stability plot
│   └── fig5_scalability_clean.png # Runtime and memory scaling plot
├── src/
│   ├── extract_embeddings.py      # Frozen pretrained encoder inference + L2 norm
│   ├── context_smoothing.py       # FAISS / HNSW k-NN smoothing on S^(d-1)
│   ├── balanced_clustering.py     # Capacity-constrained balanced assignment
│   └── evaluate_bcubed.py         # BCubed Precision, Recall, F1 & balance metrics
├── run_pipeline.py                # End-to-end experiment runner
├── requirements.txt               # Python dependencies
└── README.md


Clone the Repository

git clone [https://github.com/](https://github.com/)<your-username>/context-smoothed-balanced-clustering-banglish.git
cd context-smoothed-balanced-clustering-banglish


Install Dependencies

pip install -r requirements.txt


python run_pipeline.py --encoder xlm-roberta-base --k 15 --clusters 3

