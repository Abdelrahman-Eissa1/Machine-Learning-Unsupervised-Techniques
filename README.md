# Machine Learning: Unsupervised Techniques

Exercises from the unsupervised machine learning course (Sepp Hochreiter's curriculum) in the BSc Artificial Intelligence at JKU Linz. Each module separates the algorithm (`engine.py`) from the experiments (`analysis.py`). Maximum likelihood, PCA, factor analysis and t-SNE are implemented from scratch in NumPy; kernel PCA and FastICA come from scikit-learn and are used for experiments and comparisons.

## 🛠 Modules

### 📐 [1. Estimation Theory & Maximum Likelihood](./estimation-theory)
*   Computed Gaussian log-likelihoods in NumPy.
*   Measured estimator precision via Fisher Information and the Cramér-Rao Lower Bound (CRLB).

### 📈 [2. Poisson Likelihood Optimization](./poisson-likelihood-analysis)
*   Derived the maximum likelihood estimator for Poisson data and checked it against a numerical grid search.
*   Plotted the concave log-likelihood curve and its maximum.

### 🧬 [3. Principal Component Analysis](./principal-component-analysis)
*   Implemented PCA from scratch (covariance matrix and eigendecomposition) and projected the Iris data to 2D.
*   Compared explained variance per component.

### 🖼️ [4. PCA Compression & Kernel Manifolds](./pca-kernel-compression)
*   **Eigenfaces:** Compressed and reconstructed face images with PCA at different explained-variance levels (scikit-learn).
*   **Kernel PCA:** Used an RBF kernel to separate data that linear PCA cannot.

### 🎤 [5. Independent Component Analysis (ICA)](./ica-analysis)
*   **Blind Source Separation:** Recovered three audio sources from their linear mixtures with FastICA (the "cocktail party problem").
*   **Image features:** Showed on CIFAR-10 that ICA finds localized edge filters while PCA finds global patterns.

### 🧬 [6. Factor Analysis (Generative Optimization)](./factor-analysis)
*   Implemented factor analysis in NumPy and compared **gradient descent** with **expectation maximization (EM)**.
*   Used the matrix inversion lemma (Woodbury identity) to make the inversion cheaper.

### 🌀 [7. Manifold Learning (t-SNE from Scratch)](./manifold-learning)
*   Implemented t-SNE from scratch: binary search for each point's kernel width to match the perplexity, Student-t similarities and the KL-divergence gradient.
*   Compared six dimensionality reduction methods (PCA, ICA, MDS, Isomap, LLE, t-SNE) on the same data.

## 🧰 Tech Stack
*   **Languages:** Python 3.x
*   **Scientific Computing:** NumPy, SciPy, Pandas
*   **Machine Learning:** scikit-learn (kernel PCA, FastICA and comparison methods)
*   **Data Visualization:** Matplotlib, Seaborn

## 📂 Repository Structure
To maintain a professional library format, each module is organized as follows:
*   `engine.py`: Core mathematical logic, class wrappers, and algorithm implementation.
*   `analysis.py`: Script for data generation, experimentation, and visualization.
*   `results/`: Exported graphical analysis and performance metrics.

---
**Author:** Abdelrahman Eissa – Bachelor of Artificial Intelligence

## 📂 Data
Iris is downloaded automatically. The other modules expect the course's data files (`poisson.csv`, `faces94.csv`, `pca4.csv`, `cifar-10.npy`, `wine.data`) next to the script; they are not included in this repository. Install the libraries with `pip install -r requirements.txt`.
