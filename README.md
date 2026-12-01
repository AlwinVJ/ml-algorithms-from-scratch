# ML Algorithms From Scratch

A hands-on implementation of Machine Learning algorithms from scratch using Python and NumPy, focusing on understanding the mathematical foundations, underlying mechanisms, and computational logic behind each algorithm.

This repository serves as a continuous learning project where I implement Machine Learning algorithms one by one, without relying on pre-built machine learning implementations. The objective is to understand not just how to use an algorithm, but how it actually works internally.

## Objectives

- Understand the mathematical foundations behind Machine Learning algorithms.
- Implement algorithms from scratch using Python and NumPy.
- Translate mathematical equations into computational logic.
- Explore optimization techniques and algorithmic complexity.
- Validate implementations against established libraries such as Scikit-learn.
- Build a structured collection of reusable Machine Learning implementations.

## Repository Structure

```text
ml-algorithms-from-scratch/
│
├── data/
│
├── notebooks/
│   ├── linear_regression.ipynb
│   └── kmeans_clustering.ipynb
│
├── src/
│   ├── supervised/
│   │   └── linear_regression.py
│   │
│   └── unsupervised/
│       └── kmeans.py
|
├── evaluation_metrics_notes/
    ├── linear_regression_evaluation_metrics.md
│
│
├── README.md
└── requirements.txt
```

*The repository structure will evolve as more algorithms are implemented.*

## Implemented Algorithms

Algorithms are organized according to their respective Machine Learning categories.

### 1. Supervised Learning

Algorithms that learn patterns from labeled training data to make predictions.

| Algorithm | Implementation | Concepts Covered | Status |
|---|---|---|---|
| Linear Regression | Python, NumPy | OLS, Cost Function, Gradient Descent, Model Evaluation | Completed |
| Logistic Regression | Python, NumPy | Sigmoid, Binary Cross-Entropy, Gradient Descent | Planned |
| K-Nearest Neighbors | Python, NumPy | Distance Metrics, Nearest Neighbors, Classification | Planned |
| Decision Tree | Python, NumPy | Entropy, Information Gain, Gini Impurity | Planned |
| Support Vector Machine | Python, NumPy | Hyperplanes, Margins, Hinge Loss | Planned |
| Naive Bayes | Python, NumPy | Bayes' Theorem, Conditional Probability | Planned |

### 2. Unsupervised Learning

Algorithms that discover hidden structures and patterns in unlabeled datasets.

| Algorithm | Implementation | Concepts Covered | Status |
|---|---|---|---|
| K-Means Clustering | Python, NumPy | Centroids, Euclidean Distance, WCSS, Iterative Optimization | In Progress |
| Hierarchical Clustering | Python, NumPy | Agglomerative Clustering, Linkage Methods | Planned |
| DBSCAN | Python, NumPy | Density-Based Clustering, Epsilon, MinPts | Planned |
| Principal Component Analysis (PCA) | Python, NumPy | Covariance Matrix, Eigenvalues, Eigenvectors | Planned |

### 3. Ensemble Learning

Algorithms that combine multiple models to improve predictive performance.

| Algorithm | Implementation | Concepts Covered | Status |
|---|---|---|---|
| Random Forest | Python, NumPy | Bagging, Bootstrap Sampling, Feature Randomness | Planned |
| AdaBoost | Python, NumPy | Boosting, Weak Learners, Sample Weights | Planned |
| Gradient Boosting | Python, NumPy | Residuals, Loss Functions, Sequential Learning | Planned |

### 4. Neural Networks

Fundamental neural network architectures and their underlying computational mechanisms.

| Algorithm | Implementation | Concepts Covered | Status |
|---|---|---|---|
| Perceptron | Python, NumPy | Weights, Bias, Activation Functions | Planned |
| Multilayer Perceptron | Python, NumPy | Forward Propagation, Backpropagation | Planned |

*This list represents the intended learning roadmap, not a commitment to implement every algorithm.*

## Implementation Philosophy

Every algorithm is developed with the following principles:

1. **Mathematical Understanding:** Study the underlying equations and theoretical foundations before implementation.
2. **From-Scratch Development:** Implement the core algorithm using fundamental Python operations and NumPy rather than relying on pre-built implementations.
3. **Modular Design:** Maintain reusable and organized Python modules.
4. **Practical Experimentation:** Test implementations using real-world or synthetically generated datasets.
5. **Visualization:** Use appropriate visualizations to understand algorithmic behaviour.
6. **Validation:** Compare results against established implementations to identify potential discrepancies and verify correctness.

## Technology Stack

- **Python** – Core programming language.
- **NumPy** – Numerical computations and matrix operations.
- **Pandas** – Data manipulation and preprocessing.
- **Matplotlib** – Data visualization.
- **Scikit-learn** – Dataset generation and reference implementations for validation.
- **Jupyter Notebook** – Interactive experimentation and demonstrations.
- **Pytest** – Unit testing and implementation validation.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/AlwinVJ/ml-algorithms-from-scratch.git
```

### 2. Navigate to the project directory

```bash
cd ml-algorithms-from-scratch
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Learning Resources

The following resources are useful for understanding the theoretical and practical foundations of Machine Learning:

- [Stanford CS229 – Machine Learning](https://cs229.stanford.edu/)
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [3Blue1Brown – Neural Networks](https://www.3blue1brown.com/topics/neural-networks)

## Project Status

This is an ongoing project. New algorithms, improvements, mathematical explanations, experiments, and tests will be added incrementally.

The repository will continue to evolve as I explore different areas of Machine Learning and deepen my understanding of the algorithms that power modern AI systems.

## Author

**Alwin VJ**

Artificial Intelligence & Machine Learning Enthusiast

- GitHub: [@AlwinVJ](https://github.com/AlwinVJ)
- LinkedIn: [Alwin VJ](https://www.linkedin.com/in/alwin-v-j/)

---

*Understanding the mathematics. Implementing the logic. Building from scratch.*
