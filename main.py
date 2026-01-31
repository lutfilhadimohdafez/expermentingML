import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# 1. Create a dataset with 2 clusters of 'normal' points
rng = np.random.RandomState(42)
X_normal = 0.3 * rng.randn(100, 2)
X_normal = np.r_[X_normal + 2, X_normal - 2] # Two groups

# 2. Add some random 'weird' points (outliers)
X_outliers = rng.uniform(low=-4, high=4, size=(20, 2))
X = np.r_[X_normal, X_outliers]

# 3. Train the Isolation Forest
clf = IsolationForest(contamination=0.1, random_state=42)
clf.fit(X)

# 4. Create a grid to show the "Anomaly Zones"
xx, yy = np.meshgrid(np.linspace(-5, 5, 50), np.linspace(-5, 5, 50))
Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# 5. Plot everything
plt.title("Isolation Forest: Finding the 'Banana Guys'")
plt.contourf(xx, yy, Z, cmap=plt.cm.Blues_r) # The 'Forest' depth

plt.scatter(X_normal[:, 0], X_normal[:, 1], c='white', s=20, edgecolor='k', label="Normal")
plt.scatter(X_outliers[:, 0], X_outliers[:, 1], c='red', s=20, edgecolor='k', label="Outliers")

plt.legend()
plt.savefig('isolation_forest_viz.png')
