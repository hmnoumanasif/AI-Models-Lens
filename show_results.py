import json

import matplotlib.pyplot as plt
import pandas as pd

from src import modeling

task = modeling.TASKS["language_intelligence"]
data = {"llm_benchmarks": pd.read_csv(modeling.ROOT / "data/processed/llm_benchmarks.csv")}
meta = modeling.train_task(task, data)

print("Best model:", meta["algorithm"])
print("Best parameters:", json.dumps(meta["hyperparameters"]))
print("Search CV MAE:", round(meta["metrics"]["search_cv_mae"], 2))
print("Test MAE:", round(meta["metrics"]["test_mae"], 2))

folder = modeling.MODEL_DIR / task.key
res = pd.read_csv(folder / "test_residuals.csv")
print(res.round(2).to_string(index=False))

plt.scatter(res["predicted"], res["residual"])
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted Intelligence Index")
plt.ylabel("Residual (actual - predicted)")
plt.title("Held-out test residuals")
plt.savefig(folder / "residuals.png", dpi=150)
plt.show()