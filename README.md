<h1 align="center">
  🌲 Random Forest vs. 🚀 XGBoost: Wholesale Customers Classification
</h1>

<p align="center">
  <em>A personal exploration into machine learning by <a href="https://github.com/CodeWithAnurup">@CodeWithAnurup</a></em>
</p>

---

## 👋 Hi there, I'm Anurup! 
Welcome to my machine learning playground! In this project, I dive deep into comparing two of the most powerful tree-based ensemble models—**Random Forest** and **XGBoost**. The goal? To predict the purchasing `Channel` (Hotel/Restaurant/Café vs. Retail) based on the annual spending features of wholesale customers.

### 🎯 Project Goals
- [x] Perform extensive Exploratory Data Analysis (EDA).
- [x] Train and hyperparameter-tune a Random Forest classifier.
- [x] Train and hyperparameter-tune an XGBoost classifier.
- [x] Compare their performance, feature importance, and learning curves.
- [x] Analyze cases where XGBoost struggles (the "Fails" chart).

---

## 📊 Visuals from the Notebooks

<details>
<summary>👉 <strong>Click to expand: Exploratory Data Analysis (EDA)</strong></summary>
<br>
Let's first understand how our target variable and features are distributed!

**Correlation Heatmap (Random Forest Notebook)**
<img src="visuals/RF_output_4.png" width="800">

**Feature Pairplot (XGBoost Notebook)**
<img src="visuals/XGB_output_15.png" width="800">
</details>

<details>
<summary>👉 <strong>Click to expand: Model Evaluation (ROC & Confusion Matrix)</strong></summary>
<br>
Here is how the models performed against the test set.

**Random Forest Confusion Matrix**
<img src="visuals/RF_output_7.png" width="800">

**XGBoost ROC Curve**
<img src="visuals/XGB_output_19.png" width="800">
</details>

<details>
<summary>👉 <strong>Click to expand: Feature Importance & Training Curves</strong></summary>
<br>
What features are driving the predictions?

**XGBoost Feature Importance (Weight, Gain, Cover)**
<img src="visuals/XGB_output_21.png" width="800">

**XGBoost Training vs Test Loss**
<img src="visuals/XGB_output_16.png" width="800">
</details>

<details>
<summary>👉 <strong>Click to expand: The XGBoost Fails Chart</strong></summary>
<br>
Even powerful models like XGBoost aren't perfect. I've analyzed the specific cases where XGBoost failed to generalize.

<img src="visuals/XGBoost_Fails_Chart_1.png" width="800">
<img src="visuals/XGBoost_Fails_Chart_2.png" width="800">
</details>

---

## 🚀 Key Takeaways

1. **Random Forest** provided a very robust baseline out-of-the-box, with great precision and recall without too much hyperparameter fuss.
2. **XGBoost** showed its strength in handling complex feature interactions, but as seen in the training curves, it required careful tuning (like controlling `learning_rate`, `max_depth`, and `gamma`) to prevent overfitting.
3. The **Detergents_Paper** and **Grocery** features were overwhelmingly the most important predictors for classifying a customer as Retail vs. Hotel/Restaurant/Café.

## 💻 How to Run

Feel free to clone this repository and play with the notebooks yourself!

```bash
git clone https://github.com/CodeWithAnurup/comparison-xgb-vs-rf.git
cd comparison-xgb-vs-rf
# Make sure you have jupyter and scikit-learn installed!
jupyter notebook
```

---
*Created with ❤️ by Anurup ([@CodeWithAnurup](https://github.com/CodeWithAnurup))*
