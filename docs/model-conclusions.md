14/12/2026

### **Key findings from Notebooks 04 and 05 – Numerical evidence**

1\. **Demand forecasting improved:** LightGBM achieved **35.08% validation WAPE** and **33.61% test WAPE**, compared with the Moving Average baseline's **36.42% test WAPE**. This demonstrates better demand prediction than the baseline.

2\. **Consistent category performance:** LightGBM achieved test WAPE of **33.10% for FOODS, 34.10% for HOBBIES, and 33.64% for HOUSEHOLD**, showing relatively consistent forecasting performance across categories.

3\. **Limited product-level price information:** Out of **2,967 products**, only **576 (19.4%)** had sufficient historical price variation. The estimation process used **418 product-shrunk estimates** and **2,549 category-pooled estimates**.

4\. **Demand is negatively associated with price:** Overall median elasticity was **-0.874**. Category medians were FOODS **-0.874**, HOBBIES **-1.086**, and HOUSEHOLD **-0.753**. However, **2,786 estimates were low-confidence**, highlighting the limitations of historical price data.

**Overall result:** The notebooks demonstrate that ML models can improve demand forecasting and estimate price sensitivity, but sparse price variation and low-confidence elasticity estimates mean further validation is needed before making reliable pricing decisions.