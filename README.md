# Data Ethics and Visualization Audit

**Project by Khalid**

Can a chart exaggerate a small disparity? Can a model learn a large one from historical labels? This project uses a reproducible synthetic experiment to demonstrate both. Its visualization examples were inspired by the course presentation *The Ethics of Data Visualization*.

![The same approval rates, 52.43% and 51.34%, shown with zero and truncated baselines](results/axis_comparison.png)

Both panels show a gap of **1.09 percentage points**. The zoomed bar chart starts near 50%, so differences in visible bar lengths exaggerate the gap. The first panel uses the full range of the rate. The two charts use identical values and show those values directly.

## Experiment

We simulate 6,000 applicants in two arbitrary groups. Cash flow and debt contribute to a simulated qualification score. The historical label applies a higher cutoff to Group B. A separate proxy feature correlates with group membership. The group is kept for the audit and excluded as a direct input to all three models.

All comparisons use logistic regression, a 0.5 decision threshold, and the same 1,800 held-out applicants (906 in A and 894 in B). We evaluate all predictions against simulated reference qualification. Each group has 456 reference-qualified applicants on the test split. Standardization is fit on the training data only.

![Group selection and true positive rates for three model configurations, with a shared zero-to-100% scale](results/fairness_audit.png)

| Training setup | Selection A | Selection B | Qualified approved A | Qualified approved B |
| --- | ---: | ---: | ---: | ---: |
| Historical labels with proxy | 49.56% | 31.66% | 81.80% | 58.11% |
| Historical labels without proxy | 39.40% | 40.04% | 70.61% | 71.49% |
| Reference labels without proxy | 52.43% | 51.34% | 83.99% | 85.53% |

Removing the simulated proxy narrowed the selection gap, while approval of qualified Group A applicants fell. Training on the simulated reference labels raised qualified approval in both groups compared with training on historical labels without the proxy. See the [CSV](results/group_metrics.csv) for false positive rates, accuracy and exact denominators.

## Chart and data choices

- Use a shared zero-to-100% scale for the grouped bar charts and pattern the bars so group identity is available without relying on color alone.
- Publish all model configurations and label each outcome. Selection rate divides approvals by all applicants. True positive rate divides approvals of qualified applicants by qualified applicants. False positive rate divides approvals of unqualified applicants by unqualified applicants.
- Use generated data to avoid exposing personal records. The synthetic reference labels are available by design. In practice, establishing a reference outcome would require independent validation.
- Treat these results as a single simulated experiment. There are no uncertainty intervals or threshold sensitivity analyses, and the values do not generalize to actual lending decisions.

## Run locally

Use Python 3.11 or later with package wheels available for the pinned versions.

```bash
python -m pip install -r requirements.txt
python audit.py
```

The script recreates both charts and the metrics CSV in `results/` with fixed random seeds.

## References

- [W3C WCAG guidance on use of color](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html)
- [Google Machine Learning Crash Course on fairness metrics](https://developers.google.com/machine-learning/crash-course/fairness/evaluating-for-bias)
