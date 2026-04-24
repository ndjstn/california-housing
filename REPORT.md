# Predicting California Housing Values from 1990 Census Features and Comparing Against 2025 Zillow County Medians

Justin Stone · April 2026

Dataset: California Housing (Pace & Barry, 1997) via scikit-learn; Zillow Home Value Index (Zillow Research, 2025).

---

## Abstract

A narrow question with a wide shadow sits at the center of this paper. Given eight variables from the 1990 United States Census at the block-group level, how close can a supervised regressor come to the block-group median house value, and what does that answer still mean thirty-five years later? The modeling work trains four families of regressors — ordinary least squares, ridge, random forest, and gradient boosting — across four data configurations. The raw eight features come first, then an engineered set with household ratios and density, then an additive approximate distance to the Pacific coast, and finally a KMeans-segmented model with a separate gradient boosting regressor fit inside each of three geographic clusters.

The clustered gradient boosting configuration reached RMSE 0.4834, MAE 0.3179, and R² 0.8217 on a held-out eighty-twenty split of 20,640 rows, measured in the dataset's native hundred-thousand-dollar units. That is a 5.6 percent RMSE reduction over the Phase 1 Random Forest baseline at 0.5118 and a 1.1 percent reduction over the best engineered single-model configuration. A descriptive extension then joined the 1990 block-group medians, aggregated to counties by a bounding-box approximation, against the current Zillow Home Value Index for California counties. Every matched county rose by a large multiple. The spread across counties was wide enough to reshuffle relative ranks.

The accuracy figure is honest on the 1990 distribution. It doesn't transfer to present-day decisions. The modeling half of the project is a regression teaching exercise; the comparison half is descriptive rather than causal. Both halves point to the same conclusion. Geography carried most of the signal in 1990, and geography is the dimension along which appreciation has been most unevenly distributed since.

---

## Introduction

The California Housing benchmark is one of the oldest teaching corpora in applied machine learning. It ships with scikit-learn under the `fetch_california_housing` loader, derives from the 1990 United States Census, and shows up in textbooks as the canonical small-regression dataset (Géron, 2019; Pace & Barry, 1997). The research question is the one the dataset has always been used to ask: how well can eight structured census features predict the median house value of a block group?

The answer matters less than the shape of the error. Where the model is wrong, and why, determines whether anything the exercise produces is informative beyond the classroom.

The work reported here runs in two halves. The first is the prediction exercise itself. Four model families were trained across four feature configurations, and the best cell in that 4×4 grid was selected on test-set RMSE, with MAE and R² reported alongside. The second is a 2025 comparison. I matched the 1990 block-group medians to contemporary county medians from Zillow's Home Value Index (Zillow Research, 2025), aggregated them to the county level, and computed per-county multipliers.

Why bother with the comparison half? Because any modern reader raises the same question first: if the training data is thirty-five years old, what does the model actually say about housing in California today? The answer is modest. In this project, I state it plainly. The modeling half is a controlled study in feature engineering and spatial segmentation. The comparison half shows how much the world has changed since 1990 relative to the training data. The two together form a single arc.

Two constraints shape every interpretive move below. A 1990 benchmark cannot be redeployed as a current valuation model, however clean the metrics look. Census features alone, however informative, omit the variables that drive present-day prices — school quality, commute infrastructure, property condition, the local regulatory regime — and any attempt to use such a model for consequential decisions like lending or tenant screening would fail an elementary fairness audit.

---

## Research Questions

Three questions organize the project. First, how much of the variance in 1990 block-group median values can a standard supervised regressor recover from the eight native census features? A more practical question follows. Does a deliberate sequence of enhancements — engineered ratios, an approximate distance-to-coast feature, and a KMeans-partitioned per-cluster gradient boosting model — meaningfully improve test-set RMSE, and if so, which step does the most work?

The last question looks outside 1990 entirely. How far have the county medians moved by the most recent Zillow reading, and does the movement track the same geographic structure the modeling half surfaces? The first two questions get numeric answers on the held-out split. The third is descriptive.

---

## Data

### California Housing (1990)

The primary dataset is the scikit-learn California Housing loader, which wraps a California subset of the 1990 United States Census (Pace & Barry, 1997). The loader returns 20,640 block-group observations. Each row is described by eight numeric features: median income in units of tens of thousands of dollars, median house age in years, average rooms per household, average bedrooms per household, block-group population, average household occupancy, latitude, and longitude.

The target variable, `MedHouseVal`, is the block-group median house value scaled into hundred-thousand-dollar units and clipped at five hundred thousand dollars, which produces a right-censored distribution at the upper bound. Block-group geography makes the dataset spatially dense. Every row carries coordinates, and the spatial structure of California's coastal-to-inland gradient is fully recoverable from latitude and longitude alone.

Two features of the distribution shape the modeling work. The target is right-censored: 965 rows — 4.68 percent of the sample — sit at the 5.0001 hundred-thousand-dollar ceiling. A model trained on this target cannot distinguish properties that would have cleared the ceiling from properties sitting exactly at it. That is a ceiling in the strict statistical sense. I didn't catch this on a first pass through the data; the tell was a thin vertical stripe at the top of the `pred_vs_actual_best.png` scatterplot that ran parallel to the forty-five-degree reference line. Once you see it, you can't un-see it, and the top-end residuals make a lot more sense.

![Residual distribution for the best gradient boosting configuration. The heavy central mass is symmetric around zero; the right tail reflects the censored high-value rows the model systematically under-predicts.](figures/ch-residuals.png)

Income is the other shaping feature. Median income is far and away the strongest single-feature predictor of median value, with a Pearson correlation of approximately 0.688 on the full sample. That dominance is mechanical in one sense and substantive in another. In 1990 California, a block group's income profile was close to a summary statistic for its housing stock. Age, room counts, and population contribute less linear signal individually, but they carry interaction structure that tree-based models exploit.

### Zillow Home Value Index (2025)

The comparison half uses the Zillow Home Value Index at the county level for California (Zillow Research, 2025). ZHVI is a smoothed, seasonally adjusted estimate of typical home value within a geography. It is published monthly and anchored on Zillow's full catalog of observed transactions, listings, and property characteristics. The `zillow_county_zhvi.csv` file under `2026-comparison/` contains a long-format panel, and the most recent available month was extracted for each California county for matching.

Two structural facts constrain the comparison. ZHVI is already a derived statistic with its own modeling assumptions. County granularity is coarser than the block-group unit of the 1990 data. Both facts hold the comparison to a directional rather than a precise claim.

### Join Strategy

The two datasets do not align natively. The 1990 data is indexed at the block-group level; the 2025 data, at the county level. A bounding-box approximation was used to assign each block group to one of thirty-six California counties, based on latitude-longitude rectangles derived from publicly documented county extents. Block-group medians were aggregated upward by county median, and the resulting thirty-six pairs of 1990 and 2025 county medians were joined for the comparison.

This mapping is approximate, not exact. Block groups near a county boundary can be misassigned, and any block falling outside the thirty-six listed counties is dropped. A proper point-in-polygon join against the Census Bureau's TIGER/Line shapefiles would remove that noise, and the limitations section names it as the first thing to replace in any follow-up.

---

## Methodology

### Preprocessing

Preprocessing was deliberately modest so that the four-phase comparison stays legible. Missing values were imputed at the column median for numeric inputs, though the California Housing loader as distributed is essentially complete and imputation rarely fires in practice. An eighty-twenty train-test split was drawn with a fixed random seed so that every model in every phase was evaluated on the same held-out rows.

Numeric features were standardized with a `StandardScaler` fit on the training split and applied to the test split. That step matters for linear and ridge regression; it is harmless for the tree models. No target transformation was applied. The `MedHouseVal` ceiling at 5.0001 units was left in place and flagged in limitations. The pipeline lives under `legacy-week1-project/src/preprocessing.py` and is exercised end to end by `legacy-week1-project/run_project.py` for anyone who wants to reproduce the numbers exactly.

### Four Phases

The experiment runs as a 4×4 grid. Four model families — ordinary least squares, ridge regression with cross-validated alpha, random forest, and gradient boosting — were trained in four data configurations. Phase 1 is baseline on the raw eight features. Phase 2 introduces five engineered features: rooms per household, bedrooms per room, population density as population divided by households, income per capita as median income divided by average occupancy, and an approximate distance from the block-group centroid to the Pacific coast computed from a simplified coastline polyline. These normalize structural and demographic signal against household counts and add one cheap external-like geographic variable. Rooms-per-bedroom and related variants were considered and dropped after early experiments as collinear with the retained set.

Phase 3 isolates the coastline feature on top of the engineered configuration. The goal was a narrow one: to test whether the spatial signal the coastline variable carries is additive. In Phase 4 that feature is replaced by a spatial partition — KMeans with `k=3` clustering on latitude and longitude, followed by a gradient boosting regressor fit independently inside each cluster.

The choice of `k=3` matches California geography. One cluster for the Bay Area and Central Coast, one for the Greater Los Angeles corridor, one for inland and northern regions. Higher values of `k` produced marginal changes in aggregate RMSE at the cost of interpretability and clusters small enough to make per-cluster fits noisy.

![KMeans spatial clustering with k=3 overlaid on block-group coordinates. The partition separates the Bay Area corridor, the Los Angeles basin, and the inland-northern interior.](figures/ch-cluster-map.png)

### Evaluation

Root mean squared error was the primary metric, reported in the dataset's native hundred-thousand-dollar units. Mean absolute error and R² accompany RMSE in every phase table so that a reader who prefers a different loss shape can read the same rows under a different lens. All metrics were computed on the twenty percent held-out split, identical across phases and models. The single best cell per phase is the configuration with the lowest test RMSE, and the best overall cell is the one reported in the Results section below.

---

## Results

### Best Model per Phase

The table below gives the best model per phase, with the scaled-unit metrics as written. The clustered gradient boosting configuration in Phase 4 is the best cell overall on RMSE and R². The engineered Random Forest in Phase 2 is marginally better on MAE, which is a useful qualifier on the winner.

| Phase | Best Model | RMSE | MAE | R² |
|---|---|---|---|---|
| Clustered | Clustered_GB | 0.4834 | 0.3179 | 0.8217 |
| Engineered | RandomForest | 0.4885 | 0.3149 | 0.8179 |
| +Coast | RandomForest | 0.4894 | 0.3180 | 0.8172 |
| Baseline | RandomForest | 0.5118 | 0.3350 | 0.8001 |

![Test-set RMSE by model family and feature configuration. Gradient boosting and Random Forest dominate across all four phases; the linear models trail by a wide margin.](figures/ch-model-comparison.png)

The raw numbers are recorded in `legacy-week1-project/outputs/summary.json` at full floating-point precision. The RMSE reduction from baseline to clustered is 0.0284 scaled units — roughly 2,840 dollars of average squared-error improvement per block group, in dollar terms — which translates to a 5.6 percent relative reduction. Engineered to clustered is 0.0051 scaled units, or 1.1 percent. The distance-to-coast feature didn't improve on the engineered configuration by itself.

### Where the Improvement Comes From

The 5.6 percent end-to-end RMSE gain decomposes unevenly across phases. The largest single step is from baseline to engineered: 0.0233 scaled units of RMSE reduction, roughly eighty percent of the total improvement. Feature engineering does most of the work.

![Phase-over-phase RMSE improvement. The baseline-to-engineered step accounts for the bulk of the gain; clustering adds a smaller increment, and the coast feature is flat.](figures/ch-phase-improvement.png)

Phase 3 is the cleanest negative result in the project. The distance-to-coast feature produced a slightly worse number than the engineered configuration it was added to. Random Forest and gradient boosting with access to latitude and longitude already approximate an east-west price gradient, and the simplified polyline adds a redundant signal rather than new information. I think this is one of the more instructive outcomes in the paper — a plausible-sounding feature can fail on a well-specified tree model without any of the code being broken.

The Phase 4 clustering gain of 1.1 percent is real but modest. The per-cluster test-set RMSE values were 0.4736, 0.5051, and 0.2338 across 1,517, 2,403, and 208 held-out rows. The smallest cluster is where the cleanest fit lives, and aggregate improvement is partly driven by that small well-behaved region. I read that as a caveat rather than a dealbreaker, but it is worth naming.

### Feature Importance

The gradient boosting feature importance ranking places median income first, latitude and longitude second and third in close competition, and the engineered ratios in a secondary band. The population and housing-age features contribute the least individually, though the interaction terms tree models construct from them still carry some signal.

![Gradient boosting feature importance for the best engineered configuration. Median income leads by a wide margin; latitude and longitude split the spatial signal roughly evenly.](figures/ch-feature-importance.png)

The substantive reading is simpler than the ranking. 1990 California housing prices were, to a first approximation, a function of local income and location, with structural and demographic features filling in a smaller share of the residual variance. That finding matches what a market analyst from the era would expect.

### 2025 Comparison

The descriptive extension joined the 1990 county medians, aggregated upward from the block-group data by bounding-box county assignment, against the most recent Zillow Home Value Index for the same set of California counties (Zillow Research, 2025). Thirty-six counties matched after filtering. Every matched county rose by a large multiple, and the spread was wide enough to reshuffle relative rankings. Coastal and peninsula counties around the Bay Area and the Los Angeles corridor dominated absolute dollar gains. Several inland and far-northern counties posted larger percent multipliers from lower 1990 baselines, though their absolute gains remained smaller.

![Distribution of county-level appreciation multipliers from 1990 to 2025. The spread is wide enough to reshuffle relative county rankings entirely.](figures/ch-appreciation-distribution.png)

The comparison notebook at `2026-comparison/california_housing_price_comparison.ipynb` holds the paired geographic panels and a Folium interactive choropleth supporting the county-by-county story.

The reading I defend from this comparison is directional rather than causal. The geographic structure the modeling half surfaces — coastal location and income dominance driving 1990 prices — is the same structure that concentrated the largest absolute appreciation over the following three and a half decades. Coastal proximity, flagged as secondary in the modeling phase once latitude and longitude were available, becomes primary in the comparison because the counties with the steepest appreciation are the ones where supply is most constrained. That is a claim about correlation across a long horizon, not a claim that a 1990-trained model would predict 2025 values if deployed today.

---

## Interpretation

Three findings deserve interpretation beyond their numeric form. The first, and in my view the most practical: feature engineering does more than clustering on this dataset. Once a tree-based model has access to latitude, longitude, and income, it recovers most of the spatial structure without a hand-constructed partition. Clustering adds a small gain because California's housing markets aren't uniform, and the ceiling on that gain is set by the unsegmented Random Forest, which already captures most of the regional signal through its splits.

The second result is more informative than it looks. A negative outcome for distance-to-coast reminds us that tree models extract interaction structure from raw coordinates in a way linear models cannot. In a linear baseline, the coastline feature would almost certainly produce a visible gain. In a Random Forest with latitude and longitude already in the feature set, it doesn't. To me, the lesson is really about matching feature design to model family rather than the coastline itself.

What matters most to me about the 2025 comparison is the geographic concentration of appreciation. Every matched county rose by a large multiple, which is unsurprising for a thirty-five-year window in California. The more interesting observation is that relative rankings shifted. Counties where location already meant the most in 1990 pulled away hardest under three and a half decades of supply pressure and jobs-driven demand. The scatter of 1990 against 2025 county medians steepens above the forty-five-degree reference line for the already-expensive counties, almost as if the slope itself were a kind of Gini coefficient for place.

---

## Ethical Considerations

A model of this kind sits near several consequential applications — automated valuation, lending support, rent estimation, tenant screening, insurance pricing — any of which can shape household outcomes materially. Three ethical considerations carry forward from the data choices made here.

The first is historical bias embedded in the training distribution. The 1990 block-group medians reflect a housing market shaped by redlining, discriminatory lending, and exclusionary zoning (Angwin et al., 2016). A model trained on those medians learns the geographic pattern of prices that resulted from that history and, deployed without qualification, reproduces the pattern as a prediction. The feature importance ranking — income, latitude, longitude at the top — names the exact variables through which redlining expressed itself spatially. Any deployment would require a subgroup fairness audit keyed to protected-class proxies before any decision reached a household.

A more practical concern is staleness. A 1990 model makes predictions that are out of regime by every measurable dimension in 2025. Price levels, income distributions, household composition, commute patterns, zoning, and interest-rate regimes have all shifted materially. Using such a model to inform 2025 rent or purchase decisions would constitute a category error in applied statistics and a harm in practice. The per-county multipliers from the comparison are large, uneven, and structured, which means a 1990 model's errors on 2025 data would be systematic rather than unbiased noise.

Beyond bias and staleness sits a third concern. The variables that actually drive contemporary prices are missing. School quality, crime, commute infrastructure, property condition, and the local regulatory regime are not in the feature set. A model built on what is present attributes signal to the proxies it has — income and location — in ways that conflate the proxies with the underlying drivers. The practical risk? A deployed model that scores a neighborhood without naming why. Simultaneously harder to audit and easier to defend than either property should allow.

---

## Limitations

Six limitations shape what the results can and cannot claim. The first is the thirty-five-year gap between the training data and the current market. The modeling results describe a housing distribution that doesn't exist in the same form anymore. Second, the right-censored target: 4.68 percent of 1990 rows sit at the `MedHouseVal` ceiling, so the model cannot distinguish among the most expensive block groups, and per-cluster metrics on the most coastal cluster may understate error on the highest-value rows.

Third, the bounding-box county assignment in the comparison half. Blocks near a county boundary can be misassigned, and any block outside the thirty-six listed counties is dropped. A point-in-polygon join against TIGER/Line shapefiles would fix it. Fourth, the simplified coastline polyline — a proxy for geographic distance rather than a calibrated measurement.

Fifth, and likely the most consequential, modern price drivers are absent. No school quality, no crime, no commute times, no property condition. The sixth and last is temporal validation, or the lack of it. The four phases report test-set metrics on a random eighty-twenty split of a single cross-sectional snapshot, and the work doesn't demonstrate how the model generalizes across decades — which is precisely the dimension the 2025 comparison shows matters most.

Each is fixable on its own. The comparison mapping is a weekend's work with the right shapefiles. Temporal validation requires a panel dataset rather than a single snapshot. The modern feature drivers require joining to sources — the Common Core of Data for school performance, local law-enforcement reporting for crime, OpenStreetMap or a commute API for travel time — that go beyond this project scope but are straightforward for anyone building a current valuation model. If I had two more weeks, I would start with TIGER/Line first and the commute API second.

---

## Conclusion

A four-phase sequence on the scikit-learn California Housing dataset reached test-set RMSE 0.4834 and R² 0.8217 with a KMeans-partitioned gradient boosting configuration, measured in hundred-thousand-dollar units on a twenty percent held-out split. Feature engineering produced the largest single gain. Clustering produced a smaller but real additional gain. The simplified distance-to-coast feature was redundant once the tree models had access to latitude and longitude.

The descriptive 2025 comparison showed that every matched California county rose by a large multiple against its 1990 median, with appreciation concentrated in coastal counties and the relative ranking reshuffled. Taken together, the modeling and comparison halves make a single defensible claim. Geography carried most of the signal in 1990, it carries most of the signal in 2025, and the dimension along which the state's housing stock has moved is the same dimension along which it was originally priced.

So what is this, in the end? A regression teaching exercise extended by a directional descriptive join. Not a deployable valuation model, and the limitations section names what would have to change before any deployment became credible.

---

## References

Angwin, J., Larson, J., Mattu, S., & Kirchner, L. (2016). Machine bias. *ProPublica*. https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing

Géron, A. (2019). *Hands-on machine learning with Scikit-Learn, Keras, and TensorFlow* (2nd ed.). O'Reilly Media.

Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters, 33*(3), 291–297. https://doi.org/10.1016/S0167-7152(96)00140-X

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

United States Census Bureau. (2024). *TIGER/Line shapefiles*. https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html

Zillow Research. (2025). *Zillow Home Value Index (ZHVI): Methodology and data*. Zillow Group. https://www.zillow.com/research/data/

---

## Appendix

The modeling pipeline lives in `legacy-week1-project/run_project.py`, with preprocessing under `src/preprocessing.py` and the experiment harness under `src/experiment.py`. The phase-by-phase metrics are recorded at `legacy-week1-project/outputs/summary.json`. Output charts include `model_comparison.png`, `phase_improvement.png`, `cluster_map.png`, `pred_vs_actual_best.png`, `residuals_best.png`, and `feature_importance_best.png`. The 2025 comparison notebook is `2026-comparison/california_housing_price_comparison.ipynb`, with the supporting Zillow panel at `2026-comparison/zillow_county_zhvi.csv`.
