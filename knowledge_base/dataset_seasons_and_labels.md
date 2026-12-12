# District crop dataset: seasons, labels and columns

This note summarises the data card of the India District Crop Dataset (1997-2015) that powers the
AgriSmart AI crop recommendation module.

Each row is one district, in one agricultural year, in one season. The label `dominant_crop` is the crop
with the largest sown area in that district, year and season, after excluding plantation crops
(coconut, arecanut, tea, coffee, rubber, cashew) and aggregate categories. Paddy is merged into Rice.
It is an observed outcome that reflects irrigation, markets and support prices as much as agronomy.
It is not a proven optimal crop, highest-profit crop or highest-yielding crop.

The agricultural year Y means Y/Y+1. The climate window for each season is:
Kharif is June to October of year Y. Rabi is November of year Y to March of year Y+1.
Whole Year is June of year Y to May of year Y+1. Summer is March to May of year Y+1.
Autumn is September to November of year Y. Winter is December of year Y to February of year Y+1.
The `rainfall_mm` column is the total for the season window, and the `annual_*` columns cover June of
year Y to May of year Y+1.

The dataset has 34,903 rows, 48 columns, 652 districts, 34 states and union territories, six seasons and
63 observed dominant crops. Feature columns have no missing values. Rice is the most frequent
label at roughly 30 percent of rows, so the classes are strongly imbalanced.
