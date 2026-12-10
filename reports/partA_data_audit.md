# Data Quality Assessment

| Dimension | Defect identified | Affected records | Cleaning action / Result |
|---|---|---:|---|
| Accuracy | Exact duplicate rows | 400 | Removed using `drop_duplicates()` |
| Accuracy | Impossible records (zero items or negative distance) | 40 | Removed |
| Accuracy | Invalid distances in cleaned data | 0 | No invalid distances remained |
| Accuracy | Invalid item counts in cleaned data | 0 | No invalid item counts remained |
| Completeness | Missing distance values | 479 | Imputed using training median |
| Completeness | Missing preparation time values | 360 | Imputed using training median |
| Completeness | Missing rider load values | 359 | Imputed using training median |
| Completeness | Missing weather values | 239 | Imputed using training mode |
| Consistency | Bangalore and inconsistent city formatting | 76 Bangalore records, plus casing/whitespace variants | Standardized city names |
| Consistency | Weather values represented as text "NA" | 240 after duplicate removal | Converted to actual missing values |
| Timeliness | Orders outside expected date range | 0 | No timeliness defects found |

**Overall assessment:** The raw dataset contained duplicate records, inconsistent categorical values, missing values and impossible records. These were addressed through cleaning, standardization, validation and train-based imputation. The final cleaned dataset contains 11,960 records. The cleaned dataset retains missing values for the required train/test preprocessing workflow; the imputed datasets have no missing values in the four specified columns.