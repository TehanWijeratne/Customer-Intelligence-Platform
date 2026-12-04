# Data

The raw data isn't committed to Git, because of file size and the dataset's Kaggle licence.

## How to get it

1. Download the dataset from Kaggle: <https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset> (this needs a free Kaggle account).
2. Unzip it into `data/raw/`, so the folder contains exactly:

```
data/raw/customer_churn_dataset-training-master.csv   (23,448,754 bytes, 440,833 data rows)
data/raw/customer_churn_dataset-testing-master.csv    ( 3,282,220 bytes,  64,374 data rows)
```

The file sizes and row counts above are from my download on 4 December 2026. If yours are different, the Kaggle version has changed, and the audit should be run again.

## Folders

| Folder | Contents | Rule |
|---|---|---|
| `raw/` | Original Kaggle CSVs | Never edited. All cleaning happens in code. |
| `interim/` | Cleaned data (e.g. empty row removed, types fixed) | Created by scripts, can be deleted and rebuilt |
| `processed/` | Model-ready data | Created by scripts, can be deleted and rebuilt |

## Known issues

See [docs/01_data_quality_report.md](../docs/01_data_quality_report.md). In short:

- The training file has one fully empty row.
- `CustomerID` and row order are linked to the label.
- `Total Spend` decimals are linked to the label in the training file.
- The test file follows different patterns from the training file.
