# Splits

`train_val.csv` assigns every official `train` page to `train` or `val`. It has one row per page: `file_name`, `source`, `source_detail`, `annotation_source`, `split`.

- About 10% of pages per source go to validation (133 of 1,330), sampled with seed 42.
- All regions of a page stay in that page's split. The metadata has no writer or document IDs, and train has no exact duplicate images, so no further grouping is possible.
- Train dictation pages all copy the same 2024 dictation text, so validation dictation is partly memorisable. Report results per source.
- This manifest uses the v2.2 human annotations. Use v3.0 for official test after model selection and for silver. [Dataset setup](../README.md)
- `silver_pool.csv` lists the v3.0 page IDs selected for the shared training pool. [Pool record](../silver.md)
- `vlm_extra_silver.csv` adds 567 screened v3.0 pages for the non-handwriting VLMs only (328 for tables and 239 for printed text). These are separate from the reviewed pool.

`train_val.csv` was written by `notebooks/01_htr_pilot.ipynb`. The CV baseline reuses this exact file; `results/cv/baseline.json` records its SHA-256. The grouping limitations above still apply.
