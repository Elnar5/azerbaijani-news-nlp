# Data

The dataset is not included in this repository due to licensing restrictions. Place train.csv and test.csv in the
corresponding data/ folders.

Each part of the code reads the files from its own `data/` folder:

```
relevance/data/train.csv                id,title,relevant
relevance/data/test.csv                 id,title
relevance/data/sample_submission_relevance.csv
sentiment/data/train.csv                id,title,sentiment
sentiment/data/test.csv                 same file as the relevance test
sentiment/data/sample_submission_sentiment.csv
sentiment/package/data/{train,test}.csv for the inference package
team/data/relevance_train.csv, team/data/sentiment_train.csv, team/data/test.csv
team/work/splits/<track>_neardup_folds.csv   (id,fold — near-duplicate cluster folds)
```

All of these paths are git-ignored, as are every `*.csv` / `*.parquet` / `*.jsonl` file, out-of-fold predictions
(`oof/`), submissions (`subs/`), external / paraphrase data and model weights.
