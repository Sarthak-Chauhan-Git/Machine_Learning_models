# Applied machine learning experiments

Three early learning exercises, not production models or trading tools.

| Experiment | Local entry point | Status |
| --- | --- | --- |
| [Stock market direction](StockMarketPrediction) | `python StockMarketPrediction/Model.py --csv path/to/data.csv` | Date-ordered holdout; TF-IDF fitted on training data only |
| [Music genre classification](MusicGenreClassification) | `python MusicGenreClassification/Main.py --data-dir path/to/genres_original` | Exploratory MFCC comparison, not a verified independent benchmark |
| [Sentiment analysis](SentimentAnalysis) | `python SentimentAnalysis/Model.py --csv path/to/labelled.csv --text-col text --label-col sentiment` | Requires a separately verified sentiment dataset |

## Setup

Use Python 3.11 in a fresh environment. Install only the direct dependencies for the experiment you want, for example:

```bash
python -m venv .venv
# Activate the virtual environment for your operating system first.
python -m pip install -r StockMarketPrediction/requirements.txt
python StockMarketPrediction/Model.py --help
```

The per-experiment requirement files pin direct dependencies; they are not a complete transitive lock or proof of an executed environment. After installation, record `python -m pip freeze` for an exact repeat run. No benchmark result is claimed here.

## Data provenance and limitations

- The two committed CSV paths `StockMarketPrediction/Combined_News_DJIA.csv` and `SentimentAnalysis/Twitter_Dataset.csv` are byte-identical (same tracked Git blob). The latter is not evidence of a Twitter sentiment corpus. Do not interpret the stock labels as positive/negative sentiment; provide a separate dataset with documented sentiment labels.
- The stock experiment classifies historical direction labels against headline text, not company profitability or future tradable performance. The original data source and redistribution terms for the committed CSV have not been verified.
- The music folder includes genre-labelled audio and feature CSVs. The source edition, audio rights and redistribution terms for the committed copies have not been verified. Use only audio you have permission to use, obtain datasets through their authorized publisher and don't add more media to Git. The original random split and model comparison are exploratory estimates, not evidence of generalization to independent recordings.
- The existing large assets remain untouched in this change. Review source licenses and separate data from code before further redistribution; Git history needs separate consideration.

For an independent end-to-end engineering project, see [Dastak](https://github.com/Sarthak-Chauhan-Git/Dastak), currently in development.
