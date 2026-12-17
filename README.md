GROUP54_CENG313: Forecasting Sticker Sales

Group ID: 54

Member: Bekir Esen, 23118080701

Competition: https://www.kaggle.com/competitions/playground-series-s5e1

This project is for the Kaggle Playground competition "Forecasting Sticker Sales". The goal is to predict how many stickers are sold each day in 6 countries, 3 stores and 5 products for 2017 to 2019, using daily sales from 2010 to 2016. Predictions are scored with MAPE (mean absolute percentage error), so lower is better. The competition is closed, so I evaluated my models with late submissions.

Current Kaggle score (late submission): 7.26% public, 6.14% private.

Assignment 1 (assignment1_eda_baseline.ipynb). I explored the data and built a baseline. Country turned out to be the biggest factor by far (Kenya sells around 20 stickers a day, Norway around 1,400), followed by product and store, and weekends sell more than weekdays. The missing sales values are all in Canada and Kenya, mostly for the lowest-selling product, so I treated them as tiny unrecorded sales and dropped them. The baseline is a LightGBM model on calendar features and the category columns, trained on a log-transformed target so that its errors are relative like MAPE. Trained on 2010 to 2015 and tested on 2016, it scores 6.94% MAPE, compared with 10.35% for a naive "last year's average" baseline. On Kaggle it scored 12.55% public and 16.36% private, much worse than validation, because the test period is three years ahead and tree models cannot extrapolate the yearly level shifts in the data.

Assignment 2 (assignment2_solution.ipynb). I fixed that weakness in two steps. First, each country's sales turned out to move with its GDP per capita: after dividing yearly sales by GDP, all six countries follow almost the same flat line. So I download GDP per capita from the World Bank API and train the model on sales divided by GDP, then multiply the predictions back by GDP. The model no longer has to extrapolate the level, because the known GDP for 2017 to 2019 carries it. This took the 2016 validation MAPE from 6.94% to 6.29% and the Kaggle private score from 16.36% to 6.31%. Second, I added the number of days since the last public holiday in each country, using the holidays library, to capture the sales spikes that start on holidays and fade over a few days. This brought validation to 6.00% and the Kaggle scores to 7.26% public and 6.14% private. Screenshots of the scores are in the submissions folder.

To get the data, accept the competition rules on the Kaggle page (Late Submission), download everything from the Data tab, and unzip train.csv and test.csv into a folder called data in the repository root. The data folder is not committed. The Assignment 2 notebook downloads GDP from the World Bank, so it needs an internet connection; if the API is unavailable it uses the saved copy in external/gdp_per_capita.csv.

To run the project, create a virtual environment, install the packages and open the notebooks from the repository root:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    jupyter notebook

Then open either notebook and run all cells. The reusable code is in the src folder: data.py loads the data and builds the features (calendar parts, GDP, holidays), models.py has the baselines and the LightGBM models, and utils.py has the MAPE metric and the submission writer.

This project was developed with generative AI assistance for the code and the write-up. The decisions, runs and results are my own, and I can explain every cell.
