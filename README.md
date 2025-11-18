# How to run the code

All scripts are located in the `scripts` directory and load data from `data` and save e.g. plots to `outputs`.
The relative paths to the files are written from the `scripts` directory perspective.

Additionally the scripts are named with a prefix giving the order they should be run in.
e.g. `01_eda.py`

1. Run script `01_eda.py` to perform the Exploratory Data Analysis.
   It will create plots and save them to the  `outputs` directory.
   
2. Run script `02_modeling_classical.py` to setup and perform the logit regression.
   It also provides some diagnostic values and plots.

3. Run script `03_ML_approach.py` to fit a Gradient Boost Model.
   It is also analyzed here using SHAP methods.

4. Run script `04_Credit_limit_estimation.py` to simulate the given scenario for the model based credit limit estimation approach.

The discussion of all the results can be found in `write_up.md` or `write_up.pdf`
