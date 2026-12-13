# RoboGuard: Robot Arm Health Monitor and Grip-Failure Predictor

AI Mini Project (Lab 14), Programming for Artificial Intelligence,
BS Robotics and AI, Semester 3.

**Group members:** 
     Ayman Khalid (fa25b2-rai-026)
     Falak Shahid (fa25b2-rai-026)
     Maheer Sadiq (fa25b2-rai-025)

## Problem
Collaborative robot arms run thousands of cycles. When the gripper drops its
object ("grip lost"), production stops or the part is damaged. RoboGuard
cleans real robot-arm sensor data, shows it in a dashboard, and trains a
Random Forest model to predict grip-loss events.

## Dataset
UR3 CobotOps (Tyrovolas et al., 2024, UCI Machine Learning Repository,
CC BY 4.0). 7,409 rows x 24 columns, one row per second, 264 work cycles.
Target: `grip_lost` (only 3.3% of rows are grip-loss events).
Place the file at `data/dataset_02052023.xlsx`.

## Data problems found and fixed
- 1,072 missing cells (46 rows had every sensor empty): empty rows dropped,
  the rest filled with the column median.
- A column name with a trailing space (`"cycle "`): stripped in the loader.
- Timestamps stored as text, some with extra quote marks: quotes removed,
  then converted to date-time.
- 1 duplicate row removed.
- Many speed outliers (IQR rule): flagged but not deleted, because they come
  from normal robot motion.

## Project structure

    RoboGuard/
      app.py            Streamlit app (only calls backend functions)
      conftest.py       helps pytest find the core package
      requirements.txt
      core/
        loader.py       DataLoader: reads and validates CSV/XLSX
        cleaning.py     BaseProcessor -> Cleaner (inheritance)
        analysis.py     Analyzer: statistics, correlation, IQR outliers
        model.py        GripModel: split, scale, Random Forest, metrics
        charts.py       Matplotlib charts (mako colour palette)
        pipeline.py     load -> clean -> analyze -> model -> save
      tests/
        test_roboguard.py
      data/
      reports/

## How to run

    python -m pip install -r requirements.txt
    python -m streamlit run app.py
    python -m pytest -q

## Results
The split keeps whole cycles together (rows of one cycle are almost copies
of each other, so a random split would leak information).
With the default settings: accuracy 0.96 (the "always False" baseline is
0.957), precision 0.75, **recall about 0.10**, F1 about 0.17.
The model is weak at finding grip-loss events: it caught 6 of 61 in the test
set. Accuracy alone is misleading for a rare event, so recall and F1 are the
main metrics.

## Limitations and future work
- Only a few cycles contain grip loss, so results change a lot with the split.
- The six temperature columns are almost identical (correlation about 1).
- Possible improvements: lower the decision threshold, add time-based
  features, collect more grip-loss events.

## Use of AI tools
An AI assistant (Claude) was used to explain concepts, suggest code structure
and help fix errors. The code was typed, run and tested by the group, and
each member can explain the modules they worked on.
