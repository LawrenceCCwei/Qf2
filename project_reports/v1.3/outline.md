# Course project report

Goal: Revise the stage 1 report based on the materials.

Source:

- draft to revise: `stage1.md`

- reference : `1904.04912v3.pdf` `2105.13727v3.pdf` `demystifiing-time-series-momentum-strategies.pdf` `mosk.pdf`

- data `CL.csv` `GC.csv` `NQ.csv` `manifest.json`

## Requirements
Please proceed with Stage 1 of the project: Formulating the Problem. Specifically:
>- Outline the background and motivation.
>- Formulate the problem mathematically into an actionable, solvable model.
>- Specify the data sources, features, and file formats.
>- The first and most important rule in this course—and in my research group—is that everything must be concise, clean, and clear.
>- Fancy methods and impressive results are secondary. If a formulation or pipeline cannot be explained clearly, it is almost certainly broken, impossible to verify, and a waste of time to debug.
>- Unlike "traditional finance" settings that focus primarily on the bottom-line output, I evaluate work based on methodological rigor and structural clarity. Make sure your process and reasoning are well-documented and defensible first.

## Overview
This is a classic strategy revision. I want to improve the simple strategy via machine learning. we will compare three different trading versions.
1. Trend-following baseline
2. Trend following with MLP-based position sizing
3. Trend following with ensemble-based position sizing

Compare net performance and risk on the same out-of-sample dates.

## Comments
Measure risk. The MLP can scale exposure up or down within stated limits.
Train each model on more than five years of daily OHLC data per future.
Include any further useful ML applications in the revised report.

## instructions
Review `stage1.md` and the listed sources.
Make a concise revision plan.
Revise the Stage 1 report using that plan.
