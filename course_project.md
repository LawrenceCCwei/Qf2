# Course Project
Data: use the data downloaded previously, including NQ, GC. CL data.
Reference: see the materials in the materials folder

## Requirements
use the strategies in the reference 151 trading strategy. There is a strategy called future trend following, it is the base of our strategy.
We want to improve the strategy using machine learning.
Two models:
* nonlinear ensemble model
* MLP

## Overview
This is a classic strategy revision. I want to improve the simple strategy via machine learning. we will compare three differnet trading versions.
1. simple trend following
2. MLP improved
3. nonlinear ensemble improved
then we compare the efficiency and pnl we have seperately.
## Comments
I would like to have it measure risk. MLP　can be used to scale position, whether we want to leverage the position or cut down the position.
When doing machine learning, make sure you're training with sufficient data, I am talking about +5years or above daily OHCL data for a single future.
If you have additional thoughts on how I can utilize ml, plz make sure you put it in the new versions of the markdown

## instructions
Review the materials
Make an outline/plan for revising the report
Implement the plan
