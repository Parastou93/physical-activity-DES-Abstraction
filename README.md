# LPV-Based Physical Activity Simulation and DES Abstraction

This code simulates weekday physical activity using a linear parameter-varying (LPV) model and constructs a probabilistic discrete-event system (DES) describing progress toward a cumulative step goal.

It estimates the probability of achieving the goal across morning, afternoon, and evening under randomly scheduled “move more” messages.

<p align="center">
  <img src="lpv-des-framework.png" width="900" alt="LPV-Based Physical Activity Simulation and DES Abstraction">
</p>

<p align="center">
  <em>Figure 1. Conceptual overview of stochastic LPV-based physical activity simulation, constrained messaging, and probabilistic DES abstraction.</em>
</p>

## Overview

The script:

1. Loads model parameters and residual statistics from Excel.
2. Simulates activity at 15-minute intervals.
3. Schedules messages subject to daily and per-block limits.
4. Labels each completed time block according to goal achievement.
5. Builds pools of simulated histories.
6. Estimates transition probabilities between abstract states.
7. Exports simulation details and transition probabilities to Excel.

The code uses an existing model. It does not train the model or optimize message scheduling.
