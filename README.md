# Rules of Machine Learning: 43 Rules at a Glance

A condensed, paraphrased cheat sheet of Martin Zinkevich's *Best Practices for ML Engineering* (Google for Developers). The summaries here are in my own words, so read the original guide for full explanations, examples and caveats.

Source: https://developers.google.com/machine-learning/guides/rules-of-ml
Original content licensed under CC BY 4.0.

**Core philosophy:** do machine learning like the great engineer you are, not like the ML expert you aren't. Most gains come from good features and solid infrastructure, not exotic algorithms.

The recommended loop:

1. Make the pipeline solid end to end.
2. Pick a reasonable objective.
3. Add common-sense features simply.
4. Keep the pipeline solid as you go.

## Table of Contents

- [Before Machine Learning (Rules 1-3)](#before-machine-learning)
- [Phase I: Your First Pipeline (Rules 4-15)](#ml-phase-i-your-first-pipeline)
  - [Infrastructure (4-7)](#infrastructure)
  - [Monitoring (8-11)](#monitoring)
  - [Your First Objective (12-15)](#your-first-objective)
- [Phase II: Feature Engineering (Rules 16-37)](#ml-phase-ii-feature-engineering)
  - [Features and Iteration (16-22)](#features-and-iteration)
  - [Human Analysis of the System (23-28)](#human-analysis-of-the-system)
  - [Training-Serving Skew (29-37)](#training-serving-skew)
- [Phase III: Slowed Growth and Complex Models (Rules 38-43)](#ml-phase-iii-slowed-growth-optimization-refinement-and-complex-models)
- [Quick Reference Index](#quick-reference-index)

## Key Terms

| Term | Meaning |
| --- | --- |
| Instance | The thing you want to predict something about |
| Label | The answer: produced by the model or supplied in training data |
| Feature | A property of an instance used for prediction |
| Feature column | A set of related features (e.g. all countries) |
| Example | An instance with its features, plus a label |
| Model | A statistical representation of the prediction task |
| Metric | Any number you care about; may not be optimized directly |
| Objective | The metric your algorithm actively optimizes |
| Pipeline | All infrastructure around the algorithm: data collection, training, export |

---

## Before Machine Learning

### Rule 1: Don't be afraid to launch a product without machine learning
ML needs data. A simple heuristic (install counts, recency, blocklists, even human curation) can get you a big share of the benefit. Don't use ML until you have data and a real need.

### Rule 2: First, design and implement metrics
Instrument and track as much as you can in the current system before building the ML one. It buys you historical data, builds trust, and shows which metrics actually move. An experiment framework that buckets users is essential.

### Rule 3: Choose machine learning over a complex heuristic
A simple heuristic is a fine way to ship. A complicated one becomes unmaintainable. Once you have data and a clear goal, a learned model is easier to update and maintain.

---

## ML Phase I: Your First Pipeline

Focus on infrastructure. You cannot reason about fancy ML if you don't trust the pipeline.

### Infrastructure

### Rule 4: Keep the first model simple and get the infrastructure right
The first model gives the biggest boost, so it needn't be sophisticated. You'll hit more infrastructure problems than expected: getting examples to the learner, defining "good" and "bad", and integrating the model into the app. Simple features make it easier to verify each of these.

### Rule 5: Test the infrastructure independently from the machine learning
Encapsulate the learning part so everything around it is testable. Verify that data reaches the algorithm correctly and that a model scores identically in training and serving.

### Rule 6: Be careful about dropped data when copying pipelines
A copied pipeline may silently discard data you need (older items, unseen items, examples without a source indicator). Check what the old pipeline drops before reusing it.

### Rule 7: Turn heuristics into features, or handle them externally
Existing rules hold valuable intuition. Reuse them by preprocessing with them, turning their output into a feature, feeding in their raw inputs, or adjusting the label. Watch the added complexity.

### Monitoring

Practice good alerting hygiene: actionable alerts and a dashboard.

### Rule 8: Know the freshness requirements of your system
Find out how much quality drops when the model is a day, a week, or a quarter stale. That tells you how closely to watch it and how often to retrain.

### Rule 9: Detect problems before exporting models
Run sanity checks (e.g. AUC on held-out data) right before export. Problems caught before export are an email; problems in a live model can be a page.

### Rule 10: Watch for silent failures
ML systems adapt to broken inputs (stale tables, feature coverage dropping) and degrade quietly. Track data statistics and inspect data by hand periodically.

### Rule 11: Give feature columns owners and documentation
Know who owns each feature column and keep written descriptions of its origin and purpose, so knowledge survives staff changes.

### Your First Objective

An objective is the single number your algorithm optimizes; metrics are everything you measure.

### Rule 12: Don't overthink which objective you choose to directly optimize
Early on, most metrics rise together, so just pick something sensible. Revisit it if you improve the optimized metric yet decide not to launch.

### Rule 13: Choose a simple, observable and attributable metric for your first objective
Model directly observable user behavior tied to a system action (click, download, share, rating, spam flag). Avoid modeling indirect or fuzzy outcomes (happiness, retention, well-being) at first; use them as launch metrics instead. A simple "policy layer" can sit on top.

### Rule 14: Starting with an interpretable model makes debugging easier
Linear, logistic and Poisson regression give predictions that read as probabilities or expected values and are often calibrated on data subsets, so discrepancies are easy to spot. Remember the final decision matters more than likelihood.

### Rule 15: Separate spam filtering and quality ranking in a policy layer
Quality ranking assumes good-faith content; spam filtering is adversarial and changes constantly. Keep them separate, and remove spam from the quality model's training data.

---

## ML Phase II: Feature Engineering

Once you have a working end-to-end system with tests, pull in many features and combine them intuitively. All metrics should still be rising, and there will be many launches.

### Features and Iteration

### Rule 16: Plan to launch and iterate
You will keep launching models. Make it easy to add, remove and recombine features, spin up fresh pipeline copies, and run several in parallel. Don't agonize over what missed this release.

### Rule 17: Start with directly observed and reported features as opposed to learned features
Features from external systems (clustering, embeddings) carry their own objectives and can drift; factored and deep models are non-convex and hard to compare run to run. Establish a baseline without them first.

### Rule 18: Explore with features of content that generalize across contexts
Signals from other surfaces (watches, plus-ones, ratings, co-watches) let you score new content that has no history in your context. Establish whether people like the content before personalizing.

### Rule 19: Use very specific features when you can
With lots of data, millions of narrow features beat a handful of complex ones. Features that each cover little data are fine if total coverage is high; regularization prunes the rest.

### Rule 20: Combine and modify existing features in human-understandable ways
Use discretization (bucketing continuous values) and crosses (combining columns). Crosses of many columns need huge data and can overfit. For text, consider dot products or intersections.

### Rule 21: Feature weights you can learn are roughly proportional to the amount of data you have
Scale model complexity to data: about a thousand examples supports a dozen or so engineered features; millions allow intersections with regularization; billions allow crosses with tokens.

### Rule 22: Clean up features you are no longer using
Unused features are technical debt. Drop them, but remember to weigh coverage; a rare feature can still be powerful if it's highly predictive.

### Human Analysis of the System

### Rule 23: You are not a typical end user
You're too close to the code and your time is expensive. Use crowdsourced raters, live experiments, personas and usability testing instead of relying on team opinions.

### Rule 24: Measure the delta between models
Before any live test, compare the new model's outputs to production (e.g. symmetric difference of rankings). Tiny delta means little change; large delta deserves inspection. Confirm a model compared with itself shows no difference.

### Rule 25: When choosing models, utilitarian performance trumps predictive power
What you do with the prediction (the final ranking, the filter's precision) matters more than loss on the prediction itself. If a loss improvement hurts system quality, look for another feature or revisit the objective.

### Rule 26: Look for patterns in the measured errors, and create new features
Mistakes the model knows it made are the ones a new feature can fix. Look for trends outside your feature set and add broad families of features rather than guessing exact thresholds.

### Rule 27: Try to quantify observed undesirable behavior
Turn team gripes into numbers (e.g. have raters label an unwanted category). Once measurable, they can become metrics, features or objectives: measure first, optimize second.

### Rule 28: Be aware that identical short-term behavior does not imply identical long-term behavior
A model that matches the current one today may never learn about new items tomorrow (e.g. one that relies solely on per-query history). Long-term effects are hard to test.

### Training-Serving Skew

Skew is a gap between training and serving performance, caused by differing data handling, data changes over time, or feedback loops. Monitor it explicitly.

### Rule 29: Save the features used at serving time and log them for training
Logging serving-time features, even for a sample, guarantees you train like you serve and lets you verify consistency. Teams saw quality gains and simpler code from doing this.

### Rule 30: Importance-weight sampled data, don't arbitrarily drop it
Don't just ignore some files when you have too much data. Sample and weight (a 30% sample gets weight 10/3), which also preserves calibration.

### Rule 31: If you join data from a table at training and serving time, the table may change
Feature tables updated between training and serving cause skew. Log features at serving time, or snapshot the table frequently if it changes slowly.

### Rule 32: Re-use code between your training pipeline and your serving pipeline
Batch training and online serving differ, but you can share a human-readable intermediate object and a common conversion step. Avoid using different languages for each.

### Rule 33: Test on data from after the training period
If you train on data up to a date, evaluate on later data. It should be somewhat worse but not drastically so; AUC is a more stable check than average click or conversion rate.

### Rule 34: In filtering tasks, sacrifice a little short-term performance for very clean data
Filtered-out items never get labels, creating sampling bias. Hold out a small slice (e.g. 1% of traffic) that bypasses the filter to collect clean training data.

### Rule 35: Beware of the inherent skew in ranking problems
Changing the ranker changes the data it will see. Favor what the model already knows: stronger regularization on broad features, positive-only weights, and no document-only features.

### Rule 36: Avoid feedback loops with positional features
Position strongly affects clicks. Train with positional features, then omit or default them at serving, and keep them additive and separate from the rest of the model.

### Rule 37: Measure training/serving skew
Compare performance on training vs. holdout, holdout vs. next-day data, and next-day vs. live data. A gap in that last comparison usually signals an engineering bug.

---

## ML Phase III: Slowed Growth, Optimization Refinement, and Complex Models

Signs you've arrived: monthly gains shrink and metrics start trading off against each other. This part has more blue-sky guidance since each team finds its own path.

### Rule 38: Don't waste time on new features if unaligned objectives have become the issue
When progress stalls because product goals aren't captured by the objective, change the objective or the goals instead of adding more features.

### Rule 39: Launch decisions are a proxy for long-term product goals
Launches depend on many metrics (engagement, DAU, revenue, partner ROI), which themselves proxy for long-term health. Easy decisions are those where everything improves. If a simple heuristic wins on all metrics, ship it over complex ML.

### Rule 40: Keep ensembles simple
Each model should either be a base model taking many features or an ensemble over other models' outputs, never both. Use interpretable, calibrated inputs and enforce monotonicity: a higher base score shouldn't lower the ensemble's score.

### Rule 41: When performance plateaus, look for qualitatively new sources of information
Instead of polishing existing signals, build infrastructure for fundamentally new data: longer user histories, other products' data, knowledge-graph entities, or deep learning. Weigh gains against complexity.

### Rule 42: Don't expect diversity, personalization, or relevance to be as correlated with popularity as you think
Popularity is hard to beat, so diversity or personalization features often get less weight than expected. Post-processing can add them, and long-term metrics will tell you if they're truly valuable.

### Rule 43: Your friends tend to be the same across different products; your interests tend not to be
Models of social closeness transfer well between products, but interest-based personalization often doesn't. Raw data from one product can sometimes help predict behavior in another, and even knowing a user is active on another product can be a signal.

---

## Quick Reference Index

| # | Rule (short form) | Phase |
| --- | --- | --- |
| 1 | Launch without ML if you can | Before ML |
| 2 | Design and implement metrics first | Before ML |
| 3 | Prefer ML over a complex heuristic | Before ML |
| 4 | Simple first model, right infrastructure | I |
| 5 | Test infrastructure independently | I |
| 6 | Watch for dropped data when copying pipelines | I |
| 7 | Turn heuristics into features | I |
| 8 | Know freshness requirements | I |
| 9 | Detect problems before export | I |
| 10 | Watch for silent failures | I |
| 11 | Give feature columns owners and docs | I |
| 12 | Don't overthink the objective | I |
| 13 | Simple, observable, attributable first metric | I |
| 14 | Start with an interpretable model | I |
| 15 | Separate spam filtering from quality ranking | I |
| 16 | Plan to launch and iterate | II |
| 17 | Prefer observed over learned features at first | II |
| 18 | Use features that generalize across contexts | II |
| 19 | Use very specific features | II |
| 20 | Combine features in understandable ways | II |
| 21 | Match feature count to data size | II |
| 22 | Clean up unused features | II |
| 23 | You are not a typical user | II |
| 24 | Measure the delta between models | II |
| 25 | Utilitarian performance beats predictive power | II |
| 26 | Find patterns in errors, add features | II |
| 27 | Quantify undesirable behavior | II |
| 28 | Short-term parity isn't long-term parity | II |
| 29 | Log serving-time features for training | II |
| 30 | Importance-weight sampled data | II |
| 31 | Joined tables can change | II |
| 32 | Reuse code across training and serving | II |
| 33 | Test on later data than you trained on | II |
| 34 | Sacrifice a little for clean filter data | II |
| 35 | Beware inherent skew in ranking | II |
| 36 | Avoid feedback loops with positional features | II |
| 37 | Measure training/serving skew | II |
| 38 | Fix misaligned objectives before adding features | III |
| 39 | Launch decisions proxy long-term goals | III |
| 40 | Keep ensembles simple | III |
| 41 | Seek new information sources at plateau | III |
| 42 | Popularity correlates less than expected with diversity, etc. | III |
| 43 | Friends transfer across products; interests don't | III |

---

*Attribution: based on "Rules of Machine Learning: Best Practices for ML Engineering" by Martin Zinkevich, Google for Developers, licensed under CC BY 4.0. This README is a paraphrased summary, not the original text.*


