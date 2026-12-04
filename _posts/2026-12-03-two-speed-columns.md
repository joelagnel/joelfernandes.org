---
layout: post
title: "Why logistical regression is broken with dependent features"
date: 2026-12-03 19:00:00 -0500
categories: [machine-learning]
author: Joel Fernandes
published: true
---

Why can logistic regression give speed a large coefficient even when speed makes no difference to its predictions? Suppose we’re predicting whether a car crash was fatal. We accidentally give the model two features for speed at impact: x in kilometres per hour and y in miles per hour. There’s only one measurement here. Somebody just converted its units.

Let’s use 1.61 as the conversion factor for this example. If a row says 50 mph, the other column says 80.5 km/h. Logistic regression gives each column a coefficient, or weight, and multiplies the reading by that weight. It adds those contributions to the rest of the score before converting the score into a probability.

<div style="padding:.6em 1em;border-left:3px solid #397674">Speed contribution = W₁ × x + W₂ × y<br>Since x = 1.61 × y, this equals (1.61 × W₁ + W₂) × y.</div>

Now suppose, just for this thought experiment, that speed tells us nothing about whether a crash was fatal. You might expect both speed coefficients to be zero. That works. But look at three ways the model could score that same row:

<img src="/images/two-speed-columns/speed.svg" width="346" style="max-width:100%;height:auto" alt="At 50 mph, the weight pairs (0, 0), (1, −1.61), and (−100, 161) contribute 0, 80.5 minus 80.5, and −8050 plus 8050: all zero.">

The first pair ignores both columns. The second looks as if it gives speed a positive weight in kilometres and a negative weight in miles. The third reverses the signs and makes the weights much larger. Yet all three leave the predicted probability unchanged. And this isn’t a coincidence at 50 mph. Double the speed and both sides of each cancellation double too.

What if speed does help predict fatality? Start with any pair of weights that fits the data. Add one to the weight on kilometres per hour and subtract 1.61 from the weight on miles per hour. The first change adds x points to the score; the second takes away exactly x points. You’ve changed both coefficients without changing a single prediction.

That’s the distinction: the data can tell us whether the prediction changes with speed. They can’t tell us how to split that change between two columns recording the same thing. Infinitely many pairs of coefficients describe the same model on these inputs. That means we have a model for predicting the outcome, but not a unique set of weights. Different weight combinations give the same result, so we can’t tell how important either speed column is on its own. That’s a broken model.

*Speedometer example adapted from [hdkrgr’s answer on Cross Validated](https://stats.stackexchange.com/a/250386), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*
