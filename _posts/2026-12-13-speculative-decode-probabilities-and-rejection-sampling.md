---
layout: post
title: "Speculative Decode: How Probabilities Are Adjusted and Rejection Sampling"
date: 2026-12-13 17:30:00 -0500
categories: [machine-learning, artificial-intelligence, llm]
tags: [speculative-decoding, rejection-sampling, sampling, inference, greedy-decoding, top-k, llm, machine-learning, artificial-intelligence]
author: Joel Fernandes
description: "How speculative decoding decides whether to keep a draft token: the min(1, p/q) acceptance rule, the random rejection condition, the corrected distribution used after a rejection, why the output exactly matches the target model, and what changes under greedy and top-k decoding."
published: true
---

In [How Speculative Decoding Verifies Multiple Tokens in One Forward Pass](/blog/2026-12-13/how-speculative-decoding-verifies-multiple-tokens.html), a small **draft model** proposes tokens and a large **target model** checks them all in one forward pass. That post stated the acceptance rule, min(1, target probability / draft probability), in one line. This post explains that rule: what the ratio means, when a draft token is rejected, what happens after a rejection, and why the result follows exactly the distribution the target model would have produced on its own.

## Contents

- [Notation](#notation)
- [The acceptance rule and the rejection condition](#the-acceptance-rule-and-the-rejection-condition)
- [Why divide p by q](#why-divide-p-by-q)
- [What happens after a rejection](#what-happens-after-a-rejection)
- [A worked example with three tokens](#a-worked-example-with-three-tokens)
- [Why the output exactly matches the target](#why-the-output-exactly-matches-the-target)
- [Why repeated proposals do not skew the result](#why-repeated-proposals-do-not-skew-the-result)
- [Greedy decoding as a special case](#greedy-decoding-as-a-special-case)
- [Top-k: a middle ground](#top-k-a-middle-ground)

## Notation

At one position in the text, both models produce a probability distribution over the vocabulary, the set of all tokens the model can output.

- **q(x)** is the draft model's probability for token x. The draft model samples its proposed token from q.
- **p(x)** is the target model's probability for token x at the same position, computed in the verification pass.

Running example: the context is "The capital of" and the draft model proposes "France" with q(France) = 0.8. The target model gives p(France) = 0.6.

## The acceptance rule and the rejection condition

The draft token x is kept with probability:

> min(1, p(x) / q(x))

The `min(1, ...)` only caps the value. When p(x) is larger than q(x), the ratio is above 1, and a probability cannot exceed 1.

The decision is random. For each draft token we draw a number **u** uniformly between 0 and 1, then:

- if u < p(x) / q(x), **accept** x;
- otherwise, **reject** x.

So the rejection condition is **u ≥ p(x) / q(x)**. Two cases follow from it:

- **p(x) ≥ q(x):** the target likes the token at least as much as the draft did. The ratio is at least 1, every u is below it, and the token is never rejected.
- **p(x) < q(x):** the draft was more confident than the target. The token is rejected with probability 1 − p(x) / q(x).

For "France", p / q = 0.6 / 0.8 = 0.75. France is kept 75% of the time and rejected 25% of the time.

Drawing proposals from one distribution and using a random accept test to shape the output toward another distribution is a form of **rejection sampling**. Here proposals come from the draft model's q, and the output should follow the target model's p. The replacement step described below completes the method.

## Why divide p by q

The goal is for each token to come out exactly as often as the target model would produce it.

The draft model proposes France 80% of the time. The target model would produce France only 60% of the time, so France is over-proposed. Keeping three quarters of the draft's France proposals gives 0.8 × 0.75 = 0.6, which is exactly the target's 60%. The ratio p / q is the fraction of proposals that must be kept to bring a token's frequency down from q to p.

For a token the draft model under-proposes, the ratio is above 1 and every proposal is kept. That still leaves the token short of its target frequency, which the next step makes up.

## What happens after a rejection

When a draft token is rejected, the target model does not just give up on that position. It samples a replacement from a **residual distribution**:

1. For every token x in the vocabulary, compute max(0, p(x) − q(x)). This is how much more probability the target gives the token than the draft does, with negative values set to zero.
2. Divide each value by their sum, so the values add up to 1.
3. Sample the replacement from the result.

Any over-proposed token, where q(x) > p(x), gets 0 in the residual. The replacement can only be a token the draft model under-proposed. The replacement ends this verification pass: draft tokens after the rejected one are discarded, because they were proposed for a context that no longer holds.

If every draft token is accepted, the target also samples one extra token from its distribution at the position after the last draft token. This is the **bonus token** described in the earlier post.

<img src="/images/specdec-rejection/1-flow.svg" style="width:100%;height:auto" alt="Flow for one draft token x. The draft model samples x from q. Compute r = min(1, p(x)/q(x)) and draw u uniformly from 0 to 1. If u < r, accept x and move to the next draft token. Otherwise reject x, sample a replacement from max(0, p − q) normalized, and discard every later draft token. A note under accept says that if all drafts are accepted, a bonus token is sampled.">

## A worked example with three tokens

Take a vocabulary of three tokens:

| Token | Draft q | Target p | Kept directly: q × min(1, p/q) | Residual: max(0, p − q) |
|---|---|---|---|---|
| France | 0.8 | 0.6 | 0.8 × 0.75 = 0.6 | 0 |
| Germany | 0.1 | 0.3 | 0.1 × 1 = 0.1 | 0.2 |
| Spain | 0.1 | 0.1 | 0.1 × 1 = 0.1 | 0 |

- **Rejections:** only France is ever rejected. That happens 0.8 × 0.25 = 0.2 of the time.
- **Replacement:** the residual values are (0, 0.2, 0). They already sum to 0.2, and normalizing gives (0, 1, 0), so every replacement is Germany.
- **Final output:** France 0.6, Germany 0.1 + 0.2 = 0.3, Spain 0.1.

That is exactly the target's (0.6, 0.3, 0.1). The 0.2 of probability removed from France by rejections is exactly the 0.2 that Germany was missing.

<img src="/images/specdec-rejection/2-mass.svg" style="width:100%;height:auto" alt="For France, Germany and Spain, bars compare the draft probability q, the target probability p and the final output. France's draft bar of 0.8 splits into 0.6 kept and 0.2 rejected. The rejected 0.2 moves to Germany as replacements, so Germany's output is 0.1 kept plus 0.2 replaced, 0.3. Spain keeps 0.1. The final bars equal the target bars: 0.6, 0.3, 0.1.">

## Why the output exactly matches the target

The worked example generalizes. A token x can be produced at a position in two ways: proposed and accepted, or produced as a replacement after some rejection.

First, how often does a rejection happen? Each token x is proposed with probability q(x) and rejected with probability 1 − min(1, p(x)/q(x)), so:

> P(reject) = Σ q(x) × (1 − min(1, p(x)/q(x))) = Σ max(0, q(x) − p(x))

Both p and q sum to 1, so the total amount by which q exceeds p equals the total amount by which p exceeds q. That gives P(reject) = Σ max(0, p(x) − q(x)), which is the same sum used to normalize the residual. Call it Z.

Now the two cases.

**Over-proposed token, q(x) > p(x):**

- proposed and accepted: q(x) × p(x)/q(x) = p(x);
- replacement: its residual value is 0, so this path contributes 0.

Total: **p(x)**.

**Under-proposed token, q(x) ≤ p(x):**

- proposed and accepted: q(x) × 1 = q(x);
- replacement: P(reject) × (p(x) − q(x)) / Z = Z × (p(x) − q(x)) / Z = p(x) − q(x).

Total: q(x) + p(x) − q(x) = **p(x)**.

Every token comes out with exactly the target's probability, whatever the draft model's q is. A poor draft model makes rejections more frequent, which lowers the speedup, but it never changes the distribution of what is generated. [Leviathan et al.](https://arxiv.org/abs/2211.17192) and [Chen et al.](https://arxiv.org/abs/2302.01318) (whose notation swaps p and q) give this proof in full.

## Why repeated proposals do not skew the result

Suppose the draft model keeps proposing a token it is overconfident about. Repeated proposals might seem to push that token's frequency above p.

The proposal frequency is already accounted for. France is proposed 0.8 of the time and each proposal is kept with probability 0.75, so France is produced through acceptance 0.8 × 0.75 = 0.6 of the time, exactly its target probability. That is the cancellation from [Why divide p by q](#why-divide-p-by-q): the more often the draft proposes a token beyond its target probability, the smaller the fraction of those proposals that is kept.

What would cause a skew is retrying. Suppose that after a rejection the draft model proposed again at the same position, and the loop repeated the min(1, p/q) test until something was accepted, with no residual step. Each token would then come out in proportion to q(x) × min(1, p(x)/q(x)) = min(p(x), q(x)). In the three-token example that is (0.6, 0.1, 0.1) divided by their sum of 0.8, or (0.75, 0.125, 0.125). France would come out 75% of the time instead of 60%, Germany 12.5% instead of 30%, and Spain 12.5% instead of 10%.

Speculative sampling avoids this with one proposal per position and a single draw from the residual on rejection. The residual is 0 for over-proposed tokens, so France cannot come back as its own replacement, and it supplies exactly the probability that under-proposed tokens are missing.

Across many positions there is no accumulation either. Each position is checked against the target's distribution given the tokens kept before it, and the argument holds at each position, so the whole sequence follows the target.

Textbook rejection sampling handles the retry problem differently. It accepts with probability p / (M × q), where the constant M is large enough that the ratio never exceeds 1, and repeats until a proposal is accepted. Speculative sampling uses M = 1, caps the ratio with min(1, ...), and makes up the missing probability with one draw from the residual, which keeps the cost of each position fixed.

## Greedy decoding as a special case

**Greedy decoding** always picks the most likely token instead of sampling. For the target model, that means p is 1 for its top token and 0 for every other token. The same rule then becomes:

- **The draft token is the target's top token:** p = 1, so p / q = 1/q, which is at least 1. It is always accepted.
- **The draft token is any other token:** p = 0, so p / q = 0. It is always rejected, and the residual is nonzero only at the target's top token, so the replacement is the target's top token.

The accept test no longer needs u, and the output no longer depends on q, though the acceptance rate still does. The output is identical, token for token, to running the target model alone with greedy decoding.

Greedy decoding makes acceptance all-or-nothing at each position, which can help or hurt:

- **Top picks match.** With p(France) = 0.6 and q(France) = 0.8, sampling accepts France 75% of the time. If France is both models' top token, greedy decoding accepts it every time.
- **Top picks differ.** If the target gives France 0.45 and Germany 0.50, sampling accepts France with probability 0.45 / 0.8 ≈ 56%. Greedy decoding rejects France every time, because Germany is the target's top token.

Which effect dominates depends on how often the draft model's top token matches the target's. That is a property of the two models and the text, not of greedy decoding itself.

With a greedy target, a greedy draft model is accepted exactly when its top token matches the target's. A draft model that samples is accepted with probability q(target's top token). Neither is always higher: if the draft model gives 0.6 to its own top token and 0.4 to the target's top token, greedy drafting is accepted 0% of the time and sampled drafting 40%.

## Top-k: a middle ground

**Top-k sampling** keeps only the k most likely tokens, sets every other token to 0, and divides the k survivors by their sum so they add up to 1. Call the result p_k. The acceptance rule works on p_k exactly as it does on p:

> accept with probability min(1, p_k(x) / q(x)), and on rejection sample from max(0, p_k − q), normalized

The exactness proof above holds with p_k in place of p, so the output matches top-k sampling from the target exactly. q must be the distribution the draft model actually sampled from, whether or not it used top-k itself.

k = 1 is greedy decoding and k = vocabulary size is full sampling. For values in between, a draft token outside the top k is always rejected, and a token inside is accepted with probability min(1, p_k(x) / q(x)). Provided the dropped tokens had nonzero probability, dividing by the sum of the survivors raises each survivor's probability and so its acceptance ratio.

Take the near tie from the greedy section: the target gives France 0.45, Germany 0.50 and Spain 0.05, and the draft proposes France with q = 0.8.

| Target decoding | Target probability of France | France accepted |
|---|---|---|
| Greedy (k = 1) | 0 | 0% |
| Top-2 | 0.45 / (0.45 + 0.50) ≈ 0.47 | 0.47 / 0.8 ≈ 59% |
| Full sampling | 0.45 | 0.45 / 0.8 ≈ 56% |

<img src="/images/specdec-rejection/3-topk.svg" style="width:100%;height:auto" alt="Three target distributions over France, Germany and Spain for the same near tie. Greedy puts all probability on Germany, so France is accepted 0% of the time. Top-2 keeps France and Germany and renormalizes them to 0.47 and 0.53, so France is accepted about 59% of the time. Full sampling keeps 0.45, 0.50 and 0.05, so France is accepted about 56% of the time. The draft probability of France is 0.8 in all three.">

Some methods accept a draft token whenever the target's probability for it is above a threshold, such as the typical acceptance scheme in [Medusa](https://arxiv.org/abs/2401.10774). Those methods change the output distribution in exchange for higher acceptance. The p / q rule, including its greedy and top-k forms, keeps the output exactly equal to what the target model would generate with the same decoding settings.
