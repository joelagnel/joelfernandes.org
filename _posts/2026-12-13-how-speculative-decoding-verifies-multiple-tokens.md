---
layout: post
title: "How Speculative Decoding Verifies Multiple Tokens in One Forward Pass"
date: 2026-12-13 10:00:00 -0500
categories: [machine-learning, artificial-intelligence, llm]
tags: [speculative-decoding, inference, transformers, llm, machine-learning, artificial-intelligence]
author: Joel Fernandes
description: "How a target model checks several drafted tokens in one forward pass: residual streams, unembedding, the one-token offset between a position and the token it verifies, and the bonus token."
published: true
---

Speculative decoding is a technique for accelerating large language model (LLM) inference. Instead of asking a large model to generate one token at a time, we use a smaller, faster **draft model** to propose several tokens. The large model, called the **target model**, then verifies all of them in a single forward pass.

How does that verification work? To understand it, we need to look at residual streams, unembedding, and a one-token offset between the position being processed and the token being checked.

Consider the sentence:

> The capital of France is Paris.

For simplicity, assume each word is a single token.

## Contents

- [1. Normal autoregressive decoding](#1-normal-autoregressive-decoding)
- [2. Drafting multiple tokens](#2-drafting-multiple-tokens)
- [3. Why include the previous token?](#3-why-include-the-previous-token)
- [4. The parallel verification forward pass](#4-the-parallel-verification-forward-pass)
- [5. The one-token offset](#5-the-one-token-offset)
- [6. The bonus token](#6-the-bonus-token)
- [7. Why is this faster?](#7-why-is-this-faster)

## 1. Normal autoregressive decoding

A transformer keeps one vector per token position, called that position's **residual stream**. Each layer reads the vector and adds its own update to it. After the last layer, the residual stream of a position holds what the model needs to predict the token that comes *after* it.

To turn that vector into a prediction, we apply a final normalization and then multiply it by the **unembedding matrix**, which has one column per vocabulary entry. The result is one score (a **logit**) per possible token. Softmax turns the logits into a probability distribution, and we sample the next token from it.

For example, the residual stream of "of" might assign a high probability to "France".

Once "France" is sampled, it has to go through another full forward pass before the model can predict "is". This repeats for every generated token, and each pass has to wait for the token sampled by the one before it.

<img src="/images/specdec-verify/1-autoregressive.svg" style="width:100%;height:auto" alt="Three target forward passes side by side. 'of' goes through the transformer, its final residual stream is unembedded and France is sampled. France is the input of the second pass, which produces is, and is is the input of the third pass, which produces Paris. Each pass waits for the previous sample.">

## 2. Drafting multiple tokens

Now suppose the existing context is:

> The capital of

Instead of asking the target model to generate the next three tokens one pass at a time, we ask the draft model to propose them. The draft model still runs autoregressively, but it is small, so each of its passes is cheap.

The draft model proposes:

> France → is → Paris

The target model now has to verify these three tokens. The verification forward pass contains four input tokens:

> of \| France \| is \| Paris

Why is "of" there when it is not a draft token?

## 3. Why include the previous token?

Sampling a token and processing that token through the transformer are two different operations.

Suppose the target model's previous forward pass processed "capital". Its residual stream was unembedded, and "of" was sampled. "of" now exists as text, but it has never been an input to the target transformer.

That matters because of the **KV cache**. In attention, each position compares its query against a key for every position up to and including itself, and mixes their values. Keys and values (hence KV) are computed once per token when that token is processed, and stored so later passes can reuse them. "The" got its entries in an earlier pass, and the pass that processed "capital" wrote entries for "capital". "of" does not yet have a residual stream or KV cache entries, because no target pass has processed it.

So "of" goes into the verification pass alongside the three draft tokens. In speculative decoding this is the normal case: the last token produced by the previous iteration is generated but not yet processed. Section 6 shows where that token comes from.

If "of" had already been processed and its output logits kept, as happens for the last prompt token after the prompt is processed (the **prefill**), we could reuse those logits instead.

<img src="/images/specdec-verify/2-not-yet-processed.svg" style="width:100%;height:auto" alt="The previous target pass takes capital as input. Attention reads the cached keys and values of The, and the pass writes the entries for capital into the KV cache. The output at capital is unembedded and of is sampled. of sits outside the transformer, labelled generated but not yet processed.">

## 4. The parallel verification forward pass

We now process all four tokens through the target transformer at once.

Because the draft tokens are already known, nothing inside this pass has to wait for a sampling step. Every input is available before the pass starts.

**Causal masking** keeps this equivalent to processing the tokens one at a time. Each position can attend only to itself and to earlier positions. "France" cannot influence the residual stream of "of", and "Paris" cannot influence the residual stream of "is". So the residual stream of each position comes out the same as it would have if the tokens had been fed in one per pass.

At the final layer we have four residual stream vectors. Each one is multiplied by the same unembedding matrix. With a hidden dimension of 4,096 and a vocabulary of 128,000 tokens (Llama 3 8B, for example, uses 4,096 and 128,256), the shapes are:

> [4 × 4,096] × [4,096 × 128,000] = [4 × 128,000]

That gives four complete next-token probability distributions, one per input position.

<img src="/images/specdec-verify/3-parallel-pass.svg" style="width:100%;height:auto" alt="Four token columns, of, France, is, Paris, pass through one shared transformer. Causal attention arrows go only from earlier positions to later ones. At the top, the four final residual streams, h1 to h4, form a 4 by 4,096 matrix that is multiplied by one shared 4,096 by 128,000 unembedding matrix, producing four vocabulary distributions drawn as bar charts.">

## 5. The one-token offset

A position's residual stream predicts the *next* token, not itself. So each draft token is checked against the distribution produced one position earlier:

| Residual stream unembedded | Draft token it verifies |
|---|---|
| of | France |
| France | is |
| is | Paris |
| Paris | (no draft token, see section 6) |

For each draft token, we look up its probability in two distributions: the draft model's distribution at that position, which the draft model computed and sampled from while proposing it, and the target model's distribution from this verification pass. The token is accepted with probability:

> min(1, target probability / draft probability)

For example, if the draft model gave "France" an 80% probability and the target model gives it 60%, then 0.60 / 0.80 = 0.75, so "France" is accepted with 75% probability. If the target probability is equal to or higher than the draft probability, the token is always accepted.

Verification proceeds left to right. If a token is rejected, we sample a replacement from a corrected distribution: for every token in the vocabulary, take the target probability minus the draft probability, set negative values to zero, and renormalize so it sums to one. The rejected token and every draft token after it are discarded, along with the KV cache entries this pass wrote for them. The replacement token is then in the same situation "of" was in section 3: generated but not yet processed.

This accept-or-correct rule is what makes the output distribution match the target model's own sampling distribution exactly, as shown by [Leviathan et al.](https://arxiv.org/abs/2211.17192) and [Chen et al.](https://arxiv.org/abs/2302.01318).

<img src="/images/specdec-verify/4-offset.svg" style="width:100%;height:auto" alt="Diagonal arrows go from the output distribution of of to the draft token France, from France to is, and from is to Paris. Beside each arrow the draft and target probabilities are compared: France has draft 80% and target 60%, accepted with 75% probability. is has draft 90% and target 95%, and Paris has draft 70% and target 85%, both accepted with probability 1. The distribution at Paris has no draft token left to check.">

## 6. The bonus token

The output distribution at "Paris" was not needed to verify "Paris". That check used the distribution at "is".

But "Paris" has already passed through the target transformer, and its distribution was already computed in this pass, because every input position is unembedded. If all three draft tokens are accepted, we sample one more token directly from it, perhaps a period.

That is four new tokens (France, is, Paris, and the period) from one target-model forward pass. If a draft token is rejected, the pass still yields the accepted tokens before it plus the replacement, so every target pass produces between one and four tokens.

The bonus token has been sampled but not processed, so it becomes the first input token of the next verification pass, exactly as "of" was in this one.

<img src="/images/specdec-verify/5-bonus.svg" style="width:100%;height:auto" alt="France, is and Paris are highlighted green as accepted. The distribution at Paris is sampled to give a period, highlighted blue as the bonus token. The period then becomes the first input of the next verification pass, followed by the next three draft tokens.">

## 7. Why is this faster?

When the GPU generates for a single sequence, each forward pass is limited by memory bandwidth, not by arithmetic. Every forward pass has to read all of the target model's weights from GPU memory. An 8-billion-parameter model stored in 16-bit precision is 8 × 2 = 16 GB of weights. An H100 SXM GPU, which NVIDIA specifies at 3.35 TB/s of memory bandwidth, needs about 16 / 3,350 seconds, or 4.8 ms, to read them, so the pass cannot finish faster than that, however few calculations it does.

A useful measure here is **arithmetic intensity**: the number of calculations done per byte read from memory. When a pass processes one token, each 2-byte weight is used for one multiply and one add, which is 2 operations per 2 bytes, or 1 operation per byte. This is a matrix-vector multiplication. The same H100 is specified at about 989 trillion dense 16-bit Tensor Core operations per second, which is 989 / 3.35, or roughly 295 operations for every byte it can read. A single-token pass uses a small fraction of that arithmetic.

The verification pass processes four tokens with the same weights. Each weight is read once and used for four tokens, so the arithmetic intensity is about 4 operations per byte. The work becomes a matrix-matrix multiplication with four rows, which uses the GPU's arithmetic units better.

The verification pass does more computation than a single-token pass, but because both are dominated by reading the same weights, it can take much less time than four separate single-token passes.

The actual speedup depends on the draft model's cost, the acceptance rate, the number of sequences served together (the batch size, since a larger batch already shares each weight read across sequences), the context length (the KV cache is also read on every pass and grows with the context), and how efficiently the hardware runs the wider pass.

<img src="/images/specdec-verify/6-timeline.svg" style="width:100%;height:auto" alt="Two timelines. Top: four sequential target passes, each reading the full model weights, producing four tokens. Bottom: three short draft model passes followed by one wider target verification pass that reads the weights once and uses them for four tokens, producing up to four tokens. The bottom timeline ends earlier. Widths are illustrative, not measured.">

Speculative decoding turns sequential generation into partly parallel computation. The draft model guesses ahead, the target model checks every guess in one pass using the one-token offset, and the accept-or-correct rule keeps the output distributed exactly as if the target model had generated every token itself.
