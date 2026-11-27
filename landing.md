---
title: "AI from First Principles"
description: Math, theory and code for AI, from first principles.
site:
  hide_toc: true                        # no left sidebar on the landing page
  hide_outline: true                    # no right-hand "contents" outline
  hide_title_block: true                # the hero below replaces the title block
  hide_footer_links: true               # no previous/next links at the bottom
  hide_authors: true
---

:::::{div}
:class: text-center

# AI from First Principles

**Math, theory and code for AI, from first principles.**

Each chapter combines theory, equations, diagrams and runnable code, so you can see why a model works, not only how to use it.

{button}`Start Reading <index.md>` {button}`Code <https://github.com/mrunalnshah/ai-from-first-principles/tree/master/libcode>`
:::::

:::::{div}
:class: text-center

## From a scatter plot to a neural network
:::::

<!-- The canvas is generated from six chapter diagrams (light and dark versions). -->
:::::{div}
:class: col-page

```{image} _static/landing/canvas-light.svg
:alt: Six hand-drawn diagrams from the book, connected by arrows. A scatter plot of house prices, a line fitted through it, gradient descent on a cost curve, a curved decision boundary, a well-fitted curve between underfitting and overfitting, and a small neural network.
:width: 100%
:class: dark:hidden
```

```{image} _static/landing/canvas-dark.svg
:alt: Six hand-drawn diagrams from the book, connected by arrows. A scatter plot of house prices, a line fitted through it, gradient descent on a cost curve, a curved decision boundary, a well-fitted curve between underfitting and overfitting, and a small neural network.
:width: 100%
:class: hidden dark:block
```
:::::

::::{grid} 1 2 3 3

:::{card} 1 · Start with data
:link: part_2_machine-learning/chapter_3_linear-regression/index.md
House sizes and prices: the points every model begins with.
:::

:::{card} 2 · Fit a line
:link: part_2_machine-learning/chapter_3_linear-regression/index.md
Linear regression finds the line that best explains the points.
:::

:::{card} 3 · Roll downhill
:link: part_2_machine-learning/chapter_3_linear-regression/index.md
Gradient descent lowers the cost, one small step at a time.
:::

:::{card} 4 · Draw a boundary
:link: part_2_machine-learning/chapter_5_logistic-regression/index.md
Logistic regression separates classes, even with curved boundaries.
:::

:::{card} 5 · Fit it well
:link: part_2_machine-learning/chapter_6_fit-the-data-well/index.md
Regularization steers between underfitting and overfitting.
:::

:::{card} 6 · Stack neurons
:link: part_2_machine-learning/chapter_7_neural-networks/index.md
Layers of simple units become a neural network.
:::

::::

## What's inside

::::{grid} 1 1 2 2

:::{card} Part 1 · What is Intelligence?
:link: part_1_intro-to-intelligence/index.md
What intelligence is, and how machines learn.

*Coming soon*
:::

:::{card} Part 2 · Machine Learning
:link: part_2_machine-learning/index.md
Linear, polynomial and logistic regression, fitting data well, and neural networks, built from scratch.
:::

::::
