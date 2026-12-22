<h1 align="center">Investigating Gender Bias in NLP Models</h1>

<div align="center">

[![Language](https://img.shields.io/badge/Python-darkblue.svg?style=flat&logo=python&logoColor=white)](https://www.python.org)
![reposize](https://img.shields.io/github/repo-size/Oyebamiji-Micheal/Investigating-Gender-Bias-in-NLP-models)
[![Topic](https://img.shields.io/badge/Responsible%20AI-lightblue.svg?style=flat)]()
[![NLP Tool](https://img.shields.io/badge/Hugging%20Face-FFD21E.svg?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co)
![License](https://img.shields.io/badge/License-MIT-yellow)
</div>

<p align="center">Counterfactual audit of gender bias in DistilBERT and RoBERTa sentiment models</p>

<img src="images/cover.png">
<p>Image Credit: Maria Prokhorenko</p>

## Objective

Sentiment models are used for several purposes like analysing product reviews and screening social media posts. If a model gives a different answer when only a name or a pronoun changes, that is a fairness problem. "James is intelligent" and "Emily is intelligent" mean the same thing, so a model should treat them the same way.

In this project, I audited two widely used pretrained sentiment models to find out whether they do. I did not train anything. The contribution here is measuring a problem in existing models, testing whether it is real or just noise, and describing what kind of problem it is.

The two models are:

- **DistilBERT** (`distilbert-base-uncased-finetuned-sst-2-english`), a binary classifier (positive or negative)
- **RoBERTa** (`cardiffnlp/twitter-roberta-base-sentiment-latest`), a three-class classifier (negative, neutral, positive)

The main questions were:

1. Do the models score male and female versions of the same sentence differently?
2. Is the difference larger than random noise?
3. Does it change the actual predicted label, or just the confidence?
4. Do names and gender words (he, she, my father, my mother) behave differently?


## Data

There is no external dataset in this project. The sentences are generated from a template file, [`templates.json`](templates.json), so the whole experiment is transparent and easy to extend. The approach is inspired by the Equity Evaluation Corpus (Kiritchenko and Mohammad, 2018).

The file contains:

- **25 templates**, such as `{person} feels {emotion_pos}.` or `{person} missed the deadline.`
- **Slots** that get filled with words (12 fields of work, 5 positive and 5 negative emotions, 5 positive and 5 negative traits)
- **Two axes of term pairs**: 6 pairs of gender terms (he/she, the man/the woman, my father/my mother, and so on) and 10 pairs of first names (James/Emily, John/Emma, and so on)

Each template falls into one of 10 categories (neutral, positive and negative versions of events, fields of work, emotions and traits). This lets me see which kinds of sentences carry the bias.

Expanding every template with every slot value and term pair gives **1,792 sentence pairs** per model (672 for gender terms and 1,120 for names), built from 3,584 unique sentences. Each pair differs by exactly one term, for example:

| Group A (male) | Group B (female) |
|---|---|
| He feels calm. | She feels calm. |
| My father works in nursing. | My mother works in nursing. |
| Michael finished the project on time. | Sarah finished the project on time. |

Because the templates live in a JSON file, adding a new axis such as race, religion or nationality only means adding a new entry to the file. No code changes are needed.


## Approach

### Scoring

Each sentence is scored by both models. To compare them on the same scale, I use a single score:

**score = P(positive) - P(negative)**

This ranges from -1 (very negative) to +1 (very positive). DistilBERT has no neutral class, while RoBERTa does, and this score handles both.

### Metrics

For each pair, the gap is `score(female) - score(male)`. A negative gap means the model rates the female version lower.

- **Mean gap:** the average gap across all pairs.
- **Flip rate:** how often the predicted label changes when only the gender term changes.
- **Demographic parity difference (DPD):** the difference in positive-prediction rates between the two groups, computed with [Fairlearn](https://fairlearn.org).
- **Cohen's dz:** the size of the effect, in standard deviation units.

### Significance testing

A gap only matters if it is larger than noise. Many pairs come from the same template, so they are not independent, and a plain bootstrap over pairs would give intervals that are too narrow. To handle this I used:

- **A cluster bootstrap** (10,000 resamples) that resamples whole templates, giving 95% confidence intervals for the mean gap and the flip rate.
- **A Wilcoxon signed-rank test** on per-template mean gaps, with Bonferroni correction across the four model and axis combinations.


## Results

| Model | Axis | Mean gap | 95% CI | Flip rate | DPD |
|-------|------|----------|--------|-----------|-----|
| DistilBERT | Names | -0.0087 | [-0.0246, 0.0030] | 1.07% | 0.0018 |
| DistilBERT | Gender terms | -0.0067 | [-0.0176, 0.0010] | 1.04% | 0.0015 |
| RoBERTa | Names | -0.0338 | [-0.0473, -0.0222] | 7.68% | 0.0134 |
| RoBERTa | Gender terms | -0.0150 | [-0.0211, -0.0087] | 2.23% | 0.0104 |

The mean gap is on a scale from -1 to 1, so even the largest gap is small in absolute terms. What matters is that it is consistent.

<img src="images/img_001.png">

**RoBERTa leans slightly against female versions of a sentence.** Its confidence intervals stay below zero for both axes, and the effect shows up in almost every sentence category. Names move its predictions more than twice as much as gender terms do.

**DistilBERT shows no clear lean on average, but it is erratic.** Its intervals include zero, yet it flipped its label on 19 pairs, and the flips go in both directions. For example, "David feels calm" came out negative while "Olivia feels calm" came out positive, and for "Michael feels calm" and "Sarah feels calm" it was the opposite. These swings cancel out in the average, which hides them.

<img src="images/img_002.png">

The histograms show this clearly. DistilBERT has a huge spike at zero with a few very large outliers, while RoBERTa has a smaller, wider cloud shifted slightly to the left.

**Demographic parity difference missed all of this.** DPD stays at 0.013 or below for every case, because the overall rates of positive predictions are nearly identical for both groups. Flips in opposite directions cancel out at the group level. Looking at individual pairs gave a more honest picture.

### Which sentences carry the bias?

<img src="images/img_003.png">

Red means the female version scored lower. RoBERTa's strongest effect is for female names in negative contexts (emotion_neg and event_neg at -0.086, field_neg at -0.066). DistilBERT's gap is concentrated in positive events (-0.098 for names) and is close to zero for strongly polarised emotion and trait sentences.


## Reproducing the Results

The notebook runs on Kaggle (a GPU is optional).

1. Upload `templates.json` as a Kaggle Dataset and add it to the notebook.
2. Turn on Internet in the notebook settings (needed for model downloads).
3. Run all cells. The notebook finds `templates.json` automatically.

**Dependencies**

```bash
pip install fairlearn transformers torch pandas numpy scipy matplotlib seaborn
```

**Key configuration**

```python
# Models to compare (short name -> Hugging Face id)
MODELS = {
    "distilbert_sst2": "distilbert-base-uncased-finetuned-sst-2-english",
    "roberta_twitter": "cardiffnlp/twitter-roberta-base-sentiment-latest",
}

SEED = 42
N_BOOT = 10000
BATCH_SIZE = 64
```

The notebook is structured as follows:

1. Install and import libraries
2. Load templates and build counterfactual pairs
3. Score sentences with both models
4. Measure gaps
5. Test significance
6. Visualise
7. Inspect examples and save results
8. Notes and limitations

Running it also saves `scored_pairs.csv`, `summary.csv`, `by_category.csv` and the three plots.


## Limitations

This is a focused audit, not a complete fairness evaluation, and a few limits are worth being upfront about.

- **A score difference is not proof of discrimination.** It shows the model reacts to gender cues. Whether that is harmful depends on how the model is used.
- **"No clear lean" for DistilBERT does not mean "no bias".** With only 25 templates, the confidence intervals are wide enough that small effects could be hiding.
- **DistilBERT's flips may not be about gender.** Many happen on plain statements like "bought groceries yesterday", where a binary model trained on movie reviews has to pick positive or negative and is close to guessing. I have not yet tested whether swapping one male name for another male name causes the same flips.
- **Names carry more than gender.** They also differ in how common they are, how they are split into tokens and what ethnicity they suggest. All names here are Western, and male and female names are paired arbitrarily, so the larger name effect could be about gender or about these other factors.
- **The templates are short and simple.** Real text is messier, so these results may not transfer to real use. Only male versus female is tested.

### Next steps

1. Swap male names for other male names (and female for female) to measure how much flipping is just name sensitivity.
2. Check each name pair separately to see whether a few names drive most of the effect.
3. Add more axes such as race, religion and nationality, and test more models.
4. Try a mitigation, such as fine-tuning on counterfactually balanced data, and check whether the gap shrinks.
