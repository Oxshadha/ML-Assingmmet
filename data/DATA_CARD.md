---
language: [si]
license: cc-by-sa-4.0
pretty_name: SAID-HAT plus (analysis columns for Sinhala AI-text detection)
size_categories: [1K<n<10K]
task_categories: [text-classification]
tags: [ai-generated-text-detection, sinhala, machine-generated-text, explainability]
source_datasets: [said-sinhala-ai-dataset/said-hat]
configs:
- config_name: default
  data_files:
  - {split: train,      path: data/train.parquet}
  - {split: validation, path: data/validation.parquet}
  - {split: test,       path: data/test.parquet}
---

# SAID-HAT plus

**SAID-HAT plus** is [SAID-HAT](https://huggingface.co/datasets/said-sinhala-ai-dataset/said-hat) (8,994 Sinhala texts, human-written or AI-generated) with the columns produced by a classical machine-learning study of Sinhala AI-text detection added to every row. The original texts, labels and official splits are unchanged.

The added columns let others reproduce or extend the study without rerunning it:
* the exact model input;
* hand-crafted style features that were hypothesis-tested;
* how close each AI text is to its human original;
* the cross-validation folds;
* the final detector's predictions on the test split.

Code, notebooks and the detector app: https://github.com/Oxshadha/ML-Assingmmet

```python
from datasets import load_dataset
ds = load_dataset("Oshadhals/said-hat-plus")          # train / validation / test, as in SAID-HAT
```

## What is in it

| Split | Texts | Human | AI |
|---|---|---|---|
| train | 6,294 | 3,147 | 3,147 |
| validation | 1,350 | 675 | 675 |
| test | 1,350 | 675 | 675 |

Three domains (news, social media, Wikipedia), three generators (GPT-4o, Gemini 2.5 Pro, DeepSeek-V3), and two generation modes:
* `mode_a`: written from the title (news and Wikipedia only);
* `mode_b`: paraphrase of the paired human text.

Every human text has an AI twin on the same source (`group`).

### Columns

**From SAID-HAT, unchanged:** `text_id`, `text`, `label` (0 = human, 1 = AI), `domain`, `generator`, `generation_mode`, `source_id`, `group`, `prompt_id`, `input_tokens`, `output_tokens`, `word_count`, `split`.

**Added by this study:**

| Column | Type | Meaning |
|---|---|---|
| `text_clean` | string | The exact detector input: copy/paste artefacts (URLs, mentions, emoji, bylines) and invisible joiners (ZWJ/ZWNJ) removed, first 500 words kept. Chosen by controlled experiments (notebook 03). |
| `word_count_clean` | int | Words in `text_clean` |
| `style_burstiness` | float | Coefficient of variation of sentence length; 0 when there are fewer than 3 sentences (AI writes more uniform sentences) |
| `style_mean_sentence_words` | float | Mean words per sentence |
| `style_n_sentences` | int | Sentences, split on `. ? !` and line breaks (1 for social media, which has no punctuation) |
| `style_nonstandard_spelling` | float | Share of non-standard forms among five spelling pairs: සඳහා/සදහා, කළ/කල, තුළ/තුල, වූ/වු, ලදී/ලදි; 0 when none of these words occurs |
| `style_mattr` | float | Moving-average type-token ratio over 50-word windows (length-independent vocabulary richness) |
| `style_log_words` | float | log(1 + words) |
| `style_digit_ratio`, `style_latin_ratio`, `style_punct_ratio` | float | Share of digits, Latin letters, and punctuation or symbol characters among all characters |
| `twin_word_jaccard` | float | AI texts only: Jaccard overlap of word sets with the paired human text |
| `near_copy` | bool | AI texts only: `twin_word_jaccard ≥ 0.8` (an AI text that practically repeats the human text) |
| `cv_fold` | int | Development texts (train + validation): fold 0–4 of the source-grouped 5-fold split (seed 200) used to calibrate the final model; −1 for test |
| `p_ai_final` | float | Test texts only: calibrated probability of AI from the final detector |
| `pred_final` | int | Test texts only: the detector's decision at 0.5 (accuracy {{TEST_ACCURACY}}) |

## Facts about the data that matter for detection

These come from the notebooks of the study and are visible in the added columns.

* **Spelling.** Humans use non-standard spellings far more often. The mean `style_nonstandard_spelling` is 0.071 / 0.123 / 0.248 for human news / social media / Wikipedia, against 0.018 / 0.013 / 0.042 for AI (paired Wilcoxon p ≈ 0 in every domain).
* **Formal style.** AI text over-uses formal connectives (මෙම, ඇත, සහ, පිළිබඳව), and its sentence lengths are more uniform (lower `style_burstiness`).
* **Length.** Median words: news 107 human vs 92 AI; Wikipedia 265 vs 198; social media 25 vs 25.
* **Paraphrase closeness.** Median `twin_word_jaccard` is 0.32 for paraphrases and 0.07 for texts written from a title. **97 AI texts are near-copies**, all from DeepSeek-V3. No text-only detector can separate a near-copy from its original.
* **Punctuation in social media.** The SAID-HAT authors removed all punctuation from social-media texts in both classes, to avoid a trivial shortcut. Sentence and punctuation features carry no signal there.
* **Pairs.** A human text and its AI twin share a `group`. Any cross-validation must keep groups together (as `cv_fold` does), otherwise shared content leaks between training and evaluation.

## How it was made

1. SAID-HAT was downloaded unchanged from Hugging Face.
2. `text_clean` and the style features were computed with the project code (`src/text.py`, `src/style.py`).
3. `cv_fold` comes from `StratifiedGroupKFold(5, shuffle=True, random_state=200)` on the development texts, grouped by domain and source id.
4. The final detector was trained on the development texts only. It is a soft vote of a character NB-SVM, a word NB-SVM and a tuned LightGBM, with Platt-scaled probabilities. It scored the test split once.

Rebuild it with `python -m src.publish_dataset` from the GitHub repository.

## Intended use

* Research and teaching on AI-generated text detection for Sinhala and other low-resource languages.
* Comparing new detectors with the reported one on the same test split, using `p_ai_final` / `pred_final`.
* Studying which style differences separate human and AI Sinhala, using the style columns.

**Not for** judging individual people. The detector's errors are systematic:
* careful, formal human writing can look like AI;
* AI paraphrases that copy the original can pass;
* changing a few spellings can flip a decision.

Its predictions must never be the only basis for accusing someone of using AI.

## Limitations

* Three domains and three generators. Other domains, newer models or prompts asking for informal style may behave differently. In the study, a domain never seen in training could fall to chance level.
* The test predictions come from one model. They show its errors, not the ground truth about difficulty.
* The SAID-HAT limitations apply: length differences, fewer numbers in title-based AI text, and more Latin script in human Wikipedia.

## Licence and attribution

**CC BY-SA 4.0**, the same as SAID-HAT (share-alike). Please attribute:
* SAID-HAT (said-sinhala-ai-dataset/said-hat), and its sources:
  * NSINA news (Hettiarachchi et al., 2024);
  * Facebook Decade Corpora (Wijeratne & de Silva, 2020);
  * Sinhala Wikipedia via Wikipedia Monthly (Kamali & Omneity Labs).

AI-generated texts were produced by Gemini 2.5 Pro, DeepSeek-V3 and GPT-4o. Redistribution of those outputs is subject to the providers' terms, as stated by SAID-HAT.

```bibtex
@inproceedings{nsina2024,
  author    = {Hettiarachchi, Hansi and Premasiri, Damith and Uyangodage, Lasitha and Ranasinghe, Tharindu},
  title     = {{NSINA: A News Corpus for Sinhala}},
  booktitle = {LREC-COLING 2024},
  year      = {2024}
}
@misc{facebookdecadecorpora2020,
  author    = {Wijeratne, Yudhanjaya and de Silva, Nisansa},
  title     = {Sinhala Language Corpora and Stopwords from a Decade of Sri Lankan Facebook},
  year      = {2020},
  publisher = {LIRNEasia}
}
```

The SAID paper citation is still marked "to be announced" by the SAID-HAT authors. Cite their dataset page until it is published.
