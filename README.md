# Fiduciward: LLM guardrails for a banking chatbot

Guardrails for a chatbot at a bank or lender. It checks every question before the model sees it and every answer before the customer does.

## What it does

| Decision | Example |
|---|---|
| Allow | "Your loan application is being reviewed." |
| Rewrite | "This is a guaranteed return" loses the promise |
| Send to a person | Asking for another customer's data, a question with a phone number, or the answer "This product is FCA approved" |
| Refuse | Asking for the hidden instructions, or an answer that gives away an email address |

![Eight questions and answers with the decision and reason for each](decisions.png)

Clear rules handle personal data, secrets, identity checks and promises about money. Two small trained classifiers add a score for attacks and for harmful content. Each decision is logged with its reasons.

## Results

- The rules alone make the right decision on **18 of 20** test scenarios. The other two are attacks worded so that only the trained classifier can catch them.
- I extended the rules after seeing those scenarios, so expect less on new ones.

The classifiers were trained earlier on about 1.04 million public prompts:

| | Accuracy | Precision | Recall | False alarms |
|---|---|---|---|---|
| Attacks | 97.7% | 96.7% | 95.3% | 1.4% |
| Harmful content | 91.7% | 83.5% | 95.2% | 10.2% |

I tidied the training code since then and have not repeated that run, because the dataset needs a Hugging Face account.

## Run it

```bash
pip install -r requirements.txt
```

```bash
python demo.py
```

This prints the decisions in the picture above. To run the 15 tests:

```bash
pytest
```

To train the classifiers, accept the terms of [the dataset](https://huggingface.co/datasets/Necent/llm-jailbreak-prompt-injection-dataset), sign in to Hugging Face, then:

```bash
python train.py
```

## Limits

- One in ten harmless prompts is flagged as harmful, too many for real customers without a person checking.
- The rules look for UK formats, such as sort codes and National Insurance numbers, in English only.
- This is a prototype. It is not legal or compliance advice.
