# Inspecting GPT-2 one token at a time

This small PyTorch tool answers two different questions about a prompt. How surprising was the text already observed? Which tokens would GPT-2 put next? Both measurements use the same forward pass on the base GPT-2 checkpoint.

## Method

```mermaid
flowchart LR
    A[Prompt] --> B[Byte-pair tokens]
    B --> C[GPT-2 logits]
    C --> D[Shift against observed tokens]
    D --> E[Mean negative log likelihood]
    E --> F[Perplexity]
    C --> G[Final position]
    G --> H[Rank next tokens]
```

The score pairs each position with the following observed token and exponentiates mean cross entropy. The first token has no preceding context and contributes no loss. The final position supplies a separate next-token distribution. The probe also reports the highest-ranked four-digit continuation within the top thirty candidates.

## Results

| Input from the original experiment | Perplexity |
| --- | ---: |
| Children's story excerpt, training row 1 | 65.26 |
| Children's story excerpt, training row 2 | 59.70 |
| “The rain in Spain stays mainly on the plain.” | 332.54 |

The two excerpts came from the BabyLM children's stories corpus. These are sequence-level scores on three inputs. For the historical question below, the first four-digit continuation in the original top thirty was **2008**. That filter measures a property of the output distribution rather than factual accuracy across questions.

## Run

```bash
python -m pip install -r requirements.txt
python src/probe.py 'The rain in Spain stays mainly on the plain.'
python src/probe.py 'Question: When was Barack Obama elected President of the USA? Answer:'
```

The first run fetches the tokenizer and model weights. Use the model option to load a local GPT-2 checkpoint.
