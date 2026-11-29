# Reading the next-token distribution in GPT-2

Given a passage, measure how surprising its observed words were to a pretrained language model. Then ask a different question of the same model output. If the passage ended here, what would the model put next? The first question needs a sequence of observed targets. The second needs the distribution at just the last position.

![Token alignment for the actual rain-in-Spain prompt, showing the shifted observed targets and the separate distribution after the period](assets/architecture.svg)

## Aligning logits with the text

![Frozen GPT-2 architecture and the two readouts used by the probe](assets/model-readouts.svg)

The base checkpoint uses 12 causal decoder blocks, 12 attention heads per block and a hidden width of 768. GPT-2 tokenizes the prompt into byte-pair tokens and returns one vocabulary-sized vector of logits at every position. In “The rain in Spain stays mainly on the plain.” the final period is the tenth token. The logits *after* “plain” can score that period. The logits *after* the period predict a continuation whose identity is still unknown.

For a sequence of T tokens, take the negative log probability of each observed token from positions 2 through T given the preceding prefix. Exponentiate the mean of those T − 1 losses to obtain perplexity. A token assigned a very small probability can raise the score appreciably on a short passage. The [PyTorch implementation](src/probe.py) computes this with shifted cross entropy, then separately applies softmax to the last row of logits.

## Three passages and a question

| Input | Perplexity in the original run |
| --- | ---: |
| First selected BabyLM children's-story excerpt (training row 1) | 65.26 |
| Next excerpt (training row 2) | 59.70 |
| “The rain in Spain stays mainly on the plain.” | 332.54 |

Running the packaged probe on the full sentence gives **332.508 over nine targets**. A newline leads its next-token distribution at **14.923%**, followed by the space-prefixed token `' The'` at **13.673%**. The passage score and both probabilities come from the same forward pass.

For the election question in the command below, `' January'` leads at **6.340%**. The first single token whose stripped text is a four-digit year is **2008, ranked 28th**. A filter over the top thirty can therefore recover the expected year even when all five displayed model preferences are months. This probe measures one prompt and one position. It gives no multi-question factual accuracy estimate.

## Interpreting the command output

The program prints perplexity, the five most probable raw decoded tokens and their probabilities, then the first qualifying year and its rank, if present. Quoted output preserves leading spaces and escapes newlines. Use at least two tokens and stay within the checkpoint's context window.

## Run

```bash
python -m pip install -r requirements.txt
python src/probe.py 'The rain in Spain stays mainly on the plain.'
python src/probe.py 'Question: When was Barack Obama elected President of the USA? Answer:'
```

The first run fetches the tokenizer and model weights. Use the model option to load a local GPT-2 checkpoint.
