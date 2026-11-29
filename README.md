# Reading the next-token distribution in GPT-2

## The problem

Given a passage, measure how surprising its observed words were to a pretrained language model. Then ask a different question of the same model output. If the passage ended here, what would the model put next? The first question needs a sequence of observed targets. The second needs the distribution at just the last position.

A single vocabulary distribution can support several very different claims about language. A phrase may receive a high overall perplexity even when its last word seems obvious to a human reader. A question may have an expected answer somewhere in the ranked candidates even when the model's first choice is completely different. To make either observation checkable, the experiment needs the exact prompt, tokenization, position being scored, and rule used to summarize the probabilities.

The tool operates entirely at inference time. The input is one string and the model is the pretrained base GPT-2 checkpoint. The outputs are a passage score, a short ranking of literal next tokens, and a restricted search for a four-digit continuation. There is no sampling step, which makes it possible to attribute a rank or probability to the model distribution for that precise prefix.

## Inference architecture and token alignment

![Token alignment for the actual rain-in-Spain prompt, showing the shifted observed targets and the separate distribution after the period](assets/architecture.svg)

## Aligning logits with the text

![Frozen GPT-2 architecture and the two readouts used by the probe](assets/model-readouts.svg)

The base checkpoint uses 12 causal decoder blocks, 12 attention heads per block and a hidden width of 768. GPT-2 tokenizes the prompt into byte-pair tokens and returns one vocabulary-sized vector of logits at every position. In “The rain in Spain stays mainly on the plain.” the final period is the tenth token. The logits *after* “plain” can score that period. The logits *after* the period predict a continuation whose identity is still unknown.

For a sequence of T tokens, take the negative log probability of each observed token from positions 2 through T given the preceding prefix. Exponentiate the mean of those T − 1 losses to obtain perplexity. A token assigned a very small probability can raise the score appreciably on a short passage. The [PyTorch implementation](src/probe.py) computes this with shifted cross entropy, then separately applies softmax to the last row of logits.

### What causal masking changes

For a batch containing one passage of length T, the tokenizer produces a 1 × T array of integer IDs. The model returns a 1 × T × 50,257 array of logits. Causal attention lets the state at a given position incorporate that token and its prefix while excluding later tokens. This makes every row usable as a prediction about the following position even though the whole passage is processed in one call.

The scoring function drops the last logit row and the first input ID, leaving arrays of matching length. In PyTorch, transposing the vocabulary dimension into the class axis lets cross entropy select the observed ID in each row. Dividing by the number of observed targets gives short and long passages the same unit of measurement. The exponential converts an average negative log probability into an effective number of equally likely choices. It is a geometric average of inverse probabilities, so one extremely surprising word can matter substantially on a nine-target phrase.

For the ranking, use the last row at its original position, normalize across the entire vocabulary, and take the thirty largest probabilities. A token printed with a leading space is a distinct byte-pair vocabulary entry. The year filter strips surrounding whitespace, checks for exactly four ASCII digits, and takes the first qualifying candidate. A year requiring several generated tokens would be outside this particular readout.

## Three passages and a question

| Input | Perplexity in the original run |
| --- | ---: |
| First selected BabyLM children's-story excerpt (training row 1) | 65.26 |
| Next excerpt (training row 2) | 59.70 |
| “The rain in Spain stays mainly on the plain.” | 332.54 |

Running the packaged probe on the full sentence gives **332.508 over nine targets**. A newline leads its next-token distribution at **14.923%**, followed by the space-prefixed token `' The'` at **13.673%**. The passage score and both probabilities come from the same forward pass.

For the election question in the command below, `' January'` leads at **6.340%**. The first single token whose stripped text is a four-digit year is **2008, ranked 28th**. A filter over the top thirty can therefore recover the expected year even when all five displayed model preferences are months. This probe measures one prompt and one position. It gives no multi-question factual accuracy estimate.

### Which tokens drove the sentence score?

![Surprisal in bits for each of the nine observed targets in the rain-in-Spain sentence](assets/observed-token-surprisal.svg)

A token-by-token evaluation of the packaged checkpoint gives “ stays” about **0.00168%** probability after “The rain in Spain”, or **15.86 bits** of surprise. By contrast, “ the” after “mainly on” receives about **42.56%**, or **1.23 bits**. The final period receives about **9.69%**. This explains how a sentence with several quite predictable transitions still reaches a perplexity above 300 across all nine. The graph uses base-two logarithms so the bars have units of bits. Raising two to their mean gives the same perplexity as exponentiating cross entropy computed with natural logarithms.

The question probe illustrates another distinction. Inspecting only the year that passed the filter would conceal the model's much stronger preference for a month as the next token. Showing both the unfiltered leaders and the filtered rank preserves that information. Changing punctuation, adding a trailing space, or putting a different answer prefix before the final position changes the conditioning text and can change both lists.

## Interpreting the command output

The program prints perplexity, the five most probable raw decoded tokens and their probabilities, then the first qualifying year and its rank, if present. Quoted output preserves leading spaces and escapes newlines. Use at least two tokens and stay within the checkpoint's context window.

## Run

```bash
python -m pip install -r requirements.txt
python src/probe.py 'The rain in Spain stays mainly on the plain.'
python src/probe.py 'Question: When was Barack Obama elected President of the USA? Answer:'
```

The first run fetches the tokenizer and model weights. Use the model option to load a local GPT-2 checkpoint.
