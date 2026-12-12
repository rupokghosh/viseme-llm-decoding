
## 1a. Main result with 12 shapes (Lee and Yook, ah merged) (Qwen 0.5B scoring, 300 sentences per set)

| Text | Most common word, no AI | No context | With context (same sentences) | Whole sentence right (no context / context) | Same-sound words | Look-alike only |
|---|---|---|---|---|---|---|
| Book sentences read aloud (LibriSpeech) | 28.3% | 4.9% (4.1 to 5.9) | 4.9% to 3.7% (3.0 to 4.5, n=300, 24% fewer) | 60.7% / 67.3% | 0.5% | 4.4% |
| Prompts to a chat assistant | 25.7% | 2.9% (2.2 to 3.8) | 3.0% to 1.9% (1.3 to 2.5, n=298, 36% fewer) | 76.3% / 83.2% | 0.5% | 2.5% |
| Prompts to a coding agent | 33.0% | 10.0% (8.6 to 11.6) | 9.8% to 7.5% (6.2 to 8.9, n=246, 23% fewer) | 46.0% / 55.3% | 1.5% | 8.5% |

## 1b. Main result with 13 shapes (Lee and Yook) (Qwen 0.5B scoring, 300 sentences per set)

| Text | Most common word, no AI | No context | With context (same sentences) | Whole sentence right (no context / context) | Same-sound words | Look-alike only |
|---|---|---|---|---|---|---|
| Book sentences read aloud (LibriSpeech) | 24.1% | 4.4% (3.6 to 5.2) | 4.4% to 3.4% (2.7 to 4.2, n=300, 22% fewer) | 61.7% / 68.7% | 0.5% | 3.9% |
| Prompts to a chat assistant | 21.5% | 2.6% (1.9 to 3.4) | 2.6% to 1.5% (1.1 to 2.0, n=298, 41% fewer) | 79.3% / 85.2% | 0.5% | 2.1% |
| Prompts to a coding agent | 29.1% | 9.5% (8.1 to 11.0) | 9.3% to 7.0% (5.8 to 8.5, n=246, 24% fewer) | 48.3% / 57.7% | 1.7% | 7.9% |

## 2. Claude asked to pick, answers limited to the lists (coding prompts, no context, 12 shapes)

| Guesser | Words wrong | Words wrong, answered sentences only | Sentences refused | Cost |
|---|---|---|---|---|
| Qwen 0.5B on a laptop, scoring | 10.0% | | 0 | free |
| Claude Sonnet 5.5, asked | 14.0% (12.0 to 16.3) | 12.8% | 3 | $2.48 |
| Claude Haiku 5.5, asked | 24.2% (20.4 to 28.3) | 16.7% | 19 | $0.19 |

## 3. Scoring against asking on the same 100 sentences (no context, 12 shapes)

| Guesser | Chat prompts | Coding prompts |
|---|---|---|
| Qwen 0.5B, scoring | 2.3% | 7.2% |
| Qwen 3B, scoring | 2.5% | 4.7% |
| Qwen 3B chat, asked freely | 79.1% | 80.4% |
| Qwen 3B chat, asked, limited to lists | 31.8% | 37.2% |
| Qwen 7B chat, asked freely | 44.8% | 50.8% |
| Qwen 7B chat, asked, limited to lists | 27.7% | 36.1% |
| Claude Haiku 5.5, asked, limited to lists |  | 20.9% |
| Claude Sonnet 5.5, asked, limited to lists |  | 11.1% |

## 4. How much the camera sees (first 150 sentences, no context)

| Text | Guesser | 39 sounds (perfect microphone) | 22 shapes | 13 shapes (Lee and Yook) | 12 shapes (Lee and Yook, ah merged) | 12 shapes (Jeffers and Barley, r/w split) | 11 shapes (Jeffers and Barley) | 8 shapes |
|---|---|---|---|---|---|---|---|---|
| Book sentences read aloud (LibriSpeech) | Most common word, no AI | 3.0% | 14.3% | 25.1% | 29.1% | 32.5% | 33.7% | 50.7% |
| Book sentences read aloud (LibriSpeech) | Qwen 0.5B, scoring | 0.6% | 1.7% | 4.2% | 4.9% | 6.8% | 7.4% | 20.9% |
| Prompts to a chat assistant | Most common word, no AI | 3.1% | 15.2% | 22.0% | 25.8% | 28.7% | 29.9% | 50.6% |
| Prompts to a chat assistant | Qwen 0.5B, scoring | 0.5% | 1.4% | 2.1% | 2.5% | 4.1% | 4.2% | 11.2% |
| Prompts to a coding agent | Most common word, no AI | 3.0% | 19.3% | 28.4% | 32.3% | 38.5% | 39.2% | 57.8% |
| Prompts to a coding agent | Qwen 0.5B, scoring | 1.7% | 5.2% | 7.9% | 8.4% | 12.5% | 12.6% | 25.5% |

## 5. Error by word type (Qwen 0.5B, 12 shapes, no context)

| Text | ordinary words | numbers | identifiers | spelled letters |
|---|---|---|---|---|
| Book sentences read aloud (LibriSpeech) | 4.9% (n=4169) |  |  |  |
| Prompts to a chat assistant | 2.2% (n=3798) | 4.1% (n=73) | 36.4% (n=22) | 47.9% (n=48) |
| Prompts to a coding agent | 6.5% (n=3008) | 23.8% (n=63) | 16.2% (n=296) | 53.8% (n=182) |

## 6. Imperfect camera: some mouth shapes replaced by a wrong one (100 sentences, 12 shapes)

| Text | Shapes wrong | Words with a wrong shape | Most likely word, no AI | Qwen 0.5B, no context | Qwen 0.5B, with context | True word still in the list | Search misses (no context / context) |
|---|---|---|---|---|---|---|---|
| Prompts to a chat assistant | 0% | 0.0% | 26.4% | 2.3% | 1.6% | 100.0% |  |
| Prompts to a chat assistant | 5% | 18.2% | 32.9% | 6.5% | 4.2% | 99.2% | 6% / 1% |
| Prompts to a chat assistant | 10% | 30.1% | 37.5% | 10.4% | 7.1% | 98.2% | 6% / 2% |
| Prompts to a chat assistant | 20% | 51.7% | 47.4% | 18.1% | 14.3% | 95.5% | 5% / 2% |
| Prompts to a coding agent | 0% | 0.0% | 32.2% | 7.2% | 5.9% | 100.0% |  |
| Prompts to a coding agent | 5% | 15.9% | 38.1% | 13.1% | 10.2% | 99.2% | 3% / 3% |
| Prompts to a coding agent | 10% | 28.0% | 43.9% | 17.9% | 16.5% | 97.9% | 2% / 2% |
| Prompts to a coding agent | 20% | 51.2% | 55.5% | 32.0% | 29.4% | 92.8% | 2% / 2% |

## 7. Dictionary without the words of the test set (Qwen 0.5B, 12 shapes, no context, first 150 sentences)

| Text | Dictionary includes every test word | General dictionary only (49,240 words) |
|---|---|---|
| Prompts to a chat assistant | 2.5% | 2.8% |
| Prompts to a coding agent | 8.4% | 11.0% |
