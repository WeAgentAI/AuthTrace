# AuthTrace Corpus

This directory contains the source texts for the AuthTrace benchmark: 860 public-domain articles by five modern Chinese prose writers.

## Authors

| Author | Chinese Name | Articles | Avg. Length (chars) | Total Chars |
|--------|-------------|----------|--------------------:|------------:|
| Lu Xun | 鲁迅 | 276 | 2,203 | 608,154 |
| Zhou Zuoren | 周作人 | 305 | 1,816 | 553,960 |
| Zhu Ziqing | 朱自清 | 136 | 2,985 | 406,004 |
| Xiao Hong | 萧红 | 64 | 2,183 | 139,712 |
| Yu Dafu | 郁达夫 | 79 | 3,563 | 281,538 |
| **Total** | — | **860** | **2,313** | **1,989,368** |

## File Format

- Each article is stored as a plain-text `.txt` file (UTF-8 encoding).
- Filenames serve as document IDs throughout the benchmark (e.g., `19_027_人生识字胡涂始.txt`).
- The filename prefix encodes collection/volume information from the original publication.

## Curation

All texts are in the public domain. The corpus was curated to retain nonfiction prose where the author's own viewpoint occupies the dominant share of the text. Documents shorter than 800 Chinese characters were removed. Each retained article was assigned a primary theme from a fixed taxonomy of 11 canonical themes (Literary Theory, Language & Style, Cultural Critique, Politics & War, Memory & Biography, Intellectual Life, Gender & Relations, Hardship, Emotion & Self, Travel & Place, Education & Youth).

## Usage

These texts serve as the input corpus for all evidence-construction systems evaluated in AuthTrace. Systems should process the entire author subcorpus (all `.txt` files for a given author) when answering questions about that author.
