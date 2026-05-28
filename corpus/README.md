# AuthTrace Corpus

This directory contains the source texts for the AuthTrace benchmark.

Due to the large size of the full corpus (~2M Chinese characters across 860 articles), we include only **Lu Xun's complete texts** (276 articles) in this repository for reproducibility demonstration. For the remaining four authors, we provide file listings so that users can verify document IDs referenced in the benchmark.

The full corpus will be released upon paper acceptance.

## Authors

| Author | Chinese Name | Articles | Included |
|--------|-------------|----------|----------|
| Lu Xun | 鲁迅 | 276 | Full text |
| Zhou Zuoren | 周作人 | 305 | File list only |
| Zhu Ziqing | 朱自清 | 136 | File list only |
| Xiao Hong | 萧红 | 64 | File list only |
| Yu Dafu | 郁达夫 | 79 | File list only |

## File Format

- Each article is stored as a plain-text `.txt` file (UTF-8 encoding).
- Filenames serve as document IDs throughout the benchmark (e.g., `19_027_人生识字胡涂始.txt`).
- The `*_filelist.txt` files contain the full list of article filenames for authors whose texts are not included here.

## Source

All texts are public-domain nonfiction prose by early 20th-century Chinese writers. The corpus was curated to retain essays where the author's own viewpoint occupies the dominant share of the text. Documents shorter than 800 Chinese characters were removed.
