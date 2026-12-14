# Founding Teams and Early Stage Venture Capital: analysis code

Code of the analysis in the master's thesis "Founding Teams and Early Stage Venture Capital: Evidence on Functional Mix, Prior Co-employment and Career Similarity" (Jasper Gräfe, Nova School of Business and Economics, MSc in Business Analytics, 2027).

## Purpose
This repository lets readers follow how the numbers of the main quantitative analysis in the thesis were calculated. It holds code only: no data, no results, and notebooks without outputs. The founder profiles are personal data and the PitchBook company data are licensed, so neither can be shared, and the analysis cannot be re-run on them from here.

## Contents
| Path | Content |
|---|---|
| `notebooks/` | The analysis in five steps, in order: linkage and sample, team features, career embeddings, models, robustness |
| `src/teamcomp/` | The functions the notebooks and scripts call |
| `scripts/` | Separate calculations: power simulations and rule counts; `make_synthetic_data.py` writes invented records in the input format |

Comments and text cells refer to sections of the analysis plan, fixed in advance, and to numbered decisions (such as E53 or DR11). The thesis describes the design in Section 3 and Appendix A. Comments and text cells were edited for this release to remove counts and shares from the real data; the code is unchanged. They also mention files of the private workflow (the frozen plan, run records, hand-check sheets, output files) that are not part of this repository. The scripts of the source checks, the hand checks and the second coding of job titles are left out because they need private inputs. The plan, the decision register, the records of the runs and these scripts are available on request.

## Running the code on invented data
Results on invented data are meaningless; they only show that the code runs. Tested on macOS with Python 3.13 and [uv](https://docs.astral.sh/uv/).
```
uv sync --frozen
uv run python scripts/make_synthetic_data.py synthetic_data
cp .env.example .env
export TEAMCOMP_EMBED_MODEL=hash
mkdir -p executed
for nb in notebooks/0*.ipynb; do uv run jupyter execute "$nb" --output="../executed/$(basename "$nb" .ipynb)" || break; done
```
`TEAMCOMP_EMBED_MODEL=hash` replaces the sentence model with a simple stand-in, so the notebooks run offline. Without it, notebook 03 downloads the models `all-mpnet-base-v2` and `all-MiniLM-L6-v2` (together about 0.5 GB) on its first run.

## Responsibility and contact
Jasper Gräfe is the author of the thesis and of this code and is responsible for both. The use of AI tools in this work, including for the code, is described in Appendix B of the thesis. Questions: jasper.graefe@gmail.com.

The code is released under the MIT licence (`LICENSE`).
