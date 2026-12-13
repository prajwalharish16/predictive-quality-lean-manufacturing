# Predictive Quality for Lean Manufacturing: stop defects before they become waste

![Type](https://img.shields.io/badge/type-Literature%20review%20%2B%20practice%20demo-2E7A3C) ![Tools](https://img.shields.io/badge/tools-Python%20%C2%B7%20scikit--learn-5A7A10) ![Year](https://img.shields.io/badge/year-2026-5E6A52)

Lean removes waste, but quality control in many plants still finds defects after the fact. This seminar paper asks when predictive quality analytics can move Lean from detecting defects to preventing them, and a small practice demo tests the idea on real factory data. Smart Technologies within the Value Chain module (M.Sc. Industry 4.0 & Management, FOM, 2026).

## Problem
Defects are the most expensive kind of Lean waste: they cause rework, scrap, extra inspection and buffer stock. Sensors and connected machines now produce enough data to predict quality problems, but plants struggle with data quality, legacy systems, cost and skills, and black-box models clash with Lean's simple visual controls.

## Approach
```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#2E7A3C','primaryTextColor':'#FFFFFF','primaryBorderColor':'#2E7A3C','lineColor':'#7B7F86','clusterBkg':'transparent','clusterBorder':'#7B7F86','titleColor':'#7B7F86','fontFamily':'Helvetica Neue, Arial, sans-serif'}}}%%
flowchart TB
    subgraph R["Seminar paper: structured literature review"]
        direction LR
        A["Research<br/>questions"] --> B["5 databases<br/>2021 to 2026"]
        B --> C["~320 found<br/>64 read, 13 used"]
        C --> D["Themes and<br/>staged roadmap"]
    end
    subgraph P["Practice demo (separate)"]
        direction LR
        E["SECOM data<br/>public, CC BY 4.0"] --> F["Time split<br/>train 70 %, test 30 %"]
        F --> G["Risk ranking<br/>vs random inspection"]
    end
    R --> P
    style A fill:#2E7A3C,color:#FFFFFF,stroke:#2E7A3C
    style B fill:#2E7A3C,color:#FFFFFF,stroke:#2E7A3C
    style C fill:#2E7A3C,color:#FFFFFF,stroke:#2E7A3C
    style D fill:#5E6A52,color:#FFFFFF,stroke:#5E6A52
    style E fill:#5A7A10,color:#FFFFFF,stroke:#5A7A10
    style F fill:#5A7A10,color:#FFFFFF,stroke:#5A7A10
    style G fill:#5E6A52,color:#FFFFFF,stroke:#5E6A52
```
Paper: MDPI, ScienceDirect, SpringerLink, IEEE Xplore and Scopus, peer-reviewed work from February 2021 to February 2026 with measurable quality outcomes. Demo: my own small test of the paper's main idea on a public dataset.

## Key findings
![Smart Lean loop: sense process data, predict defect risk, act by adjusting parameters, prompting operators or inspecting flagged units, and learn through root cause analysis, kaizen and retraining. The goal in the centre is less waste. The conditions are data quality, IT integration, interpretable models and workforce readiness.](docs/figures/smart-lean-loop.svg)

From the paper:
- **Prediction only pays off when it triggers a Lean response.** The reviewed studies report less scrap, rework and inspection time when model alerts lead to parameter changes, operator prompts or targeted inspection and feed root cause work, not ad-hoc fixes.
- **Conditions decide the result.** Data quality, IT integration, interpretable models, cross-functional teams and leadership support separate working projects from failed ones.
- **Start small.** The paper recommends a staged path: a pilot on a costly, data-rich process, a minimal data pipeline, simple models first, clear Lean actions, then scaling with governance.

From the practice demo:

![Demo facts: 1,567 units, 104 fails, 26 fails in the test period; inspecting the highest-risk 20 percent of units finds 23 percent of fails, the top 30 percent finds 42 percent.](docs/figures/demo-stats.svg)

![Chart of fails found against units inspected for the SECOM test period. Random inspection is a diagonal line. Both models sit above it most of the way, but only by a modest margin.](demo/outputs/targeted-vs-random-inspection.png)

- **The gain is real but small.** Trained on the first 70 % of production and tested on the last 30 %, ranking units by predicted risk finds 42 % of fails when inspecting 30 % of units, against about 30 % for random inspection. At 20 % the gain is only 23 % against 20 %. ROC-AUC is about 0.59.
- **This matches the paper's warning.** Many missing values, hundreds of anonymous sensor signals and only 104 fails make prediction hard. Data readiness comes before modelling.

## What this is / is not
- **Is:** a structured literature review and qualitative synthesis, plus a separate practice demo on a public dataset.
- **Is not:** a factory project. The paper uses no company data and measures nothing itself; the improvements it reports come from other studies. The demo is not a production model and does not show any cost saving.
- The full paper is not published here. This repo holds a summary, redrawn figures and the demo code.

> *Practice project on a public dataset. Not part of the university work.* (applies to the demo)

## Tools and methods
- Literature review: MDPI, ScienceDirect, SpringerLink, IEEE Xplore, Scopus; peer-reviewed, 2021 to 2026, measurable quality outcomes
- Demo: Python, pandas, scikit-learn (logistic regression as interpretable baseline, random forest), matplotlib
- Demo method: time-ordered split, cleaning fitted on training data only, median imputation, class weights for the rare fail class, capture curve against random inspection

## Run the demo
1. Download SECOM from the [UCI Machine Learning Repository](https://doi.org/10.24432/C54305) and create `data/raw/` and put `secom.data` and `secom_labels.data` there (the data is not committed; `data/raw/` is in `.gitignore`).
2. `pip install numpy pandas scikit-learn matplotlib`
3. `python demo/predictive_quality_secom.py`

It writes `demo/outputs/metrics.json` and the chart. Random seed is fixed, so the numbers above repeat.

## My role
Sole author of the seminar paper: research questions, literature search and selection, synthesis and recommendations. The practice demo was added later with the help of an AI coding assistant and run end to end to check every number shown; it is not part of the paper. Figures are made for this repo.

## Repo map
```
.
├── README.md
├── LICENSE
├── .gitignore
├── demo/
│   ├── predictive_quality_secom.py
│   └── outputs/
│       ├── metrics.json
│       └── targeted-vs-random-inspection.png
└── docs/
    └── figures/
        ├── smart-lean-loop.svg
        └── demo-stats.svg
```

## Sources
Key papers cited in the seminar paper:
1. Tercan, H., & Meisen, T. (2022). Machine learning and deep learning based predictive quality in manufacturing: A systematic review. *Journal of Intelligent Manufacturing*, 33, 1879–1905.
2. Rydzi, S., et al. (2024). A predictive quality inspection framework for the manufacturing process in the context of Industry 4.0. *Sensors*, 24(17), 5644.
3. Bober, P., et al. (2024). Predictive quality analytics of surface roughness in turning operation using polynomial and artificial neural network models. *Processes*, 12(1), 206.
4. Fonseca, L., Amaral, A., & Oliveira, J. (2021). Quality 4.0: The EFQM 2020 model and Industry 4.0 relationships and implications. *Sustainability*, 13(6), 3107.
5. Qureshi, K. M., et al. (2025). Analysing Lean 4.0 adoption factors towards manufacturing sustainability in SMEs: A hybrid ANN-Fuzzy ISM framework. *Scientific Reports*, 15, 17265.

Demo data: McCann, M., & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305 (CC BY 4.0).

Seminar paper: *Smart Lean Manufacturing: Using Predictive Quality Analytics to Reduce Operational Waste*. FOM Hochschule, Essen, 2026.

## Licence
Code: MIT. Documents and figures: CC BY 4.0. See [LICENSE](LICENSE).
