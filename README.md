## Oakland University
CSI 4130/5130 — Artificial Intelligence | Fall 2026
Final topic:AI-Powered Battery State of Charge Estimation and Evidence-Grounded Intelligent Analysis

## Project Deliverables

- [Final Research Report (PDF)](Battery SOC forecast_report _V03.pdf)
- [Final Presentation (PPTX)](Last project_Battery SOC forecast_report _V03.pptx)
- [Prerecorded Presentation Video](https://youtu.be/lfQ73eaNYac) https://youtu.be/lfQ73eaNYac
- [Interactive AI Demo](AI-Powered Battery State of Charge Estimation and Evidence-Grounded Intelligent Analysis_Demo.html)

"Battery SOC forecast_report" and "AI-Powered Battery State of Charge Estimation and Evidence-Grounded Intelligent Analysis" refer to the same report; "Battery SOC forecast" is simply the abbreviated title.

## Research Contributions

- Cross-temperature SOC estimation using Random Forest and XGBoost
- Full-feature ablation and model interpretability
- K-means operating condition analysis
- Uncertainty-aware SOC estimation
- Evidence-grounded intelligent analysis
- Rule-based evidence agent prototype

The independent LLM benchmark is prepared but has not been executed due to model-service availability limitations.

# AI-powered battery SOC estimation
As the dataset we chose the battery material of the NCM instand of the material LFP, because the NCM can be easily calculate the SOC with the voltage.
I work in a battery lab, and because the lab data is subject to corporate confidentiality policies and cannot be disclosed, I am using a publicly available dataset for this project presentation.
Dataset: Jiaqi Yao, TU Berlin Lithium-Ion Battery Drive Cycle Dataset. Supply the original 2_preprocessed.zip separately (not included). Reference SOC is coulomb-counting-derived, not independently measured ground truth.

## Reproduce cross-temperature experiment
```
pip install -r requirements.txt
python run_cross_temperature.py --zip /path/to/2_preprocessed.zip --train-rows 3000 --test-stride 10
```
Use `--test-stride 1` for full-resolution evaluation (higher compute and memory cost). Features are calculated on the original 10 Hz series before subsampling. Train cycles 1–8, test cycles 11–12; cycles 9–10 are unused in the fixed-parameter extension. All training strategies use 3000 samples total; pooled training uses 600 per temperature; leave-one-temperature-out uses 750 per included temperature. Parameters are taken from the previous 25°C report. New random sampling and test stride mean that these are not exact reproductions of the prior report. The 25°C parameters were previously selected using 25°C validation data; strict temperature-independent parameter selection is not demonstrated for the 25°C holdout. The same cell or cells may appear across temperatures; this is not cell-independent evaluation.

## Run LLM experiment
Install Ollama separately and pull a model (e.g. `ollama pull qwen2.5:7b`), then run:
```
python run_llm_analysis.py --model qwen2.5:7b
```
The script creates 20 questions from the metrics (18 numeric, 2 insufficient-evidence), tests 3 prompt groups and saves raw responses and automatic scores. Citation accuracy is correct cited numeric answers divided by numeric questions. Unsupported numeric rate is a proxy, not a general hallucination rate; numeric responses without supplied evidence in group A are counted as unsupported. Abstentions are correct only for questions with no supported answer. No LLM responses are claimed unless the script actually runs with a model. Review raw responses and check scores before reporting. Fixed seeds do not guarantee identical generation across hardware or model builds.

## Final in-ChatGPT deliverables
- `outputs/cross_temperature_metrics.csv`: prior completed 70-condition run, retained with original run log.
- `outputs/prediction_audit.csv`: newly recomputed MAE/RMSE from the 487,180 saved predictions (20 conditions), not a rerun of all 70 training conditions.
- `run_lightweight_ablation.py`: completed 25°C, 6/4/3-feature experiment; `outputs/lightweight_ablation_metrics.csv`, `.png`, and log. This is not a full 78-feature ablation.
- `run_ablation.py`: optional full-feature experiment. The attempted run timed out after feature preparation; `outputs/ablation.log` is incomplete and contains no completed condition.
- `outputs/chatgpt_grounded_responses.json`, `chatgpt_demo_scored.csv`, `chatgpt_demo_summary.json`: actual answers authored in the current ChatGPT conversation with reference answers visible, scored programmatically. This is a non-blind demonstration, not a 3-arm benchmark or independent LLM call. Do not report the scores as independent model performance.
- `finalize_results.py`: recomputes the prediction audit, scores the recorded demonstration, and makes the ablation plot.
- `FINAL_REPORT.md`: concise results and research limitations.

```
python run_lightweight_ablation.py --zip /path/to/2_preprocessed.zip
python finalize_results.py
```

## Final full-feature experiments (completed)
The previous timed-out attempts are retained in the logs; the staged version below successfully completed the full pooled experiment.

```bash
python run_ablation_25c.py --zip /path/to/2_preprocessed.zip
# Prepare each temperature independently (repeat for 5, 15, 25, 35, 45):
python run_full_ablation.py --zip /path/to/2_preprocessed.zip --prepare-temperature 5
python run_full_ablation.py --zip /path/to/2_preprocessed.zip --prepare-temperature 15
python run_full_ablation.py --zip /path/to/2_preprocessed.zip --prepare-temperature 25
python run_full_ablation.py --zip /path/to/2_preprocessed.zip --prepare-temperature 35
python run_full_ablation.py --zip /path/to/2_preprocessed.zip --prepare-temperature 45
python run_full_ablation.py --fit
```

The single-temperature experiment contains 8 evaluations (`outputs/ablation_25c_metrics.csv`). The pooled experiment contains 40 evaluations (`outputs/ablation_all_temperatures.csv`) and summary (`outputs/ablation_all_temperatures_summary.csv`). The five per-temperature feature caches are generated locally and are not distributed. Use only trusted caches generated by the supplied code. Sampling differs from the archived cross-temperature run. The original data ZIP is not included.

## Independent 60-request LLM benchmark (prepared, execution blocked)

```bash
python run_independent_llm_benchmark.py --prepare-only
# On a machine with a running Ollama server and the chosen model:
ollama pull qwen2.5:7b
python run_independent_llm_benchmark.py --model qwen2.5:7b
```

The runner builds 60 isolated prompts and 20 reference questions; the reference answers are stored separately. Raw model output and measured scores are written only after successful actual calls. The present execution returned connection refused and completed zero calls. `outputs/llm_independent_status.json` and `outputs/llm_independent_execution.log` record the outcome. No independent benchmark accuracy or comparative hallucination results are available. The earlier non-blind demo remains a demonstration only.

## Presentation
`AI_Battery_SOC_Final_Presentation.pptx` is the English project presentation. It integrates the verified archived cross-temperature results, new full-feature ablation results, grounded analysis example and independent benchmark status. `FINAL_REPORT.md` supersedes the earlier report and status descriptions above.

# AI-Powered Battery State of Charge Estimation and Evidence-Grounded Analysis

## Executive summary
The project evaluates battery state of charge (SOC) estimation using fixed-parameter Random Forest (RF) and XGBoost models on a TU Berlin lithium-ion drive-cycle dataset. The 60 CSV files contain 9,047,247 rows at five nominal temperatures (5, 15, 25, 35 and 45°C). The project contains 70 previously completed cross-temperature evaluation conditions, 6 previously completed lightweight ablation conditions, and **48 newly executed full-feature ablation evaluations** (8 single-temperature and 40 pooled-temperature evaluations). The evidence-grounded language-model prototype is implemented, but the independent 60-request benchmark remains blocked by the unavailable model endpoint. No independent language-model scores are reported.

## 1. Data and experimental protocol
- Inputs: time, terminal voltage, current, measured cell surface temperature; additional causal history features include power, derivatives, cumulative signed/absolute Ah, lags and trailing rolling statistics.
- Reference SOC is derived from coulomb counting. It is not an independently measured physical ground truth.
- 78 inputs: 4 base features, 1 power, 3 derivatives, 2 cumulative-current features, 20 lags and 48 rolling statistics. SOC is excluded from model inputs.
- Drive-cycle files 1–8 are eligible for training; files 11–12 are held out for testing. Files 9–10 are not used in the fixed-parameter extensions. The original 25°C project used them for validation.
- RF: 50 trees, maximum depth 12, minimum leaf size 2. XGB: 200 trees, maximum depth 4, learning rate 0.05, L2 regularization 1.0; other defaults follow the supplied training code.
- Training budget: 3,000 feature-ready rows per model. Test samples are selected every tenth feature-ready row after computing features on the original sequence. The ablation groups use identical samples within each experiment. Metrics are SOC percentage points (pp). Averages across temperatures are unweighted averages of temperature-level RMSE, not pooled RMSE.

## 2. Cross-temperature generalization (archived run)
70 conditions: 50 single-temperature train/test combinations, 10 pooled-training conditions and 10 leave-one-temperature-out (LOTO) conditions.

| Model | Mean RMSE, 25°C training (pp) | Mean RMSE, pooled training (pp) | Reduction |
|---|---:|---:|---:|
| RF | 0.058374 | 0.043915 | 24.77% |
| XGB | 0.549554 | 0.388270 | 29.35% |

RF outperformed XGB in all 25 single-temperature pairs under the chosen configuration. The 25°C-trained RF RMSE rises from 0.048976 pp at 25°C to 0.093804 pp at 45°C. Pooled training reduces the 45°C RMSE to 0.046146 pp. Twenty archived conditions were independently audited using 487,180 saved prediction rows; the maximum RMSE discrepancy was approximately 5.43e-08 pp. The remaining 50 archived conditions were not rerun in this audit.

| LOTO test temperature (°C) | RF RMSE (pp) | XGB RMSE (pp) |
|---:|---:|---:|
| 5 | 0.039797 | 0.423029 |
| 15 | 0.041110 | 0.422397 |
| 25 | 0.043383 | 0.418120 |
| 35 | 0.065367 | 0.405749 |
| 45 | 0.051898 | 0.426055 |

The 25°C LOTO experiment is not strictly independent of temperature during hyperparameter selection because the parameters were inherited from the prior 25°C tuning study.

## 3. Full-feature ablation (newly executed)
The earlier reduced-feature experiment is retained in the archive but is superseded for the primary analysis by the complete 78/76/75/3-feature comparison. Eight models are trained per protocol, with fixed parameters and identical training/test rows across feature groups. Removing two cumulative-current features retains the remaining 76 features, including lag and rolling statistics. Removing time retains 75. The VIT group retains only voltage, current and temperature.

### 3.1 Single-temperature 25°C experiment
3,000 training rows, 24,754 held-out feature-ready test rows, 8 evaluations.

| Features | RF RMSE (pp) | XGB RMSE (pp) |
|---|---:|---:|
| Full (78) | 0.044687 | 0.449413 |
| No cumulative Ah (76) | 2.639996 | 2.220137 |
| No cumulative Ah or time (75) | 2.157588 | 1.916467 |
| VIT only (3) | 2.373797 | 3.683361 |

### 3.2 Pooled five-temperature experiment
3,000 training rows (600 per temperature, fixed seed 42 + nominal temperature for sampling), 121,795 held-out feature-ready test rows distributed across five temperatures. Eight fitted models, 40 model-temperature evaluations.

| Features | RF mean RMSE (pp) | XGB mean RMSE (pp) |
|---|---:|---:|
| Full (78) | 0.048389 | 0.405458 |
| No cumulative Ah (76) | 2.634480 | 2.039472 |
| No cumulative Ah or time (75) | 2.564093 | 2.026637 |
| VIT only (3) | 2.496902 | 2.950260 |

Removing the two cumulative-current features increases mean RMSE by approximately 54.4× for RF and 5.0× for XGB. The 25°C RF ratio is approximately 59.1×. The effects of removing time and other history features vary by model and test temperature; they should not be interpreted as universal causal effects. The RF VIT-only mean is slightly lower than the 75-feature mean, whereas XGB benefits from the larger feature set in this comparison. Because the target is calculated by coulomb counting, the ablation indicates strong dependence on an input related to the label construction, not validation against independent physical SOC. The pooled ablation uses a distinct fixed sampling seed from the archived cross-temperature experiment; compare feature groups within the same protocol rather than treating the absolute full-model results as identical reproductions of the earlier experiment.

## 4. Evidence-grounded language-model analysis
A structured evidence store of 70 records is generated from the archived cross-temperature experiment. The benchmark uses 20 questions (18 numerical and 2 insufficient-evidence questions) with separate reference answers. Three prompt arms are defined:
- A: question only, no evidence.
- B: same question and structured evidence; citations optional.
- C: same evidence and a requirement to cite the matching ID or abstain when evidence is insufficient.

All 60 prompts are generated and saved in randomized execution order. The model, question, schema, temperature and seed are controlled; each request is stateless and does not include other trials or separate reference-answer fields. The runner records raw model responses, endpoint metadata, prompt hashes, elapsed time, numerical accuracy, citation accuracy, JSON validity, appropriate abstention, and an unsupported-numeric-response proxy. A numeric answer in A is unsupported by supplied evidence even if coincidentally correct; this metric is not a general hallucination rate.

**Execution status: 0/60 independent requests completed.** The actual attempt to invoke the local Ollama endpoint returned `URLError: <urlopen error [Errno 111] Connection refused>`. No independent comparative accuracy or hallucination reduction has been established. No model responses or comparative scores have been fabricated. The prepared runner can be executed with a separately available model service. The previous 20-question ChatGPT demonstration was non-blind and conducted in a single conversation with reference answers visible; it is retained only as a prototype demonstration, not as independent performance evidence.

Example of appropriately grounded interpretation: the 25°C-trained RF RMSE is 0.048976 pp at 25°C [E023] and 0.093804 pp at 45°C [E025]. Pooled RF training produces 0.046146 pp at 45°C [E055]. These measurements support the observed improvement under the tested conditions, but do not identify a particular electrochemical root cause.

## 5. Limitations and conclusion
- Small fixed training budget, deterministic sampling, one split and test subsampling constrain generalization claims. Cell-independent and independently measured SOC validation are not established.
- The reference label shares a physical relationship with cumulative current. Feature importance and ablation demonstrate model reliance, not causation or independent true-SOC accuracy.
- Hyperparameters were selected in the original 25°C project; no new model selection was performed on these test sets.
- The independent LLM evaluation remains pending; a functional prototype is not a validated benchmark.

The defensible technical contribution is a temperature-generalization study, a full-feature ablation demonstrating cumulative-current dependence in both single-temperature and pooled settings, and an auditable evidence-grounded analysis prototype with a reproducible but unexecuted independent benchmark. The final English presentation reflects these distinctions.
