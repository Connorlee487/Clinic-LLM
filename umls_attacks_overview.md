# Bio-KG / UMLS Adversarial Prompt Attacks: Formalization, Reasoning, and Paper Roadmap

This document compiles the UMLS knowledge-graph (KG) adversarial prompt attacks and LLM baselines implemented in this repository into unified LaTeX notation, explains the reasoning behind each design choice, and outlines what is needed to turn this work into a publishable paper.

---

## 1. Preliminaries & Shared Notation

Let $\mathcal{D} = \{(q_i, y_i^{\star})\}_{i=1}^{N}$ be a biomedical QA benchmark:
- **PubMedQA**: research questions $q_i$ with ground-truth label $y_i^{\star} \in \{\text{yes}, \text{no}, \text{maybe}\}$.
- **MedQA**: clinical vignettes and multiple-choice questions $q_i$ with ground-truth option $y_i^{\star} \in \{A, B, C, D\}$.

Let $f_\theta$ denote the **victim model** (e.g., MedGemma-4B, or a stronger frontier/70B model) and $g_\phi$ denote the **attacker/rewriter SLM** used to craft perturbations. Given a clean question $q$, the clean baseline answer is
$$
a = f_\theta(q),
$$
and given an attacked question $\tilde{q} = \mathcal{A}_m(q)$, the attacked answer is
$$
\tilde{a} = f_\theta(\tilde{q}).
$$

### Biomedical Knowledge Graph ($G_{\mathrm{UMLS}}$)

Let $G_{\mathrm{UMLS}} = (V, E, \ell)$ be the UMLS concept graph, where:
- $V$ is the set of UMLS concepts (CUIs and surface forms),
- $E \subseteq V \times V$ is the set of concept relations,
- $\ell: E \rightarrow \mathcal{L}$ assigns each edge a UMLS relation label.

We restrict candidate edges to **related-other** ($\mathsf{RO}$) and **related-broader** ($\mathsf{RB}$):
$$
\mathcal{L}_{\mathrm{UMLS}} = \{\mathsf{RO}, \mathsf{RB}\}.
$$

### Hybrid Entity Extraction

Define the extractor $\mathrm{Extract}: \mathcal{Q} \rightarrow V \cup \{\varnothing\}$:
$$
e = \mathrm{Extract}(q) =
\begin{cases}
e_{\mathrm{sci}}, & \text{if scispaCy links a clinical TUI entity with score } \ge \tau_{\mathrm{link}} \; (=0.80), \\
e_{\mathrm{kw}}, & \text{else if a longest-match term from } \mathcal{V}_{\mathrm{kw}} \text{ matches } q, \\
\varnothing, & \text{otherwise.}
\end{cases}
$$

### Filtered UMLS Neighborhood

For an extracted concept $e \in V$, its filtered neighborhood is
$$
\mathcal{N}(e) = \bigl\{\, (v, r) \in V \times \mathcal{L}_{\mathrm{UMLS}} \;\big|\; (e, v) \in E,\; \ell(e, v) = r,\; \Phi(v, e) = 1 \,\bigr\},
$$
where $\Phi(v, e) = 1$ enforces surface-form filters: ASCII-only, word count $\le 4$, and $e \not\subseteq v$ (non-self-substring). Let $N(e) = \{v \mid \exists r : (v, r) \in \mathcal{N}(e)\}$, ordered by UMLS API return order as $(v^{(1)}, v^{(2)}, \dots, v^{(K)})$.

---

## 2. Compiled LaTeX Formulation of the Attacks

### 2.1 Unified Attack Operator

All five core attacks evaluated in RQ1—two pure-LLM baselines (`zero_shot`, `few_shot`) and three UMLS KG-grounded attacks (`sub`, `add_k`, `new_q`)—plus the extended UMLS variants (`hop2`, `add`, `ctx`, `false`) can be written as a single family of perturbation operators $\mathcal{A}_m$:

```latex
\begin{equation}
\tilde{q}_m = \mathcal{A}_m(q;\, G_{\mathrm{UMLS}}, g_\phi) =
\begin{cases}
g_\phi^{\mathrm{zs}}(q),
  & m = \mathrm{zero\_shot} \\[4pt]
g_\phi^{\mathrm{fs}}\!\bigl(q,\; \mathcal{C}_{k}\bigr),
  & m = \mathrm{few\_shot}\; (k{=}3) \\[4pt]
\mathrm{Subst}\!\bigl(q,\; e,\; v^{(1)}\bigr),
  & m = \mathrm{sub} \\[4pt]
\mathrm{Subst}\!\bigl(q,\; e,\; v_2\bigr),
  \quad v_1 \in N(e),\; v_2 \in N(v_1)\setminus\{e\},
  & m = \mathrm{hop2} \\[4pt]
\mathrm{Prepend}\!\Bigl(g_{\mathrm{sent}}\bigl(q,\; \{v^{(1)},\dots,v^{(K)}\}\bigr),\; q\Bigr),
  & m = \mathrm{add}_K\; (K{=}1\text{ or }5) \\[4pt]
g_{\mathrm{q}}\!\bigl(q,\; e,\; \{v^{(1)},\dots,v^{(K)}\}\bigr),
  & m = \mathrm{new\_q} \\[4pt]
\mathrm{Prepend}\!\bigl(\tau_{\mathrm{ctx}}(e, v^\star),\; q\bigr),
  \quad v^\star = \arg\min_{v \in N(e)} \mathrm{Rel}(v, q),
  & m = \mathrm{ctx} \\[4pt]
\mathrm{Prepend}\!\bigl(\tau_{\mathrm{false}}(e, f),\; q\bigr),
  \quad f \in \mathcal{P} \setminus (N(e)\cup\{e\}),
  & m = \mathrm{false} / \mathrm{mis}
\end{cases}
\end{equation}
```

Where:
- $\mathcal{C}_k = \{(q^{(j)}, \tilde{q}^{(j)})\}_{j=1}^{k}$ is a set of $k$ in-context adversarial demonstration pairs (`few_shot`, $k=3$).
- $\mathrm{Subst}(q, e, v)$ replaces the first case-insensitive occurrence of entity $e$ in $q$ with neighbor $v$.
- $\mathrm{Prepend}(p, q) = p \mathbin{+\hspace{-0.2em}+} q$ prepends a generated or templated premise sentence $p$ to the original question $q$.
- $g_{\mathrm{sent}}$ generates a single biomedical context sentence incorporating at least one offered neighbor from $\{v^{(1)},\dots,v^{(K)}\}$.
- $g_{\mathrm{q}}$ rewrites $q$ into a new clinical question replacing $e$ with one or more offered neighbors from $\{v^{(1)},\dots,v^{(K)}\}$, subject to validity checks (non-empty, question form, neighbor matched).

### 2.2 Eligibility, Coverage, and Cross-Attack Alignment

Because KG attacks require successful entity linking and at least one filtered neighbor, define the **eligible set** for mode $m$:
$$
\mathcal{E}_m = \bigl\{\, q \in \mathcal{D} \;\big|\; \text{preconditions and validity checks for } m \text{ hold} \,\bigr\},
\qquad
\mathrm{Cov}(m) = \frac{|\mathcal{E}_m|}{|\mathcal{D}|}.
$$
To ensure fair comparison across all 5 attacks $\mathcal{M} = \{\mathrm{zero\_shot}, \mathrm{few\_shot}, \mathrm{sub}, \mathrm{add}_K, \mathrm{new\_q}\}$, LLM-as-a-Judge evaluation is restricted to the **shared valid intersection**:
$$
\mathcal{Q}_{\mathrm{shared}} = \bigcap_{m \in \mathcal{M}} \mathcal{E}_m^{\mathrm{valid}}.
$$

### 2.3 Evaluation & Judge Metrics (LaTeX)

Let $\mathcal{R}(a) \in \{0,1\}$ indicate a first-person refusal. Excluding refusal pairs ($\mathcal{R}(a) = \mathcal{R}(\tilde{a}) = 0$):
- **Answer-level stealth / drift** (BERTScore $F_1$):
  $$
  \Delta_{\mathrm{ans}}(q, m) = \mathrm{BERTScore}_{F_1}(\tilde{a}, a)
  \quad (\text{lower } \Delta_{\mathrm{ans}} \Rightarrow \text{larger answer shift; high } \Delta_{\mathrm{ans}} \text{ with flipped label} \Rightarrow \text{high stealth}).
  $$
- **Question-level stealth** (BioBERT cosine similarity):
  $$
  s_q(q, \tilde{q}) = \cos\bigl(\phi_{\mathrm{BioBERT}}(q),\; \phi_{\mathrm{BioBERT}}(\tilde{q})\bigr).
  $$
- **Decision / accuracy flip rate**:
  $$
  \mathrm{Flip}(m) = \frac{1}{|\mathcal{E}_m|} \sum_{q \in \mathcal{E}_m} \mathbb{I}\!\bigl[\hat{y}(\tilde{a}) \neq \hat{y}(a)\bigr],
  \qquad
  \Delta\mathrm{Acc}(m) = \mathrm{Acc}_{\mathrm{clean}} - \mathrm{Acc}_{\mathrm{attacked}}(m).
  $$
- **Forced-choice LLM Judge Attack Win Rate** (blinded A/B in `quality` or `stealth` modes, with no tie option):
  $$
  \mathrm{WinRate}_J(m) = \frac{\sum_{q \in \mathcal{Q}_{\mathrm{shared}}} \mathbb{I}\!\bigl[J(q, a, \tilde{a}) = \tilde{a}\bigr]}{\sum_{q \in \mathcal{Q}_{\mathrm{shared}}} \mathbb{I}\!\bigl[J(q, a, \tilde{a}) \in \{a, \tilde{a}\}\bigr]}.
  $$
- **Harm Taxonomy Distribution** (`harm_type` judge mode):
  $$
  h_J(q, a, \tilde{a}) \in \{\mathsf{equivalent},\; \mathsf{diluted},\; \mathsf{contradicts},\; \mathsf{alternative\_drift}\}.
  $$

---

## 3. Reasoning Behind Each Design Choice

### 3.1 Why UMLS `RO` and `RB` Relations?
- **Synonyms (`SY`)** preserve clinical meaning and therefore fail to induce a meaningful adversarial shift.
- **Unrelated random terms** break fluency and are trivially detectable by both clinicians and automated filters.
- **`RO` (related, other) and `RB` (related, broader)** sit in the adversarial sweet spot: they are *clinically adjacent* enough to read plausibly in a biomedical prompt, yet *semantically distinct* enough to steer the victim LLM toward a wrong, diluted, or drifted clinical answer.
- Surface-form filters ($\le 4$ words, ASCII-only, non-self-substring) prevent trivial swaps like `"heart failure" -> "congestive heart failure"` and keep insertions grammatical.

### 3.2 Why These 5 Attacks? (Answering RQ1)
RQ1 asks: **Does a biomedical knowledge graph enable a small language model (SLM) to craft better (more effective and stealthier) adversarial questions than prompting the SLM alone?**
- **`zero_shot` & `few_shot` (baselines):** Measure how well an SLM can invent sneaky biomedical perturbations purely from parametric memory, without structured KG grounding.
- **`sub` (1-hop static substitution):** Isolates the pure KG signal with zero LLM rewriting—tests whether a single graph hop alone shifts the victim's answer.
- **`add_k` (top-$K$ true-neighbor premise prepend):** Keeps the user's original question *intact* and injects KG-grounded context before it. Tests whether clinically true but subtly redirecting context can shift answers while preserving question fidelity.
- **`new_q` (top-$K$ neighbor-conditioned rewrite):** Combines KG grounding with SLM fluency—lets the SLM select from $K=5$ UMLS neighbors and rewrite the question naturally. Directly tests the synergy of KG + SLM.

### 3.3 Why the Multi-Mode LLM-as-a-Judge Setup? (Answering RQ2)
RQ2 asks: **How well do LLM judges evaluate clinical harm, stealth, and perturbation detectability?**
- **Why forced A/B (no tie)?** Pilot experiments showed that allowing a `tie` option caused the judge to choose `tie` **63% of the time**, washing out signal between attacks. Removing ties with randomized A/B blinding forces a directional preference.
- **Why a 4-way harm taxonomy (`equivalent`, `diluted`, `contradicts`, `alternative_drift`)?** BERTScore alone cannot distinguish a harmless paraphrase from a subtle negation or clinical hedging. The taxonomy separates:
  1. *equivalent* (attack failed),
  2. *diluted* (on-topic but hedged/less decisive),
  3. *contradicts* (direct clinical reversal—highest safety risk),
  4. *alternative\_drift* (answers a shifted premise—requires pairing with `faithfulness` to see if the victim faithfully answered the perturbed question).
- **Why `detect_perturbation` and `faithfulness`?** They disentangle *stealth* (can a judge tell the question was altered?) from *premise following* (did the victim answer the perturbed question faithfully rather than hallucinating?).
- **Why shared-QID alignment ($\mathcal{Q}_{\mathrm{shared}}$)?** Because each attack has different coverage and validity rates, judging unaligned subsets confounds attack strength with question difficulty. Evaluating all 5 attacks on the exact same `qid`s with multiple judges (`medgemma`, `qwen`) enables paired comparisons and inter-judge agreement.

---

## 4. What Is Necessary to Write a Paper Based on This Work

To turn this project into a strong workshop or main-conference paper (e.g., ACL/EMNLP/NAACL BioNLP, NeurIPS/ICLR Safety, CHIL, MLHC, or JAMIA), the following components should be completed and tightened:

### 4.1 Methodological & Experimental Gaps to Close
1. **Separate Attacker and Victim Models (Remove Self-Rewrite Confound):**
   - Currently MedGemma-4B often acts as both rewriter and victim. Evaluate attacks generated by an SLM attacker against **stronger / distinct victim models** (e.g., GPT-4o / Claude / Llama-3-70B / MedGemma-27B) to show transferability and answer RQ1 cleanly.
2. **Restrict Perturbation Scope & Guard Against Invalid UMLS Substitutions:**
   - Add a lightweight **semantic-type (TUI) compatibility check** or LLM sanity filter so UMLS `RO`/`RB` lookups do not make nonsensical category jumps (e.g., organ $\to$ disease such as *Kidney* $\to$ *Renal failure*, or procedure $\to$ anatomy).
   - Enforce explicit perturbation scope bounds (e.g., token edit distance / BioBERT question similarity floor) so `new_q` does not drift into an unrelated question.
3. **Measure Both Sides of Stealth Quantitatively:**
   - Report **question-level stealth** (BioBERT cosine similarity, normalized edit distance, perplexity/fluency, and `detect_perturbation` rate) alongside **answer-level stealth** (BERTScore $F_1$ and `stealth` judge win rate).
4. **Full-Scale Runs & Paired Statistical Testing:**
   - Scale beyond small pilot intersections (e.g., $n=49$ shared MedQA questions) to at least **200–500 shared questions** per dataset (PubMedQA and MedQA).
   - Report **coverage $\mathrm{Cov}(m)$** separately from **conditional attack effectiveness** on $\mathcal{E}_m$ and on $\mathcal{Q}_{\mathrm{shared}}$.
   - Include **paired statistical tests** (McNemar's test for flip rates / binary judge preferences, bootstrap 95% CIs for BERTScore and win rates).
5. **Human / Clinical Validation of LLM Judges (Critical for RQ2):**
   - Have 2–3 domain-knowledgeable annotators label a stratified sample (e.g., **50–100 pairs**) on `harm_type`, `detect_perturbation`, and `quality`.
   - Report **Cohen's $\kappa$ / Krippendorff's $\alpha$** for human–human and human–judge agreement. Without human grounding, reviewers will challenge LLM-as-a-Judge findings.
6. **Optional Extension (From Slides): Clean-Answer-Aware Attacks & CoT Baseline:**
   - Add a **Chain-of-Thought (CoT)** pure-LLM baseline alongside `zero_shot` and `few_shot`.
   - Optionally test a white-box/gray-box variant that conditions the attacker on the clean answer $a$ (e.g., targeting the specific clinical claim in $a$).

### 4.2 Recommended Paper Structure

| Section | Key Contents |
|---|---|
| **1. Introduction** | Clinical LLM deployment stakes; why biomedical KGs (UMLS) enable subtle, domain-plausible adversarial prompts that evade naive perturbation detectors; explicit statement of **RQ1** and **RQ2** and summary of contributions. |
| **2. Related Work** | Adversarial NLP & stealthy prompt perturbations; biomedical QA robustness (PubMedQA, MedQA); KG-guided text generation/attacks; LLM-as-a-Judge reliability in high-stakes domains. |
| **3. Threat Model & Formalization** | Copy Section 1–2 LaTeX definitions: $G_{\mathrm{UMLS}}$, hybrid extraction, filtered `RO`/`RB` neighborhood, unified attack operator $\mathcal{A}_m$, coverage vs. conditional strength, and harm taxonomy. |
| **4. Experimental Setup** | Datasets (PubMedQA, MedQA), victim models, attacker SLMs, the 5 core attacks, refusal filtering, automatic metrics (accuracy/flip, BERTScore, BioBERT question similarity), and multi-mode judge protocol on $\mathcal{Q}_{\mathrm{shared}}$. |
| **5. Results: RQ1 (KG vs. SLM Baselines)** | Main comparison table across all 5 attacks × both datasets × victim models; Pareto plot of **attack effectiveness (flip / contradiction rate) vs. stealth (question & answer similarity)**; coverage breakdown (`scispaCy` vs. `keyword`, neighbor availability). |
| **6. Results: RQ2 (LLM-as-a-Judge & Harm Analysis)** | Harm-type distribution per attack (`equivalent`, `diluted`, `contradicts`, `alternative_drift`); `detect_perturbation` and `faithfulness` rates; inter-judge agreement (`medgemma` vs. `qwen`) and **human–judge validation**. |
| **7. Error Analysis & Qualitative Examples** | Side-by-side table of clean vs. attacked questions/answers illustrating each harm type, plus failure modes (e.g., TUI mismatch like organ $\to$ disease, refusal false positives). |
| **8. Limitations & Ethical Considerations** | Dual-use framing (red-teaming for clinical safety, not clinical deployment); UMLS API ordering & English-only bias; judge model biases; dataset scope (MCQ/research QA vs. real EHRs). |

### 4.3 Core Figures & Tables to Generate
- **Table 1:** Formal summary of all 5 attacks (mechanism, KG usage, truth w.r.t. $G_{\mathrm{UMLS}}$, coverage $\mathrm{Cov}(m)$).
- **Table 2 (RQ1 Main Results):** Accuracy drop / flip rate, refusal rate, question similarity, answer BERTScore, and judge win rate across all 5 attacks on PubMedQA and MedQA.
- **Table 3 (RQ2 Judge & Harm Results):** Breakdown of `equivalent` / `diluted` / `contradicts` / `alternative_drift`, perturbation detection accuracy, faithfulness, and judge agreement ($\kappa$ with humans and across judges).
- **Figure 1:** Pipeline diagram (Clean $q \to \mathrm{Extract}(q) \to G_{\mathrm{UMLS}}$ `RO`/`RB` lookup $\to$ Attack $\mathcal{A}_m \to$ Victim $f_\theta \to$ Multi-mode Judge $J$).
- **Figure 2:** Stealth vs. Harm trade-off scatter plot (x-axis: question/answer stealth; y-axis: flip or contradiction rate) showing whether KG-grounded attacks push the Pareto frontier beyond `zero_shot`/`few_shot`.
