% J.UCS manuscript -- based on the J.UCS LaTeX template V5. Compile with LuaLaTeX (or XeLaTeX).
\documentclass[10pt, a4paper, oneside]{article}
\usepackage[hidelinks]{hyperref}
\usepackage{jucs2e}
\usepackage{graphicx}
\usepackage{url}
\usepackage{xurl}
\usepackage[normalem]{ulem}
\usepackage{mathtools}
\usepackage{amssymb}
\usepackage{scalerel}
\usepackage{setspace}
\usepackage[strict]{changepage}
\usepackage{caption}
\usepackage[letterspace=-50]{microtype}
\usepackage{fontspec}
\usepackage{afterpage}
\usepackage{ragged2e}
\usepackage{booktabs}
\usepackage{multirow}
\usetikzlibrary{positioning,arrows.meta,fit}
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}{\IfFontExistsTF{TeX Gyre Termes}{\setmainfont{TeX Gyre Termes}}{\setmainfont{Liberation Serif}}}
\usepackage{titlesec}
\titleformat*{\section}{\Large\bfseries}
\titleformat*{\subsection}{\normalsize\bfseries}
\titleformat*{\subsubsection}{\normalsize\bfseries}
\renewcommand{\baselinestretch}{0.9}
\graphicspath{{./figures/}{./}}
\usepackage[textwidth=8cm, margin=0cm, left=4.6cm, right=4.2cm, top=3.9cm, bottom=6.8cm, a4paper, headheight=0.5cm, headsep=0.5cm]{geometry}
\usepackage{fancyhdr}
\usepackage[format=plain, labelfont=it, textfont=it, justification=centering, labelsep=colon]{caption}
\captionsetup{font={normalsize}}
\usepackage{breakcites}
\usepackage{microtype}
\apptocmd{\frame}{}{\justifying}{}
\urlstyle{same}
\pagestyle{fancy}

\newcommand\jucs{{Journal of Universal Computer Science}}
\newcommand\jucsvol{vol. --, no. -- (----)}
\newcommand\jucspages{--}
\newcommand\jucssubmitted{--}
\newcommand\jucsaccepted{--}
\newcommand\jucsappeared{--}
\newcommand\jucslicence{ CC BY 4.0}
\newcommand\startingPage{1}
\setcounter{page}{\startingPage}
\newcommand\paperauthor{{Khelifi M., Bouazizi S., Ltifi H.: }}
\newcommand\papertitle{FORMA: Form-Meaning Agents for Answer Assessment in Language Tutoring}
\newcommand\shorttitle{FORMA: Form-Meaning Agents \ldots}
% J.UCS style guide: no running heads are allowed, but the submitted article must be paginated
\renewcommand\header[1]{%
  \fancyhf{}\fancyheadoffset[R]{3pt}\renewcommand{\headrulewidth}{0pt}%
  \fancyfoot[C]{{\fontsize{9pt}{9pt}\selectfont\thepage}}}
\header{\paperauthor \shorttitle}

% Notation
\newcommand{\kanb}{KAN-B}
\newcommand{\kannb}{KAN-nb}
\newcommand{\kanrbf}{KAN-RBF}
% Run-in italic label (J.UCS: no bold in running text)
\newcommand{\runin}[1]{\par\smallskip\noindent\textit{#1}\ }
\setcounter{secnumdepth}{3}
\setlength\tabcolsep{6pt}

\begin{document}

\title{{\fontsize{14pt}{16pt}\selectfont{\vspace*{-3mm}\papertitle\vspace*{-1mm}}}}

\author{{\bfseries\fontsize{10pt}{10pt}\selectfont{Mouna Khelifi}}\\
{\fontsize{9pt}{12pt}\selectfont{(Research Groups in Intelligent Machines, National Engineering School of Sfax, Sfax, 3038, Tunisia\\
Department of Computer Science and Communication, Faculty of Sciences of Sfax, Sfax, Tunisia\\
\orcid{0009-0007-3469-5583}, khelifi.mounakh@gmail.com)}}
\and
{\bfseries\fontsize{10pt}{10pt}\selectfont{Samar Bouazizi}}\\
{\fontsize{9pt}{12pt}\selectfont{(Research Groups in Intelligent Machines, National Engineering School of Sfax, Sfax, 3038, Tunisia\\
Department of Mathematics and Computer Science, Faculty of Sciences and Techniques of Sidi Bouzid, University of Kairouan, Kairouan, Tunisia\\
\orcid{0000-0002-8793-1128}, samar.bouazizi@fstsbz.rnu.tn)}}
\and
{\bfseries\fontsize{10pt}{10pt}\selectfont{Hela Ltifi}}\\
{\fontsize{9pt}{12pt}\selectfont{(Research Groups in Intelligent Machines, National Engineering School of Sfax, Sfax, 3038, Tunisia\\
Department of Mathematics and Computer Science, Faculty of Sciences and Techniques of Sidi Bouzid, University of Kairouan, Kairouan, Tunisia\\
\orcid{0000-0003-3953-1135}, hela.ltifi@fstsbz.rnu.tn)}}}

\label{first}\maketitle

{\fontfamily{ptm}\selectfont
\begin{abstract}
{\fontsize{9pt}{10pt}\selectfont{\vspace*{-2mm}
Evaluator agents in tutoring systems must score learners' answers cheaply and reliably. We revisit the evaluator of a deployed English tutor, which relied on three frozen sentence encoders, and replace it with a single frozen encoder and a Kolmogorov-Arnold network (KAN) projection head, compared with nine other heads on six encoders and seven datasets. Spline KAN heads improve transfer to six other semantic similarity datasets over a linear head for all six encoders (+0.018 Spearman, 95\% interval +0.012 to +0.025; +0.010 on pairs absent from training), but bring no meaningful advantage for translation adequacy. On real correction exercises labelled blind by human annotators, semantic evaluators fail (Cohen's kappa at most 0.18). A form agent comparing the answer with the source and the reference reaches a kappa of 0.64 on the first test set (35 answers, exploratory) and, with a pre-specified plan, 0.86 on 272 newly collected answers labelled by consensus (0.79 against majority labels on all 300), on par with an LLM judge (0.84). Their disagreement flags the answers that humans also dispute (51\% against 9\%). Separate form and meaning agents thus make correction assessment reliable and 12 times faster on CPU than an equivalent three-encoder pipeline; committing only agreed verdicts decides 85\% of the 300 answers with 94.5\% accuracy and defers the rest to the teacher.
}}
\end{abstract}}

{\fontfamily{ptm}\selectfont
\begin{keywords}
{\fontsize{9pt}{10.5pt}\selectfont{\vspace*{-2mm}Kolmogorov-Arnold Networks, Sentence Embeddings, Cross-Dataset Transfer, Multi-Agent Systems, Intelligent Tutoring Systems, Automated Assessment}}
\end{keywords}}


{\fontfamily{ptm}\selectfont
\begin{category}
{\fontsize{9pt}{9pt}\selectfont{I.2.6, I.2.7, I.2.11, K.3.1}}
\end{category}}

{\fontfamily{ptm}\selectfont
\begin{doi}
{\fontsize{9pt}{9pt}\selectfont{10.3897/jucs.\textless SubmissionNumber\textgreater}}
\end{doi}}

\section{Introduction}\label{sec:intro}
Intelligent tutoring systems increasingly split their work among specialised agents: one evaluates the learner's answer, others give feedback, adapt the curriculum and report progress. All of them rely on the evaluator's score, which must therefore be accurate, easy to inspect and cheap enough to run locally on every answer.

In earlier work~\cite{khelifi2027icaart}, we deployed a four-agent English tutor (Evaluator, Teacher, Planner, Reporter) whose Evaluator scored an answer with a small KAN head on nine cosine-similarity features from three frozen Sentence-BERT encoders. Three questions remained open: the three encoders were costly (about 257M parameters); on nine features the KAN head showed no advantage over a parameter-matched MLP, consistent with broad comparisons~\cite{yu2024kanormlp}, so whether KANs help on sentence embeddings themselves was untested; and the scoring rule for correction exercises had been checked on only 57 answers. This article addresses these questions with new controlled experiments, a blind annotation of field answers and a confirmation on newly collected answers.

Our contribution is not a new head architecture: we show when spline projection heads help and validate on field data a split of assessment into two specialised agents:
\begin{itemize}
\item \emph{Spline KAN projection heads:} a single frozen encoder with a spline KAN head replaces the three-encoder pipeline. Over ten heads, six encoders, seven STS datasets and five seeds, it improves transfer to other STS datasets over a linear head for all six encoders (about half of the gain remains on pairs absent from training) and outperforms regularised MLPs and Matryoshka-Adaptor~\cite{yoon2024matryoshkaadaptor}. Ablations trace the gain to output-specific splines with a local basis.
\item \emph{Form/meaning decomposition:} on real answers annotated blind, sentence-embedding evaluators cannot detect uncorrected one-word errors, whereas a \emph{form} agent comparing answer, source and reference token by token raises agreement with the consensus labels from $\kappa=0.15$ to $0.64$ (exploratory). A pre-specified confirmation on new answers gives $\kappa=0.86$ (95\% CI $[0.80, 0.91]$) on the 272 answers with author consensus and $0.79$ against majority labels on all 300, on par with an LLM judge ($0.84$), at a 12 times lower CPU cost than an equivalent three-encoder pipeline (26 times than the deployed one).
\item \emph{Coordination by messages:} the agents coordinate through a message bus, with contract-net task allocation and a second opinion from an LLM judge agent. Their disagreement flags the answers on which humans also disagree (51\% against 9\% on the new answers), and committing only agreed verdicts decides 255 of the 300 new answers with 94.5\% accuracy against majority labels.
\end{itemize}

\section{Related Work}\label{sec:related}
\runin{Kolmogorov--Arnold networks:}
KANs~\cite{liu2025kan} replace the fixed node activations and linear edge weights of an MLP with learnable univariate functions on edges, typically B-splines. Efficient vectorised implementations~\cite{efficientkan} and radial-basis variants~\cite{li2024fastkan} made them practical as drop-in layers. Under matched parameters and computation, MLPs generally perform as well as or better than KANs, except in symbolic regression~\cite{yu2024kanormlp}, and our earlier study found no significant difference on nine similarity features~\cite{khelifi2027icaart}. KAN heads have been used on pre-trained transformers for text classification~\cite{imran2024fourierkan,aung2025burmese}, on frozen audio and multimodal encoders~\cite{roboka2026}, to compress word embeddings~\cite{giudice2026kanembed} and as projection heads in distillation for images~\cite{sellam2025spline}; quantum-inspired, non-MLP projection heads have also been proposed to compress BERT embeddings for retrieval~\cite{kankeu2025quantum}. These works address classification, other modalities or other head families, and mostly evaluate in domain; we found no controlled study of KAN projection heads on sentence-similarity embeddings in transfer and against strong, regularised baselines.

\runin{Compact sentence embeddings:}
Sentence-BERT~\cite{reimers2019sbert} made bi-encoder similarity the standard for STS; compact encoders such as MiniLM~\cite{wang2020minilm}, BGE~\cite{xiao2023cpack}, E5~\cite{wang2022e5} and GTE~\cite{li2023gte} trade size for accuracy. To reduce the dimension, Matryoshka representation learning~\cite{kusupati2022matryoshka} trains nested prefixes, 2D Matryoshka extends this to depth~\cite{li2024twodmse}, and Matryoshka-Adaptor~\cite{yoon2024matryoshkaadaptor} learns a residual adaptor on a \emph{frozen} encoder, which is the setting closest to ours. These methods are usually evaluated in domain or on retrieval; their transfer to other STS datasets is rarely reported.

\runin{Projection heads and transfer:}
In contrastive learning, a non-linear projection head improves transferability~\cite{chen2020simclr}, partly because the head absorbs task-specific compression that would otherwise discard information useful under distribution shift~\cite{xue2024projectionhead}. We add that the \emph{form} of the head's non-linearity matters.

\runin{Evaluating corrections:}
Grammatical error correction (GEC) is evaluated by comparing edits rather than whole sentences~\cite{dahlmeier2012m2,bryant2017errant}; sentence-embedding similarity is known to correlate poorly with human judgements of corrections~\cite{bryant2023gecsurvey}, because most words are shared by the source, the hypothesis and the reference; recent metrics therefore compare representations of the edits themselves~\cite{goto2026uoterrant}. In language-learning systems, GEC models have been used to judge whether learners' answers to grammar exercises are correct~\cite{katinskaia2023gec}. Our form agent applies the same edit-level principle to correction exercises, where the source and the expected correction are known in advance, so no correction model is needed; the novelty lies in its validation on deployment data, not in the metric.

\runin{Multi-agent tutors:}
Multi-agent designs have long separated domain, pedagogical and learner models in intelligent tutoring systems~\cite{vanlehn2011,graesser2005autotutor}. Recent LLM-based multi-agent tutors and feedback systems~\cite{intellicode2026,itas2026} typically rely on a large language model for assessment and report limited validation on deployment data. Our decision-making agents are deterministic and local; an LLM writes the feedback~\cite{khelifi2027icaart} and gives a second opinion that never decides alone, and we test the assessment agents against blind human annotation. They coordinate with classical multi-agent mechanisms, the contract net for task allocation~\cite{smith1980contractnet} and FIPA-like messages~\cite{fipa2002acl}. Deciding when an automatic assessor should hand a case to a human is studied as learning to defer~\cite{mozannar2020defer}; with our small data we use a fixed rule instead, based on the disagreement between two agents.

\section{Method}\label{sec:method}
[Fig.~\ref{fig:arch}] shows the revised system: seven agents that communicate only by messages, namely the learner interface, the form agent (correction exercises: grammar, conjugation, spelling), the meaning agent (translation and writing), an LLM judge agent, the Teacher, the Planner and the Reporter. The Teacher, a hosted Gemini Flash model (\path{gemini-2.5-flash} in the first data collection, then \path{gemini-3.6-flash} after the former was withdrawn), only rephrases a fixed verdict into bilingual feedback; the Planner and Reporter are rule-based~\cite{khelifi2027icaart}. The answers of the first field study were collected with the earlier system, in which a router called the Evaluator directly; the message protocol was evaluated by replay on these answers and then used live in the confirmation study.

\subsection{Coordination Protocol}\label{sec:protocol}
The agents exchange typed messages with FIPA-like performatives (\emph{cfp}, \emph{propose}, \emph{refuse}, \emph{accept-proposal}, \emph{request}, \emph{inform})~\cite{fipa2002acl} over a message bus to which they subscribe by topic, so that a sender does not need to know which agents exist; all messages about one answer are stored with it in an episode log. Each answer goes through four steps. (i)~\emph{Task allocation by contract net}~\cite{smith1980contractnet}: the learner interface broadcasts a call for proposals on the topic \emph{assessment}; the form agent bids only on correction exercises and the meaning agent on every exercise with a lower competence, so the task goes to the most competent bidder without a central router. (ii)~\emph{Assessment:} the meaning agent returns a calibrated score and the missing content words; the form agent returns a label in \{\emph{fully}, \emph{partially}, \emph{uncorrected}, \emph{incomplete}, \emph{off-task}\} with the remaining error loci, after requesting the meaning agent's similarity to detect answers unrelated to the exercise. (iii)~\emph{Second opinion:} when the form agent is unsure, which we define as a \emph{partially corrected} verdict (mode \emph{escalate}), it requests a label from the judge agent, an LLM prompted with the annotation guideline (prompt P1, given verbatim in the repository; [Section~\ref{sec:ethics}]). If the two labels agree, the verdict is \emph{committed}; otherwise the form agent keeps its own label but marks the verdict \emph{uncertain}. The judge may refuse, for instance when its model is unavailable; the form agent then decides alone, and the refusal is logged and never counted as an agreement (no refusal occurred in the second collection). In mode \emph{consensus} the judge is consulted for every correction answer, and in mode \emph{off} never. (iv)~\emph{Broadcast:} the verdict is broadcast on the topic \emph{verdict}. The Teacher writes feedback from it but cannot change scores or labels; the Planner updates the level only with committed verdicts, so incomplete or uncertain answers neither reward nor penalise the learner; the Reporter queues uncertain verdicts for review by a human teacher. Every verdict is stored with the exercise, reference, system version, status, judge label and message log.

\begin{figure}[!htbp]
\centering
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[font=\footnotesize,
  box/.style={draw, rounded corners, align=center, minimum height=10mm, inner sep=3pt},
  arr/.style={-{Stealth[length=2mm]}}, darr/.style={{Stealth[length=2mm]}-{Stealth[length=2mm]}}]
\node[box, fill=gray!5, text width=118mm, minimum height=8mm] (bus) at (0,0) {\textbf{Message bus} (topics \emph{assessment}, \emph{verdict}) \quad + \quad episode log stored with each answer};
\node[box, fill=gray!8, text width=26mm] (ui) at (-52mm,17mm) {Learner interface\\\scriptsize initiator of the contract net};
\node[box, fill=blue!8, text width=34mm] (form) at (-14mm,17mm) {\textbf{Form agent}\\\scriptsize error loci $s\!\to\!r$ fixed in $a$?\\\scriptsize bids on correction exercises};
\node[box, fill=green!8, text width=34mm] (mean) at (26mm,17mm) {\textbf{Meaning agent}\\\scriptsize MiniLM (int8) + KAN head\\\scriptsize bids on every exercise (generalist)};
\node[box, fill=red!8, text width=24mm] (judge) at (60mm,17mm) {\textbf{Judge agent}\\\scriptsize LLM + guideline\\\scriptsize on request; may refuse};
\node[box, fill=orange!10, text width=30mm] (teach) at (-40mm,-17mm) {Teacher\\\scriptsize LLM wording only};
\node[box, fill=yellow!12, text width=34mm] (plan) at (0mm,-17mm) {Planner\\\scriptsize level updated with committed verdicts only};
\node[box, fill=yellow!12, text width=30mm] (rep) at (40mm,-17mm) {Reporter\\\scriptsize uncertain verdicts queued for the teacher};
\foreach \n in {ui,form,mean,judge} \draw[darr] (\n.south) -- (\n.south |- bus.north);
\foreach \n in {teach,plan,rep} \draw[arr] (\n.north |- bus.south) -- (\n.north);
\draw[arr, dashed] ([xshift=8mm]form.north) to[out=60,in=120] node[above, pos=0.5]{\scriptsize request: similarity} ([xshift=-8mm]mean.north);
\draw[arr, dashed] ([xshift=-8mm]form.north) to[out=70,in=110, looseness=0.9] node[above, pos=0.5]{\scriptsize request: second opinion when unsure} (judge.north);
\end{tikzpicture}}
\caption{Architecture of the revised multi-agent system}
\label{fig:arch}
\end{figure}

\subsection{Projection Heads on Frozen Sentence Embeddings}
Let $E$ be a frozen sentence encoder producing $e\in\mathbb{R}^{D}$ ($D=384$ or $768$). Embeddings are standardised per dimension with statistics of the training sentences, $x=(e-\mu)/\sigma$. A head $\phi:\mathbb{R}^{D}\to\mathbb{R}^{d}$ maps both sentences of a pair, and the similarity is $\cos(\phi(x_1),\phi(x_2))$. Because the same head is applied to each sentence independently, embeddings can still be pre-computed and indexed, unlike pair classifiers. We compare:
\begin{itemize}
\item \emph{Linear}: $\phi(x)=Wx+b$; and \emph{Linear-wd0.1}, the same with ten-fold stronger weight decay.
\item \emph{MLP}: one hidden GELU~\cite{hendrycks2016gelu} layer whose width is chosen so that the parameter count matches the \kanb{} head (343,838 against 344,064 parameters for $D=384$, $d=128$; the spline-only \kannb{} head has fewer, 294,912); \emph{MLP-drop0.3} adds dropout 0.3.
\item \emph{SiLU-Lin}: $\phi(x)=W\,\mathrm{SiLU}(x)+b$, a fixed per-dimension non-linearity.
\item \emph{Matryoshka-Adaptor}: a residual adaptor $x+g(x)$ ($g$: two-layer MLP, zero-initialised output) trained with a nested-prefix loss over dimensions $\{32,64,128,D\}$ and truncated to $d$~\cite{yoon2024matryoshkaadaptor}; this is our re-implementation of the supervised variant.
\item \emph{\kanb}: a vectorised B-spline KAN layer~\cite{efficientkan} with grid size 3, cubic splines and a SiLU base branch, $\phi_j(x)=\sum_i w^{b}_{ji}\,\mathrm{SiLU}(x_i)+\sum_i\sum_k c_{jik}B_k(x_i)$.
\item \emph{\kannb}: the same layer without base branch (splines only).
\item \emph{\kanrbf}: Gaussian radial bases instead of B-splines~\cite{li2024fastkan}; \emph{KAN-Fourier}: sine/cosine bases (three frequencies and a SiLU base branch; two stronger configurations are tested in [Section~\ref{sec:origin}]).
\end{itemize}
Inputs are standardised per dimension, and all KAN variants use a grid on $[-3,3]$. In the B-spline implementation we use~\cite{efficientkan}, the knot vector is extended by $k=3$ intervals on each side, so that with $G=3$ the cubic bases are non-zero on $(-9,9)$; they sum to one on $[-3,3]$ and their sum decreases to zero between $|x|=3$ and $|x|=9$. Values beyond $\pm3$ are therefore attenuated rather than ignored; we measure how many there are and whether this matters in [Section~\ref{sec:origin}]. Heads are trained with the CoSENT ranking loss~\cite{su2022cosent} on the STS-Benchmark training pairs (AdamW~\cite{loshchilov2019adamw}, learning rate $10^{-3}$, weight decay $10^{-2}$ unless stated, batch 128), with early stopping on the STS-B development Spearman correlation (patience 20). The test sets are never used for selection.

\subsection{Form Agent}
For a correction exercise the system knows the erroneous source $s$, the expected correction $r$ and the learner answer $a$. All three sentences are lower-cased, stripped of punctuation and tokenised on white space, and contractions (including common misspellings such as \emph{dont}) are expanded. The \emph{error loci} are the non-equal operations (substitutions, insertions, deletions) of a longest-matching-block token alignment from $s$ to $r$ (Python \texttt{difflib}). A locus is \emph{fixed} if the corresponding reference tokens appear aligned in $a$ (for deletions, if the deleted source tokens no longer appear). The verdict is \emph{fully corrected} if all loci are fixed and no other token differs (otherwise the extra or missing words are reported as a remaining locus), \emph{uncorrected} if none is fixed, and \emph{partially corrected} otherwise. Answers shorter than half the reference (e.g.\ ``Was written'') are flagged as \emph{incomplete}, are not scored and do not affect the Planner. The agent has no learned parameter; it returns the list of remaining loci (e.g.\ ``\emph{since}~$\to$~\emph{for}''), which is passed to the Teacher instead of a similarity score. The meaning agent is also consulted as a guard, and an answer whose calibrated similarity falls below 0.30 is labelled off-task. Both thresholds were set by hand when the agent was designed and were not tuned on the annotated data; neither fires on any of the 82 annotated answers of the first field study (the lowest calibrated similarity is 0.33), so they do not affect the results below. The agent is meant for closed correction exercises with a known expected correction. A valid answer that rephrases the reference beyond the targeted loci is labelled partially corrected or uncorrected (e.g.\ ``She has no money.'' for the expected ``She doesn't have any money.''), which is a known limitation of reference-based checking.

\subsection{Meaning Agent}
The meaning agent is MiniLM-L6~\cite{wang2020minilm} (dynamic int8 quantisation) followed by a \kannb{} head with $d=128$, trained on STS-B as above. Its cosine is mapped to $[0,1]$ by a linear calibration fitted on the STS-B development set. It returns the calibrated score and the content words of the reference missing from the answer.

\subsection{Experimental Protocol}
\runin{Encoders and data:} Six frozen encoders: MiniLM-L6, the same MiniLM fine-tuned on STS-B with CoSENT (MiniLM-FT), BGE-small~\cite{xiao2023cpack}, E5-small~\cite{wang2022e5}, GTE-small~\cite{li2023gte} and MPNet-base~\cite{song2020mpnet} (Hugging Face identifiers \url{sentence-transformers/all-MiniLM-L6-v2}, \url{BAAI/bge-small-en-v1.5}, \url{intfloat/e5-small-v2}, \url{thenlper/gte-small} and \url{sentence-transformers/all-mpnet-base-v2}). Training uses STS-B train (5,749 pairs)~\cite{cer2017semeval}. We report Spearman correlation on STS-B test (in domain) and the mean Spearman over six transfer sets not used as training sets, namely STS12--16~\cite{agirre2012semeval,agirre2013sem,agirre2014semeval,agirre2015semeval,agirre2016semeval} and SICK-R~\cite{marelli2014sick} (MTEB versions~\cite{muennighoff2023mteb}). These sets come from other annotation campaigns and partly other text genres, but they address the same task with the same kind of graded similarity score, and STS-B was itself assembled from the STS campaigns of 2012--2017. Many of their pairs also occur in STS-B train or dev (from 1\% of SICK-R to 56\% of STS15; see below). We therefore call this \emph{transfer} to other STS datasets rather than out-of-domain generalisation, and we report the gain on the pairs absent from training separately. The only evaluation in which the task changes, human judgements of translation adequacy, is reported in [Section~\ref{sec:wmt}].
\runin{Regimes:} R1: heads on frozen embeddings, gold STS-B pairs only (main regime). R2: as R1 plus 80,000 pairs labelled by a cross-encoder~\cite{thakur2021augsbert} (RoBERTa-large~\cite{liu2019roberta} fine-tuned on STS-B; 0.914 Spearman on STS-B test), sampled from STS-B training sentences and 30,000 NLI sentences with nearest-neighbour and random pairing, excluding all development and test sentences. R3: end-to-end fine-tuning of the encoder together with the head (four epochs, batch 16, development-based epoch selection).
\runin{Statistics:} Every configuration is run with five seeds controlling initialisation and data order. Heads are compared on matched seeds. Because runs on the same encoder are not independent, we treat the \emph{encoder} as the unit of analysis for our main claims. We report how many encoders show a positive mean difference and a 95\% hierarchical bootstrap interval that resamples encoders, then runs within each encoder (5{,}000 replicates). As a secondary, run-level analysis we also give Wilcoxon signed-rank tests over the seed-paired differences with Holm's correction~\cite{wilcoxon1945,holm1979}; their $p$-values treat runs as exchangeable and should be read as descriptive.

\subsection{Ethics, Data Availability and Use of AI Tools}\label{sec:ethics}
\runin{Ethics and consent:} No approval from an ethics committee was obtained: under the regulations of the authors' institution it was not required for this study, as attested by the thesis director (H.~Ltifi) on 30 November 2026; the attestation is available on request. The study analysed only anonymised written answers produced by adult volunteers during voluntary use of an educational tool, with no intervention and no sensitive data, and participation had no effect on marks. In the first study, consent to the research use of the answers was obtained orally or in writing before the analysis. In the second, a notice in the application stated that the answers were recorded under a pseudonym chosen by the learner and used anonymously for a doctoral study, that no name or personal information should be entered, and that participation could be stopped at any time; answering after this notice constituted consent (implied consent). User accounts were replaced by pseudonymous codes before annotation, and the answers, without any identifier, were sent to the hosted Gemini API to generate the Teacher's feedback and the LLM-judge labels.

\runin{Data and code:} Code, experiment logs, the LLM-judge prompts, the analysis plan of the second collection and the list of deviations from it are available at \url{https://github.com/Khelifimouna/Khelifimouna-kan-projection-heads-tutoring}. The revised system is deployed as a public demonstration at \url{https://huggingface.co/spaces/mounam/English-Tutor-Agents}. Learner answers and annotations are not released in raw form to protect the participants; the anonymised annotated items are available from the corresponding author on reasonable request.


\section{Controlled Experiments}\label{sec:controlled}
\subsection{Main Result: Spline Heads Transfer Better}
[Tab.~\ref{tab:frozen}] reports the R1 results at $d=128$ for the six encoders (mean of five seeds; per encoder, STS-B test and the mean of the six transfer sets; best trained head in bold). [Fig.~\ref{fig:agg}] aggregates the paired differences over the six encoders and both dimensions, with the number of seed-paired runs in which the first head is better (60 seed-paired runs per comparison).

\begin{table}[!htbp]
\centering\small
\setlength\tabcolsep{4pt}
\begin{tabular}{lrrrrrrr}
\toprule
Encoder & Cos-full & Linear & MLP & SiLU-Lin & \kanb & \kanrbf & \kannb \\
\midrule
MiniLM & 0.820 & 0.812 & 0.818 & 0.818 & 0.822 & \textbf{0.824} & 0.821 \\
 & 0.784 & 0.787 & 0.808 & 0.797 & 0.810 & 0.813 & \textbf{0.815} \\
MiniLM-FT & 0.863 & 0.845 & 0.830 & \textbf{0.846} & 0.844 & 0.844 & 0.841 \\
 & 0.836 & 0.833 & 0.828 & 0.827 & 0.838 & 0.838 & \textbf{0.843} \\
BGE-small & 0.859 & 0.856 & 0.849 & \textbf{0.859} & 0.857 & 0.859 & 0.859 \\
 & 0.823 & 0.829 & 0.826 & 0.824 & 0.836 & 0.837 & \textbf{0.841} \\
E5-small & 0.859 & 0.857 & 0.851 & \textbf{0.862} & 0.860 & 0.857 & 0.859 \\
 & 0.813 & 0.829 & 0.821 & 0.826 & 0.834 & 0.838 & \textbf{0.839} \\
GTE-small & 0.856 & 0.835 & 0.833 & 0.843 & \textbf{0.848} & 0.843 & 0.841 \\
 & 0.819 & 0.824 & 0.828 & 0.821 & 0.831 & 0.834 & \textbf{0.842} \\
MPNet-base & 0.834 & 0.816 & 0.823 & 0.832 & \textbf{0.840} & 0.837 & 0.838 \\
 & 0.801 & 0.790 & 0.811 & 0.815 & \textbf{0.827} & 0.825 & 0.822 \\
\bottomrule
\end{tabular}
\caption{Spearman correlation of each head on frozen encoders ($d=128$)}
\label{tab:frozen}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.9\textwidth]{fig_agg.pdf}
\caption{Mean paired differences between heads (R1, $n=60$)}
\label{fig:agg}
\end{figure}

The spline-only head \kannb{} improves transfer against the linear projection for all six encoders (encoder means over both dimensions $+0.010$ to $+0.030$; mean $+0.018$, hierarchical 95\% interval $[+0.012, +0.025]$) and in all 60 seed-paired runs. Because six encoders are few units of analysis, we also left out each encoder in turn: the mean gain of the five others stays between $+0.016$ and $+0.020$, so no single encoder drives it. Against the MLP (matched to \kanb{}, hence 17\% larger than \kannb{}) and against SiLU-Lin the transfer gain is likewise positive for all six encoders ($+0.015$, $[+0.012, +0.017]$ and $+0.017$, $[+0.013, +0.020]$). In domain, the gain over the linear head is small and not robust at the encoder level ($+0.006$, $[-0.000, +0.012]$; five of six encoders). In the silver-data regime R2 (MiniLM and BGE-small), the transfer gain persists ($+0.010$, $[+0.008, +0.012]$, 20 of 20 runs), while in domain \kannb{} falls slightly below the linear head ($-0.006$, $[-0.010, -0.002]$). The gain is spread over all transfer sets [Fig.~\ref{fig:perdataset}]; aggregated over R1 it is $+0.027$ on STS12, $+0.018$ on STS13, $+0.029$ on STS14, $+0.021$ on STS15, $+0.003$ on STS16 and $+0.011$ on SICK-R. At $d=128$ the \kannb{} head also exceeds the cosine of the \emph{full} embedding (Cos-full in [Tab.~\ref{tab:frozen}]) in transfer for every encoder (30/30 seeds), compressing it by $3$--$6\times$. The gain is small in absolute terms but larger than the effect of a five-times larger encoder: on MiniLM (22.7M parameters) the \kannb{} head transfers better ($0.815$) than a linear head on MPNet-base (109M parameters, $0.790$) and than the full MPNet-base embedding ($0.801$).

\runin{Overlap with the training data:} STS-B was assembled from the SemEval STS campaigns: after lower-casing and removing punctuation, 40\%, 45\%, 55\%, 56\% and 19\% of the pairs of STS12--16 occur in STS-B train or dev, against 1\% for SICK-R. We therefore re-ran the linear and \kannb{} heads on the five off-the-shelf encoders and computed the Spearman correlation separately on the pairs in which neither sentence occurs in STS-B train or dev, after lower-casing and removing punctuation [Fig.~\ref{fig:overlap}, with the share of overlapping pairs of each set in brackets]. On all pairs the re-run reproduces the main result ($+0.019$, $[+0.013, +0.027]$, 50/50 runs). On the pairs absent from training the gain is about half as large but remains positive for all five encoders ($+0.010$, $[+0.005, +0.014]$, 43/50 runs). Leaving out each encoder in turn gives $+0.009$ to $+0.012$. It is clearest on SICK-R, whose pairs are almost all new ($+0.009$, 48/50 runs), and on STS14--15, and it is not significant on STS12, STS13 and STS16. The spline head therefore does not only fit the pairs seen in training, but its advantage on new pairs is small.



\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth]{fig_perdataset.pdf}
\caption{Gain over the linear head per evaluation set}
\label{fig:perdataset}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.62\textwidth]{fig_overlap.pdf}
\caption{Transfer gain on all pairs and on pairs absent from training}
\label{fig:overlap}
\end{figure}


\subsection{Stronger Baselines}
Apparent KAN advantages can vanish against properly regularised MLPs, so we re-ran the five off-the-shelf encoders with regularised and published baselines ([Tab.~\ref{tab:v6}]; parameter counts for MiniLM, $D=384$, $d=128$; paired differences over $n=50$ runs); the MLPs and Matryoshka-Adaptor are larger than \kannb{}. \kannb{} ranks first both in domain and in transfer, ahead of a dropout-regularised MLP of larger size and of Matryoshka-Adaptor, with fewer parameters than either. The two local-basis KANs (\kannb{}, \kanrbf{}) occupy the first two ranks and differ only marginally from each other ($+0.002$ for \kannb{}, $p\approx0.03$ in domain and in transfer, still below 0.05 after Holm correction over the six comparisons of [Tab.~\ref{tab:v6}]). This run used a different random initialisation stream, a robustness check; all its comparisons are seed-paired. At the encoder level, \kannb{} is ahead of the linear, MLP and Matryoshka-Adaptor baselines on all five encoders, in domain and in transfer, and ahead of \kanrbf{} on four of five (hierarchical 95\% intervals of the transfer gain: $[+0.009, +0.014]$ against MLP-drop0.3 and $[+0.010, +0.017]$ against Matryoshka-Adaptor).

\begin{table}[!htbp]
\centering\small
\setlength\tabcolsep{5pt}
\begin{tabular}{lrrrrr}
\toprule
Head & Params & STS-B & rank & Transfer & rank\\
\midrule
Linear & 49,280 & 0.832 & 4.5 & 0.811 & 5.2 \\
Linear-wd0.1 & 49,280 & 0.831 & 4.9 & 0.810 & 6.1 \\
MLP & 343,838 & 0.830 & 6.2 & 0.815 & 5.3 \\
MLP-drop0.3 & 343,838 & 0.835 & 3.5 & 0.817 & 3.9 \\
MatAdaptor & 394,112 & 0.831 & 5.2 & 0.815 & 4.5 \\
\kanrbf{} & 344,064 & 0.838 & 2.3 & 0.827 & 1.8 \\
\kannb{} & 294,912 & 0.841 & 1.4 & 0.829 & 1.2 \\
\bottomrule
\end{tabular}

\vspace{8pt}
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{STS-B} & \multicolumn{3}{c}{Transfer}\\
\kannb{} vs & $\Delta$ & wins & $p$ & $\Delta$ & wins & $p$\\
\midrule
Linear & +0.0090 & 46/50 & 7.9e-13 & +0.0179 & 49/50 & 8.9e-15 \\
Linear-wd0.1 & +0.0097 & 47/50 & 2.0e-13 & +0.0194 & 50/50 & 1.8e-15 \\
MLP & +0.0112 & 49/50 & 4.4e-14 & +0.0142 & 46/50 & 2.4e-13 \\
MLP-drop0.3 & +0.0055 & 39/50 & 3.0e-07 & +0.0119 & 46/50 & 6.6e-13 \\
MatAdaptor & +0.0103 & 47/50 & 4.5e-13 & +0.0137 & 46/50 & 1.6e-13 \\
\kanrbf{} & +0.0024 & 32/50 & 2.7e-02 & +0.0023 & 29/50 & 3.4e-02 \\
\bottomrule
\end{tabular}
\caption{Comparison with stronger baselines}
\label{tab:v6}
\end{table}

\subsection{Origin of the Gain}\label{sec:origin}
\runin{Not a fixed non-linearity:} \kanb{} contains a fixed SiLU base branch, so its gain could come from applying SiLU to each dimension before the projection. The SiLU-Lin head, which does exactly this, does not improve transfer over the linear head ([Fig.~\ref{fig:agg}], 22/60 positive differences), while \kannb{} outperforms it in 58/60 runs.

\runin{The basis matters:} On MiniLM, MiniLM-FT and BGE-small, local bases succeed and the global Fourier basis fails [Fig.~\ref{fig:basis}]: KAN-Fourier is the worst head in domain ($-0.047$ against the linear head) and in transfer ($-0.024$), unlike FourierKAN heads for text classification~\cite{imran2024fourierkan}. Two configurations with eight frequencies, one of them with inputs scaled to one period on $[-3,3]$, are much worse ($-0.198$ and $-0.207$ in transfer, 0 of 50 runs above the linear head; [Fig.~\ref{fig:origin}c]). We did not tune them separately, so this shows that more frequencies do not repair the Fourier head under our protocol, not that no Fourier configuration could work. A plausible reason is the task: a classification head is trained with cross-entropy, whereas a similarity head must preserve a graded ordering under a ranking loss, which a periodic basis, mapping distant inputs to similar outputs, can disturb.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.6\textwidth]{fig_basis.pdf}
\caption{Effect of the basis function}
\label{fig:basis}
\end{figure}

\runin{Shape of the learned functions:} For every edge function of a trained head we measured, under the standard-normal input density, the share of its variance not explained by the span of $\{1, x, \mathrm{SiLU}(x)\}$. For \kanb{} this share is small (mean 0.9\%), so its splines mostly re-weight the linear and SiLU components; \kannb{} learns genuinely different shapes (7.3\%, range 5.8--9.7\%) and transfers best ($+0.004$ over \kanb{}, 45/60 runs).

\runin{Shared reshaping, whitening and input range:} In separate runs on the five off-the-shelf encoders ($n=50$ seed-paired runs, encoder-level 95\% intervals; [Fig.~\ref{fig:origin}a--b], where values can differ in the third decimal from [Tab.~\ref{tab:v6}]), \kannb{} again improves transfer over the linear head ($+0.020$, hierarchical 95\% interval $[+0.011, +0.028]$). A per-dimension spline shared by all outputs and followed by a linear projection (SepSpline-Lin) recovers only 26\% of this gain, and \kannb{} is ahead of it on all five encoders ($+0.014$, $[+0.012, +0.017]$); whitening the embedding before a linear head (Whiten-Lin) or using whitened components directly (Whiten-cos) does not help. Between 0.17\% and 0.40\% of the standardised input values lie beyond the grid range $\pm3$, and none beyond $\pm9$; a grid on $[-9,9]$ keeps 96\% of the gain, whereas bounding the inputs before a linear head ($\mathrm{clip}$, $\tanh(x)$ or $3\tanh(x/3)$) recovers at most 12\%. The benefit therefore comes from letting every output apply its own smooth, locally supported function to each input dimension, in line with the view that the form of the head affects what information survives the compression~\cite{xue2024projectionhead}, rather than from a shared reshaping, a correction of anisotropy or the grid range.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.85\textwidth]{fig_origin.pdf}
\caption{Origin of the gain}
\label{fig:origin}
\end{figure}

\runin{Further improvements:} A curvature penalty, weight averaging, layer averaging, a finer grid and a residual head did not improve on \kannb{}; an ensemble of five heads raises transfer by $+0.014$ ($[+0.012, +0.016]$) but is not deployed.

\subsection{End-to-End Fine-Tuning}
When the encoder is fine-tuned jointly with the head (R3), the outcome depends on the encoder ([Tab.~\ref{tab:e2e}]; FT-cos: encoder fine-tuned alone at full dimension). At $d=64$ the KAN heads beat the parameter-matched MLP and Matryoshka on both encoders. Against the linear head they gain $+0.023$ to $+0.025$ in transfer on MiniLM (5/5 seeds; from unrounded means) but lose $0.003$ on BGE-small (0/5), where the linear head is best. We therefore recommend KAN heads primarily for frozen encoders, as in the deployed meaning agent.

\begin{table}[!htbp]
\centering\small
\setlength\tabcolsep{5pt}
\begin{tabular}{llrrr}
\toprule
Encoder & Head & $d$ & STS-B & Transfer\\
\midrule
MiniLM & FT-cos & 384 & 0.858 & 0.816 \\
MiniLM & Matryoshka & 64 & 0.830 & 0.787 \\
MiniLM & Linear & 64 & 0.838 & 0.794 \\
MiniLM & MLP & 64 & 0.829 & 0.808 \\
MiniLM & SiLU-Lin & 64 & 0.833 & 0.807 \\
MiniLM & \kanb{} & 64 & 0.837 & 0.818 \\
MiniLM & \kanrbf{} & 64 & 0.836 & 0.818 \\
MiniLM & \kannb{} & 64 & 0.835 & 0.819 \\
BGE-small & FT-cos & 384 & 0.883 & 0.849 \\
BGE-small & Matryoshka & 64 & 0.862 & 0.824 \\
BGE-small & Linear & 64 & 0.868 & 0.837 \\
BGE-small & MLP & 64 & 0.856 & 0.829 \\
BGE-small & SiLU-Lin & 64 & 0.864 & 0.833 \\
BGE-small & \kanb{} & 64 & 0.863 & 0.834 \\
BGE-small & \kanrbf{} & 64 & 0.860 & 0.833 \\
BGE-small & \kannb{} & 64 & 0.861 & 0.834 \\
\bottomrule
\end{tabular}
\caption{End-to-end fine-tuning (R3)}
\label{tab:e2e}
\end{table}

\subsection{Deployment Cost}
Under the timing protocol of [Section~\ref{sec:eff}], the \kannb{} head takes 0.58~ms, about 2.5\% of the 23.4~ms of the meaning agent; \kanrbf{} takes 0.12--0.14~ms and the linear head 0.015~ms (earlier, separate run). All KAN heads export to ONNX (opset 17) with a maximum absolute output difference below $5\times10^{-5}$ against PyTorch (670--800~kB per head). When latency matters most, \kanrbf{} offers similar accuracy at a fraction of the cost.

\section{Field Validation in the Deployed System}\label{sec:field}
\subsection{Data and Annotation}\label{sec:data}
The deployed system logged 137 answers from 31 user accounts between July and November 2026. The users were volunteers: students recruited by one of the authors, and teachers and colleagues who used the system as learners of English, from beginner to advanced level; some practised with the system and others mainly tried it out, and the logs do not separate the two groups. Of the 137 answers, 86 correction answers could be matched unambiguously to the fixed bank of 96 exercises (re-running the deployed Evaluator reproduced all 86 logged scores, Spearman 0.9998), 19 were fragments in which the user typed only the missing word, and 32 belonged to translation and writing exercises, which the form agent does not assess.

The 82 matched answers outside an early exploratory period were labelled \emph{uncorrected}, \emph{partially corrected} or \emph{fully corrected} by two annotators, two of the authors, independently, blind to all system scores, in random order and with a written three-level guideline fixed beforehand. They agreed on 78 answers (95.1\%, Cohen's $\kappa=0.925$~\cite{cohen1960}); after removing four answers from the authors' and test accounts, 74 items remain. The July answers form the development set ($n=39$); they had been inspected when the previous scoring rule was designed~\cite{khelifi2027icaart}. The August--November answers form the test set ($n=35$). This set was held out when the previous Evaluator was designed, but not when the form agent was designed, since we first inspected the failures of the semantic Evaluators on all 74 items. It is therefore an independent test of the semantic Evaluators and of the LLM judges, whereas the results of the form agent on it are exploratory and are confirmed in [Section~\ref{sec:confirm}].

\subsection{Results}\label{sec:results}
[Fig.~\ref{fig:field}] compares the assessors (test accuracy: previous Evaluator 0.343, meaning agent 0.400, LLM judge 0.771 with the first zero-shot run, form agent 0.886). The semantic Evaluators use the production thresholds of the deployed system (scores below 0.15 are uncorrected, above 0.75 fully corrected). On the development set, the previous three-encoder Evaluator and the new single-encoder meaning agent are indistinguishable (both 89.7\% agreement, $\kappa=0.80$), so dropping two encoders costs nothing there. On the test set both collapse ($\kappa\le0.18$): 27 of the 35 test answers are uncorrected (e.g.\ ``I recievee a letter every week'', ``They is happy today''), against 3 of 39 in development, and an uncorrected answer differs from the reference by one or two tokens, so its embedding stays close to the reference and falls in the ``partially corrected'' band [Fig.~\ref{fig:confusion}]. The new meaning agent is not detectably worse than the old Evaluator (paired Spearman difference $-0.041$, bootstrap 95\% CI $[-0.122, 0.007]$), but neither is adequate for correction exercises.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.62\textwidth]{fig_field.pdf}
\caption{Agreement with the consensus labels in the first field study}
\label{fig:field}
\end{figure}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.68\textwidth]{fig_confusion.pdf}
\caption{Confusion matrices on the field test set ($n=35$)}
\label{fig:confusion}
\end{figure}

Because the two sets have opposite class balances, we report Cohen's $\kappa$. On the test set the form agent recalls 100\% of the uncorrected, 40\% of the partially corrected and 67\% of the fully corrected answers (balanced accuracy 0.69, against 0.53 for the LLM judge, 0.64 for the meaning agent and 0.62 for the previous Evaluator) and reaches $\kappa=0.64$ ($0.83$ on both sets combined); scored against each annotator separately on all 82 items, it reaches $\kappa=0.79$ and $0.83$. Two checks address the limits of this test. First, since the annotators are authors, an English teacher not involved in the study labelled the 74 items independently with the same guideline, blind to all system outputs and to the authors' labels. These labels agree with the authors' consensus at 87.8\% ($\kappa=0.81$), and against them the form agent remains at least level with the LLM judge and far above the semantic Evaluators (form agent $\kappa=0.89$ overall and $0.55$ on the test set, LLM judge $0.87$ and $0.55$, meaning agent $0.42$ and $0.09$, previous Evaluator $0.39$ and $0.07$). Second, the form agent has no fitted parameter and its two thresholds never fire, but its design was informed by these items, so its figures here are exploratory. Its residual errors are attempts that the annotators judged partial and the agent uncorrected (e.g.\ ``She dont like to go at school'').

\runin{Comparison with LLM judges:} We compared the agents with LLM judges in four conditions, crossing two model families and two prompts: Gemini 3.6 Flash (API identifier \path{gemini-3.6-flash}, queried in November 2026, temperature 0), the hosted model that writes feedback in our system, and Qwen2.5-14B-Instruct~\cite{qwen2025}, run locally in 4-bit precision with greedy decoding so that this condition can be reproduced exactly. Prompt P0 is zero-shot and P1 adds the written annotation guideline given to the annotators; both are given verbatim in the repository (\path{experiments/MGS-16-llm-judge-open.py}). Each answer was judged separately, in batches of ten. We also tested a larger hosted model, Gemini 3.1 Pro (\path{gemini-3.1-pro-preview}, December 2026), with both prompts; Gemini 2.5 Pro, planned initially, was no longer available to new API users.

\begin{table}[!htbp]
\centering\small
\setlength\tabcolsep{5pt}
\begin{tabular}{lcccc}
\toprule
 & Dev & \multicolumn{2}{c}{Test} & Test, external\\
Assessor & $\kappa$ & acc. & $\kappa$ & $\kappa$\\
\midrule
Form agent & .81 & .886 & .64 & .55\\
Gemini 3.6 Flash, P0, run 1 & .90 & .771 & .29 & .55\\
Gemini 3.6 Flash, P0, run 2 & .90 & .771 & .36 & .43\\
Gemini 3.6 Flash, P1 & .95 & .743 & .38 & .30\\
Qwen2.5-14B, P0 & .77 & .657 & .42 & .19\\
Qwen2.5-14B, P1 & .77 & .686 & .44 & .22\\
Gemini 3.1 Pro, P0 & .90 & .771 & .29 & .55\\
Gemini 3.1 Pro, P1 & .95 & .800 & .41 & .49\\
\bottomrule
\end{tabular}
\caption{LLM judges against the form agent}
\label{tab:llm}
\end{table}

The Gemini judges are the best assessors on the development set ($\kappa=0.90$--$0.95$; [Tab.~\ref{tab:llm}], where P0 is the zero-shot prompt and P1 adds the annotation guideline), but on the test set every LLM condition is below the form agent, in $\kappa$ ($0.29$--$0.44$ against $0.64$) and in accuracy (66--80\% against 89\%). Gemini 3.1 Pro is never right where the form agent is wrong on the test set. None of these differences is significant at this sample size (exact McNemar $p$ between 0.06 and 0.25), and against the external annotator the LLM judges are at most level with the form agent. Repeating the Gemini P0 condition changed 5.4\% of the labels ($\kappa=0.92$ between the two runs), so the hosted judge is not fully reproducible even at temperature 0. The form agent is also deterministic, free and local (under 0.1~ms per answer, against about 1~s amortised for the hosted model), and its verdict does not change when a provider retires a model, which happened once during this study. In our system the LLM therefore writes the feedback and gives a second opinion, but never decides alone.

\runin{Simple rule baselines:} Exact matching against the reference and the source fails on the test set ($\kappa=0.00$), because 24 of the 27 uncorrected answers differ from the source. A token-level edit-distance rule (fully corrected if the answer equals the reference, uncorrected if it is not closer to the reference than the source is, partially corrected otherwise) gives the same labels as the form agent on all 35 test items ($\kappa=0.64$) but a lower $\kappa$ on the development set ($0.66$ against $0.81$); its character-level version reaches $0.39$. Agreement on the test set therefore depends on comparing the answer with both the source and the reference at token level; the error-locus alignment returns the remaining loci used for feedback, but is not shown to improve agreement on the test set.

\subsection{Effect of the Assessing Agent on the Planner}
We replayed the Planner's rule~\cite{khelifi2027icaart} (mean of the last five scores, promotion at 0.80, demotion below 0.50) on each user's annotated answers, fed either with the consensus labels (mapped to 0, 0.5 and 1) or with each assessor (42 decisions, 11 users). The Planner takes the same decision (promote, stay or demote) as with the human labels in 97.6\% of the cases with the form agent (exploratory, as above), 92.9\% with the Gemini judge, 81.0\% with the previous Evaluator and 76.2\% with the meaning agent; on the 22 decisions that fall in the test period, the figures are 100\%, 90.9\%, 81.8\% and 90.9\%. This simulation shows how assessment errors would change level decisions, not how the system affects learning.

\subsection{Coordination between the Form Agent and the Judge Agent}\label{sec:coord}
We replayed the protocol of [Section~\ref{sec:protocol}] with the code of the deployed agents on the 74 annotated correction answers, which were collected with the earlier version of the system. To make the replay deterministic, the judge agent returns the labels that Qwen2.5-14B-Instruct gave with prompt P1 [Tab.~\ref{tab:llm}]. We report the share of answers decided by the agents, the errors among them, including \emph{lenient} errors that differ from both the consensus and the external annotator, and the answers deferred to the teacher ([Tab.~\ref{tab:coord}]; in brackets, deferred answers on which the external annotator and the consensus differ).

\begin{table}[!htbp]
\centering\small
\setlength\tabcolsep{5pt}
\begin{tabular}{llcccc}
\toprule
Set & Mode & Decided & Errors & Lenient & Deferred \\
\midrule
Dev ($n=39$) & off & 1.00 & 4 & 1 & 0 \\
 & escalate & 1.00 & 4 & 1 & 0 \\
 & consensus & 0.79 & 0 & 0 & 8 (3) \\
\midrule
Test ($n=35$) & off & 1.00 & 4 & 1 & 0 \\
 & escalate & 0.94 & 3 & 1 & 2 (2) \\
 & consensus & 0.57 & 0 & 0 & 15 (5) \\
\bottomrule
\end{tabular}
\caption{Replay of the coordination protocol}
\label{tab:coord}
\end{table}

\runin{Trade-off between errors and teacher workload:} Consulting the judge only when the form agent is unsure (\emph{escalate}) defers 2 of the 35 test answers and removes one of the four errors; consulting it for every answer (\emph{consensus}) removes all errors but defers 43\% of the test answers. Neither mode dominates: the choice depends on how much review a teacher can do. Six of the eight errors of the form agent on the 74 answers agree with the external annotator, and the form agent agrees with the consensus more than the external annotator does on the test set ($\kappa=0.64$ against $0.47$) and slightly less on the development set ($0.81$ against $0.86$), so its residual disagreement is of the same order as that between humans.

\begin{table}[!htbp]
\centering\small
\setlength\tabcolsep{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Judge $\kappa$} & \multicolumn{2}{c}{Humans disagree when} & & \\
 & & & \multicolumn{2}{c}{the agents\ldots} & & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Judge & Dev & Test & disagree & agree & Flagged & $p$ \\
\midrule
Batched & 0.77 & 0.44 & 8/23 & 1/51 & 8/9 & 0.0002 \\
Single & 0.90 & 0.21 & 9/29 & 0/45 & 9/9 & 0.0001 \\
Single + FS & 0.81 & 0.33 & 7/23 & 2/51 & 7/9 & 0.003 \\
Single + INF & 0.85 & 0.25 & 9/28 & 0/46 & 9/9 & 0.0001 \\
Single + FS + INF & 0.86 & 0.13 & 8/28 & 1/46 & 8/9 & 0.001 \\
\bottomrule
\end{tabular}
\caption{Disagreement between agents and between annotators}
\label{tab:disagree}
\end{table}

\runin{Disagreement between agents signals ambiguous answers:} For every judge configuration we tested ([Tab.~\ref{tab:disagree}]: Qwen2.5-14B-Instruct with prompt P1; batched: ten answers per prompt; single: one answer per prompt, as deployed; FS: six labelled examples from other exercises; INF: the judge also receives the analysis of the form agent; $p$: Fisher's exact test), when the two agents agree the external annotator differs from the consensus on at most 2 of 45--51 answers; when they disagree, on 29--35\% of them, and the agents' disagreement flags 7 to 9 of the 9 answers on which humans disagree. The \emph{uncertain} status therefore tends to mark answers for which a single correct label is doubtful, as in work on human label variation~\cite{plank2022variation}, rather than random failures. Since the form agent was designed after inspecting these answers and a single external annotator is involved, these figures are exploratory; they are confirmed in [Section~\ref{sec:confirm}].

\runin{The judge agent:} Judged one answer at a time, as deployed, Qwen2.5-14B-Instruct agrees well with the consensus on the development set ($\kappa=0.90$) but poorly on the test set ($0.21$), often labelling as partially corrected an answer in which a misspelled word was replaced by another misspelling, a case almost absent from the development set. Few-shot examples, the analysis of the form agent, or both did not give a variant that a selection on the development set would prefer. Self-consistency~\cite{wang2023selfconsistency} gives a useful confidence signal (38\% of unstable labels correct against 76\% of stable ones) but multiplies the calls by six and is not deployed. The judge is thus too unreliable to decide alone here, but its disagreement with the form agent is informative.

\runin{Deployment:} Qwen2.5-14B-Instruct could not be used online (no hosted provider or GPU was available), so the deployed judge agent uses Gemini 3.6 Flash with prompt P1, one of the conditions of [Tab.~\ref{tab:llm}].

\subsection{Confirmation on Newly Collected Answers}\label{sec:confirm}
Because the form agent was designed after inspecting the 74 field answers, we tested it on new answers collected with the frozen version of the system, following an analysis plan timestamped in the repository during the collection, before the annotation and before any agreement with human labels was computed; deviations from the plan, including a second analysis script, are listed there as well.

\runin{Data and annotation:} The link to the deployed system was shared with volunteer students and colleagues on 12 December 2026, and collection stopped, as planned, when 300 usable correction answers had been recorded (13 December 2026). The agents and their decision rules were frozen; only the interface changed (on-demand hints, 108 additional correction exercises, a choice between French and English). Of the 384 logged answers, we removed, in the order fixed by the plan, 25 answers recorded before the link was shared (test accounts), 27 translation and writing answers and 32 repeated answers to an exercise already answered by the same learner. The remaining 300 answers come from 37 learners (median 8 answers, range 1--29) and 131 exercises of all six CEFR levels (196 grammar, 66 conjugation and 38 spelling answers); fill-in answers are rebuilt into full sentences before assessment. Two of the authors and the external annotator of the first study labelled them independently with the same guideline, blind to all system outputs and pseudonyms, each in a different random order, on 13 December 2026. The two authors agreed on 272 answers (90.7\%, $\kappa=0.845$); these consensus labels (145 fully corrected, 27 partially corrected, 100 uncorrected) are the reference, and the 28 disagreements are excluded from the main analysis, as planned.

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.62\textwidth]{fig_confirm.pdf}
\caption{Agreement with the consensus labels on the newly collected answers}
\label{fig:confirm}
\end{figure}

\runin{Form agent:} The form agent agrees with the consensus on 91.5\% of the answers, $\kappa=0.856$ (95\% CI $[0.80, 0.91]$), which meets the criterion fixed in the plan (lower bound above 0.40) and is close to the agreement of the external annotator ($\kappa=0.879$, accuracy 0.930; [Fig.~\ref{fig:confirm}], 272 answers from 37 learners, intervals from 2,000 bootstrap resamples of learners). The judge agent alone (Gemini, P1) reaches an accuracy of 0.908; quadratic-weighted $\kappa$ is 0.931 for the form agent, 0.959 for the external annotator and 0.924 for the judge. Agreement is lowest for conjugation ($\kappa=0.78$) and the C2 level ($0.65$, $n=31$) and does not depend on hint use. Of the 23 disagreements, 13 are uncorrected answers labelled partially corrected, mostly because the learner changed a targeted word into another wrong form (e.g.\ ``Has she studied harder'' for ``Had she studied harder''); 4 are right corrections with a typo (``dosent''); and 6 are answers that the annotators considered fully corrected, among them 4 valid rephrasings, the known limitation of reference-based checking. Excluding the 28 contested answers does not drive these results: with the majority label of the three annotators on all 300 answers, the form agent reaches $\kappa=0.79$ ($[0.73, 0.85]$), and the 255 answers on which both agents agree are labelled correctly in 94.5\% of cases. Two baselines not in the plan were computed afterwards on the 272 answers. The token-level edit-distance rule of [Section~\ref{sec:results}] reaches $\kappa=0.81$ ($[0.75, 0.87]$) and gives the same label as the form agent on 241 answers; the form agent is ahead by $0.044$, but the paired interval includes zero ($[-0.016, 0.114]$). The meaning agent with the production thresholds reaches only $\kappa=0.15$ ($[0.10, 0.21]$), as in the first study.

\runin{Form agent against the judge alone:} As planned, after closure we applied the judge agent (Gemini 3.6 Flash, prompt P1, one answer at a time, temperature 0) to all 300 answers; it reproduced the label of the live consultations in 53 of 57 cases. Against the same consensus labels on the 272 answers, the judge is much stronger than on the first test set ($\kappa=0.843$, $[0.78, 0.90]$). The difference with the form agent ($0.012$, paired bootstrap CI $[-0.052, 0.081]$) includes zero, so the planned hypothesis that the form agent is better than the judge alone is not supported: the two are equally accurate, but they err differently, the judge mostly by labelling uncorrected answers as partially corrected (19 of its 25 errors).

\runin{Disagreement between agents:} The form agent and the judge disagree on 45 of the 300 answers. Humans disagree (the two authors with each other, or the external annotator with their consensus) on 23 of these 45 answers (51\%), against 24 of the 255 answers on which the agents agree (9.4\%; Fisher's exact test $p<10^{-9}$, odds ratio 10.1), which confirms the planned hypothesis on new data; both sources of human disagreement contribute (29\% against 5.9\% for the two authors, 31\% against 3.8\% for the external annotator). Against the consensus labels of the two authors (rather than the majority labels used above), committing only the verdicts on which the two agents agree would decide 240 of the 272 consensus answers with 7 errors (97.1\% accuracy), against 23 errors on all 272 answers for the form agent alone, and send 32 answers to the teacher. The replayed Planner takes the same decision with the form agent's labels as with the consensus labels in 181 of 204 cases.

\subsection{Meaning Agent on Translation Judgements}\label{sec:wmt}
The field data contain too few translation answers to validate the meaning agent. We therefore used public human judgements of machine translations into English, in which annotators scored each translation against a reference (WMT direct assessments~\cite{graham2017crowd} from the 2017--2022 news translation campaigns~\cite{bojar2017wmt,bojar2018wmt,barrault2019wmt,barrault2020wmt,akhbardeh2021wmt,kocmi2022wmt}, compiled in the public dataset \texttt{RicardoRei/wmt-da-human-evaluation}; 18 language pairs, 54{,}000 segments, all years pooled). The heads, trained on STS-B only, never saw WMT data. Averaged over language pairs, the segment-level Kendall correlation with the human scores is 0.173 for the meaning agent (MiniLM with the \kannb{} head), 0.174 with a linear head, 0.177 for the plain MiniLM cosine, 0.186 for the MPNet-base cosine and 0.166 for chrF~\cite{popovic2015chrf}. The meaning agent is thus better than the surface metric ($+0.007$, $[+0.001, +0.013]$, 13 of 18 pairs) and equivalent to a linear head, but slightly below the cosine of its own encoder ($-0.004$, 2 of 18 pairs positive). In this only evaluation where the task changes, the advantage of KAN heads seen across STS datasets does not carry over; training the head on translation judgements instead removes the loss. With a strict temporal split on a separate sample (training on 60{,}000 segments from 2017--2018, selection on 10{,}000 from 2019, evaluation on 27{,}000 from 2020, nine language pairs), a \kannb{} head reaches 0.186, against 0.183 for both the raw MiniLM cosine and the STS-B-trained meaning agent and 0.175 for chrF; the gain over the raw cosine is small but consistent ($+0.003$, $[+0.001, +0.006]$, eight of nine pairs), and a linear head trained in the same way reaches 0.184 (KAN ahead on six of nine pairs, not significant). For translation exercises, the meaning agent should therefore use a head trained on translation judgements.

\subsection{Efficiency of the Revised Pipeline}\label{sec:eff}
We timed each component on one CPU thread (Intel Xeon, 2.2~GHz) on 200 STS-B test pairs, three times after a warm-up (medians). The previous Evaluator as deployed (three int8 encoders called once per sentence, its KAN head and nine perturbation passes for attribution) takes 607~ms per answer (interquartile range 598--624~ms). The revised meaning agent (MiniLM int8, the \kannb{} head and the cosine) takes 23~ms (22--25~ms), so the revised evaluator is 26 times faster than the deployed one. Against the most favourable version of the previous pipeline, with one call per encoder and no attribution (290~ms), which is the like-for-like comparison, it remains 12 times faster. The \kannb{} head itself takes 0.6~ms and the form agent 0.06~ms. The 26-fold figure thus combines fewer encoders and no attribution, and concerns the assessment step only; the full tutoring cycle is dominated by the Teacher's remote LLM call (several seconds), which is unchanged. The encoder parameters drop from 256.8M to 22.7M (the 85~ms reported earlier~\cite{khelifi2027icaart} were measured on a multi-threaded platform).

\section{Discussion}\label{sec:discussion}
\runin{Conditions for a KAN advantage:} In our earlier study, a KAN head did not outperform an MLP on nine cosine features~\cite{khelifi2027icaart}. On frozen sentence embeddings, by contrast, spline KAN projection heads consistently transfer better to other STS datasets than linear, regularised MLP and adaptor heads (about half of the gain remains on pairs absent from training), with smaller gains in domain. Neither a shared per-dimension reshaping nor whitening reproduces this gain, and an MLP, which mixes all inputs before its non-linearity, falls short; what matters is that each output combines its own univariate function of every input dimension. This does not contradict studies reporting similar performance for MLPs and KANs~\cite{yu2024kanormlp}, but identifies a setting where KANs help.

\runin{Separate agents for form and meaning:} Improving the similarity model does not improve correction assessment, because sentence embeddings are trained to ignore the small surface changes that correction exercises target. Form checking and meaning assessment should therefore be handled by separate agents, and evaluated on held-out data that reflect real use: a development set of mostly correct answers hid these failures. The pre-specified test confirms the form agent ($\kappa=0.86$), but also shows that a strong LLM judge can be as accurate ($0.84$); because the two err on different answers, combining them is useful.

\runin{Scope of the multi-agent claims:} The agents coordinate only by messages, without a central router; they are agents in the weak sense of social ability and reactivity, with fixed rules. Our evaluation supports two claims: deferring disagreements trades errors against teacher workload predictably [Tab.~\ref{tab:coord}], and the disagreement of two very different agents, a rule-based checker and an LLM, marks the answers that are ambiguous for humans ([Tab.~\ref{tab:disagree}], [Section~\ref{sec:confirm}]). Learning when to consult the judge~\cite{mozannar2020defer} did not improve this trade-off on our small data (1 error with 13 deferred answers, against 3 errors with 2 for the fixed rule).

\runin{Limitations:} Transfer is measured on English STS sets that address the same task and, for STS12--15, share 40--56\% of their pairs with the training data; translation adequacy, the only change of task we tested, shows no advantage of the KAN head, and the end-to-end advantage depends on the encoder. The field data come from volunteers, part of whom only tried the system, and the first test set is small (35 items). The confirmation comes from two days of collection, two of its three annotators are authors, and the analyses of human disagreement rely on a single external annotator. The replay used a different judge (Qwen2.5-14B-Instruct) from the deployed one (Gemini 3.6 Flash), and Gemini 3.1 Pro was tested only on the 74 answers of the first study. The meaning agent was not evaluated on annotated learner translations, and the effect of the system on learning was not evaluated.

\section{Conclusion}\label{sec:conclusion}
We revisited the Evaluator agent of a deployed multi-agent tutoring system. Replacing the three-encoder pipeline with a single frozen encoder and a spline KAN projection head gives compact embeddings that transfer better to other STS datasets than a linear head on six encoders and than regularised MLP and Matryoshka-Adaptor heads on five, for about 2.5\% of the runtime of the meaning agent. The gain is small but consistent, about half of it remains on pairs absent from training, it does not appear on nine low-dimensional features or for translation adequacy, and after end-to-end fine-tuning it depends on the encoder. Blind annotation of real answers showed that semantic similarity alone cannot assess correction exercises, which motivated separate form and meaning agents. The form agent raises agreement with the consensus labels from $\kappa=0.15$ to $0.64$ on the first test set and reaches $0.86$ on the 272 consensus answers collected afterwards with the frozen system and a pre-specified plan ($0.79$ on all 300), where an LLM judge is equally accurate ($0.84$); a simple token-level edit-distance rule is close ($0.81$), so the gain comes mainly from comparing the answer with both the source and the reference. The revised evaluator is 12 times faster than an equivalent three-encoder pipeline and 26 times faster than the deployed one, which also ran an attribution step. When the form agent asks an LLM judge for a second opinion, their disagreements coincide with the answers on which humans disagree (51\% against 9\%), so committing only agreed verdicts decides 85\% of the answers with 94.5\% accuracy and sends most ambiguous ones to the teacher, although about half of the answers that humans dispute are not flagged.

Future work will make the form agent tolerant to valid rephrasings and typos, evaluate the effect of the system on learning and on annotated learner translations, deploy an ensemble of KAN heads, give the Planner one level per exercise category, and study KAN projection heads for retrieval and multilingual encoders.

\begin{Acknowledgements}
{\fontsize{9pt}{10pt}\selectfont
We thank the Research Groups in Intelligent Machines (REGIM-Lab) for its institutional support, the English teacher who served as external annotator, and the volunteers who used the system. This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors. The authors declare that they have no conflict of interest.\par}
\end{Acknowledgements}

\begin{thebibliography}{}
{\fontsize{9pt}{10pt}\selectfont
\bibitem[Agirre et al. 2012]{agirre2012semeval} Agirre, E., Cer, D., Diab, M., et al.: ``SemEval-2012 task 6: a pilot on semantic textual similarity''; Proc. SemEval-2012 (2012), 385-393.

\bibitem[Agirre et al. 2013]{agirre2013sem} Agirre, E., Cer, D., Diab, M., et al.: ``*SEM 2013 shared task: semantic textual similarity''; Second Joint Conference on Lexical and Computational Semantics (*SEM), Volume 1 (2013), 32-43.

\bibitem[Agirre et al. 2014]{agirre2014semeval} Agirre, E., Banea, C., Cardie, C., et al.: ``SemEval-2014 task 10: multilingual semantic textual similarity''; Proc. SemEval-2014 (2014), 81-91, DOI: 10.3115/v1/S14-2010.

\bibitem[Agirre et al. 2015]{agirre2015semeval} Agirre, E., Banea, C., Cardie, C., et al.: ``SemEval-2015 task 2: semantic textual similarity, English, Spanish and pilot on interpretability''; Proc. SemEval-2015 (2015), 252-263, DOI: 10.18653/v1/S15-2045.

\bibitem[Agirre et al. 2016]{agirre2016semeval} Agirre, E., Banea, C., Cer, D., et al.: ``SemEval-2016 task 1: semantic textual similarity, monolingual and cross-lingual evaluation''; Proc. SemEval-2016 (2016), 497-511.

\bibitem[Akhbardeh et al. 2021]{akhbardeh2021wmt} Akhbardeh, F., Arkhangorodsky, A., Biesialska, M., et al.: ``Findings of the 2021 Conference on Machine Translation (WMT21)''; Proc. Sixth Conference on Machine Translation (2021), 1-88.

\bibitem[Al Imran and Ishmam 2024]{imran2024fourierkan} Al Imran, A., Ishmam, M. F.: ``FourierKAN outperforms MLP on text classification head fine-tuning''; NeurIPS 2024 Workshop on Fine-Tuning in Modern Machine Learning (FITML) (2024), arXiv:2408.08803.

\bibitem[Aung et al. 2025]{aung2025burmese} Aung, T., Kyaw, E. K. K., Thu, Y. K., et al.: ``Enhancing Burmese news classification with Kolmogorov--Arnold network head fine-tuning''; Proc. iSAI-NLP 2025 (2025), arXiv:2511.21081.

\bibitem[Barrault et al. 2019]{barrault2019wmt} Barrault, L., Bojar, O., Costa-juss\`a, M. R., et al.: ``Findings of the 2019 Conference on Machine Translation (WMT19)''; Proc. Fourth Conference on Machine Translation (Volume 2: Shared Task Papers, Day 1) (2019), 1-61, DOI: 10.18653/v1/W19-5301.

\bibitem[Barrault et al. 2020]{barrault2020wmt} Barrault, L., Biesialska, M., Bojar, O., et al.: ``Findings of the 2020 Conference on Machine Translation (WMT20)''; Proc. Fifth Conference on Machine Translation (2020), 1-55, DOI: 10.18653/v1/2020.wmt-1.1.

\bibitem[Blealtan 2024]{efficientkan} Blealtan: ``efficient-kan: an efficient pure-PyTorch implementation of Kolmogorov--Arnold network''; GitHub repository (2024), \url{https://github.com/Blealtan/efficient-kan}, accessed 22 December 2026.

\bibitem[Bojar et al. 2017]{bojar2017wmt} Bojar, O., Chatterjee, R., Federmann, C., et al.: ``Findings of the 2017 Conference on Machine Translation (WMT17)''; Proc. Second Conference on Machine Translation (2017), 169-214, DOI: 10.18653/v1/W17-4717.

\bibitem[Bojar et al. 2018]{bojar2018wmt} Bojar, O., Federmann, C., Fishel, M., et al.: ``Findings of the 2018 Conference on Machine Translation (WMT18)''; Proc. Third Conference on Machine Translation: Shared Task Papers (2018), 272-303, DOI: 10.18653/v1/W18-6401.

\bibitem[Bryant et al. 2017]{bryant2017errant} Bryant, C., Felice, M., Briscoe, T.: ``Automatic annotation and evaluation of error types for grammatical error correction''; Proc. ACL (2017), 793-805.

\bibitem[Bryant et al. 2023]{bryant2023gecsurvey} Bryant, C., Yuan, Z., Qorib, M. R., et al.: ``Grammatical error correction: a survey of the state of the art''; Computational Linguistics, 49, 3 (2023), 643-701.

\bibitem[Cer et al. 2017]{cer2017semeval} Cer, D., Diab, M., Agirre, E., et al.: ``SemEval-2017 task 1: semantic textual similarity multilingual and crosslingual focused evaluation''; Proc. SemEval-2017 (2017), 1-14.

\bibitem[Chen et al. 2020]{chen2020simclr} Chen, T., Kornblith, S., Norouzi, M., et al.: ``A simple framework for contrastive learning of visual representations''; International Conference on Machine Learning (2020).

\bibitem[Choudhury et al. 2026]{roboka2026} Choudhury, N., Kumar, N., Sinha, A. K., et al.: ``RoboKA: KAN informed multimodal learning for RoboCall surveillance system''; arXiv:2605.00156 (2026).

\bibitem[Cohen 1960]{cohen1960} Cohen, J.: ``A coefficient of agreement for nominal scales''; Educational and Psychological Measurement, 20, 1 (1960), 37-46.

\bibitem[Dahlmeier and Ng 2012]{dahlmeier2012m2} Dahlmeier, D., Ng, H. T.: ``Better evaluation for grammatical error correction''; Proc. NAACL-HLT (2012), 568-572.

\bibitem[David and Ghosh 2026]{intellicode2026} David, J., Ghosh, S.: ``IntelliCode: a multi-agent LLM tutoring system with centralized learner modeling''; Proc. 19th Conference of the European Chapter of the ACL (EACL 2026): System Demonstrations (2026), 129-138.

\bibitem[Elhaimeur and Chrisochoides 2026]{itas2026} Elhaimeur, I., Chrisochoides, N.: ``ITAS: a multi-agent architecture for LLM-based intelligent tutoring''; arXiv:2604.24808 (2026).

\bibitem[FIPA 2002]{fipa2002acl} Foundation for Intelligent Physical Agents: ``FIPA ACL message structure specification''; Document SC00061G, FIPA (2002).

\bibitem[Giudice and Russo Russo 2026]{giudice2026kanembed} Giudice, O., Russo Russo, A.: ``A KAN-based non-linear factorization for embedding layer compression''; arXiv:2610.29424 (2026).

\bibitem[Goto et al. 2026]{goto2026uoterrant} Goto, T., Sakai, Y., Watanabe, T.: ``Grammatical error correction evaluation by optimally transporting edit representation''; Transactions of the Association for Computational Linguistics, 14 (2026), 1723-1741, DOI: 10.1162/tacl.a.747.

\bibitem[Graesser et al. 2005]{graesser2005autotutor} Graesser, A. C., Chipman, P., Haynes, B. C., et al.: ``AutoTutor: an intelligent tutoring system with mixed-initiative dialogue''; IEEE Transactions on Education, 48, 4 (2005), 612-618.

\bibitem[Graham et al. 2017]{graham2017crowd} Graham, Y., Baldwin, T., Moffat, A., et al.: ``Can machine translation systems be evaluated by the crowd alone?''; Natural Language Engineering, 23, 1 (2017), 3-30.

\bibitem[Hendrycks and Gimpel 2016]{hendrycks2016gelu} Hendrycks, D., Gimpel, K.: ``Gaussian error linear units (GELUs)''; arXiv:1606.08415 (2016).

\bibitem[Holm 1979]{holm1979} Holm, S.: ``A simple sequentially rejective multiple test procedure''; Scandinavian Journal of Statistics, 6, 2 (1979), 65-70.

\bibitem[Kankeu et al. 2025]{kankeu2025quantum} Kankeu, I., Fritsch, S. G., Sch\"onhoff, G., et al.: ``Quantum-inspired embeddings projection and similarity metrics for representation learning''; arXiv:2501.04591 (2025).

\bibitem[Katinskaia and Yangarber 2023]{katinskaia2023gec} Katinskaia, A., Yangarber, R.: ``Grammatical error correction for sentence-level assessment in language learning''; Proc. 18th Workshop on Innovative Use of NLP for Building Educational Applications (BEA) (2023), 488-502.

\bibitem[Khelifi et al. 2027]{khelifi2027icaart} Khelifi, M., Bouazizi, S., Ltifi, H.: ``Multi-agent coordination for adaptive language tutoring: separating verifiable scoring from generative feedback''; Proc. 19th International Conference on Agents and Artificial Intelligence (ICAART 2027), SCITEPRESS (2027), to appear.

\bibitem[Kocmi et al. 2022]{kocmi2022wmt} Kocmi, T., Bawden, R., Bojar, O., et al.: ``Findings of the 2022 Conference on Machine Translation (WMT22)''; Proc. Seventh Conference on Machine Translation (WMT) (2022), 1-45, DOI: 10.18653/v1/2022.wmt-1.1.

\bibitem[Kusupati et al. 2022]{kusupati2022matryoshka} Kusupati, A., Bhatt, G., Rege, A., et al.: ``Matryoshka representation learning''; Advances in Neural Information Processing Systems (2022).

\bibitem[Li 2024]{li2024fastkan} Li, Z.: ``Kolmogorov--Arnold networks are radial basis function networks''; arXiv:2405.06721 (2024).

\bibitem[Li et al. 2023]{li2023gte} Li, Z., Zhang, X., Zhang, Y., et al.: ``Towards general text embeddings with multi-stage contrastive learning''; arXiv:2308.03281 (2023).

\bibitem[Li et al. 2024]{li2024twodmse} Li, X., Li, Z., Li, J., et al.: ``2D Matryoshka sentence embeddings''; arXiv:2402.14776 (2024).

\bibitem[Liu et al. 2019]{liu2019roberta} Liu, Y., Ott, M., Goyal, N., et al.: ``RoBERTa: a robustly optimized BERT pretraining approach''; arXiv:1907.11692 (2019).

\bibitem[Liu et al. 2025]{liu2025kan} Liu, Z., Wang, Y., Vaidya, S., et al.: ``KAN: Kolmogorov--Arnold networks''; International Conference on Learning Representations (ICLR) (2025).

\bibitem[Loshchilov and Hutter 2019]{loshchilov2019adamw} Loshchilov, I., Hutter, F.: ``Decoupled weight decay regularization''; Proc. 7th International Conference on Learning Representations (ICLR) (2019).

\bibitem[Marelli et al. 2014]{marelli2014sick} Marelli, M., Menini, S., Baroni, M., et al.: ``A SICK cure for the evaluation of compositional distributional semantic models''; Proc. LREC (2014), 216-223.

\bibitem[Mozannar and Sontag 2020]{mozannar2020defer} Mozannar, H., Sontag, D.: ``Consistent estimators for learning to defer to an expert''; Proc. 37th International Conference on Machine Learning, PMLR 119 (2020), 7076-7087.

\bibitem[Muennighoff et al. 2023]{muennighoff2023mteb} Muennighoff, N., Tazi, N., Magne, L., et al.: ``MTEB: massive text embedding benchmark''; Proc. EACL (2023), 2014-2037.

\bibitem[Plank 2022]{plank2022variation} Plank, B.: ``The `problem' of human label variation: on ground truth in data, modeling and evaluation''; Proc. EMNLP (2022), 10671-10682.

\bibitem[Popovi\'c 2015]{popovic2015chrf} Popovi\'c, M.: ``chrF: character n-gram F-score for automatic MT evaluation''; Proc. Tenth Workshop on Statistical Machine Translation (2015), 392-395.

\bibitem[Reimers and Gurevych 2019]{reimers2019sbert} Reimers, N., Gurevych, I.: ``Sentence-BERT: sentence embeddings using siamese BERT-networks''; Proc. EMNLP-IJCNLP (2019), 3982-3992.

\bibitem[Sellam et al. 2026]{sellam2025spline} Sellam, A. Z., Bekhouche, S. E., Distante, C., et al.: ``Beyond linear bottlenecks: spline-based knowledge distillation for culturally diverse art style classification''; In: Rodol\`a, E., Galasso, F., Masi, I. (eds.): Image Analysis and Processing -- ICIAP 2025, Lect. Notes Comp. Sci. 16168, Springer, Cham (2026), 401-412, DOI: 10.1007/978-3-032-10192-1\_33.

\bibitem[Smith 1980]{smith1980contractnet} Smith, R. G.: ``The contract net protocol: high-level communication and control in a distributed problem solver''; IEEE Transactions on Computers, C-29, 12 (1980), 1104-1113.

\bibitem[Song et al. 2020]{song2020mpnet} Song, K., Tan, X., Qin, T., et al.: ``MPNet: masked and permuted pre-training for language understanding''; Advances in Neural Information Processing Systems (2020).

\bibitem[Su 2022]{su2022cosent} Su, J.: ``CoSENT: a more efficient sentence vector scheme than Sentence-BERT''; technical blog post (2022), \url{https://kexue.fm/archives/8847}, accessed 22 December 2026.

\bibitem[Thakur et al. 2021]{thakur2021augsbert} Thakur, N., Reimers, N., Daxenberger, J., et al.: ``Augmented SBERT: data augmentation method for improving bi-encoders for pairwise sentence scoring tasks''; Proc. NAACL-HLT (2021), 296-310.

\bibitem[VanLehn 2011]{vanlehn2011} VanLehn, K.: ``The relative effectiveness of human tutoring, intelligent tutoring systems, and other tutoring systems''; Educational Psychologist, 46, 4 (2011), 197-221.

\bibitem[Wang et al. 2020]{wang2020minilm} Wang, W., Wei, F., Dong, L., et al.: ``MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained transformers''; Advances in Neural Information Processing Systems (2020).

\bibitem[Wang et al. 2022]{wang2022e5} Wang, L., Yang, N., Huang, X., et al.: ``Text embeddings by weakly-supervised contrastive pre-training''; arXiv:2212.03533 (2022).

\bibitem[Wang et al. 2023]{wang2023selfconsistency} Wang, X., Wei, J., Schuurmans, D., et al.: ``Self-consistency improves chain of thought reasoning in language models''; Proc. ICLR (2023).

\bibitem[Wilcoxon 1945]{wilcoxon1945} Wilcoxon, F.: ``Individual comparisons by ranking methods''; Biometrics Bulletin, 1, 6 (1945), 80-83.

\bibitem[Xiao et al. 2024]{xiao2023cpack} Xiao, S., Liu, Z., Zhang, P., et al.: ``C-Pack: packed resources for general Chinese embeddings''; Proc. 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '24), ACM, New York (2024), DOI: 10.1145/3626772.3657878.

\bibitem[Xue et al. 2024]{xue2024projectionhead} Xue, Y., Gan, E., Ni, J., et al.: ``Investigating the benefits of projection head for representation learning''; International Conference on Learning Representations (ICLR) (2024).

\bibitem[Yang et al. 2024]{qwen2025} Yang, A., Yang, B., Zhang, B., et al.: ``Qwen2.5 technical report''; arXiv:2412.15115 (2024).

\bibitem[Yoon et al. 2024]{yoon2024matryoshkaadaptor} Yoon, J., Sinha, R., Arik, S. O., et al.: ``Matryoshka-Adaptor: unsupervised and supervised tuning for smaller embedding dimensions''; Proc. EMNLP (2024), 10318-10336.

\bibitem[Yu et al. 2024]{yu2024kanormlp} Yu, R., Yu, W., Wang, X.: ``KAN or MLP: a fairer comparison''; arXiv:2407.16674 (2024).
}
\end{thebibliography}

\end{document}
