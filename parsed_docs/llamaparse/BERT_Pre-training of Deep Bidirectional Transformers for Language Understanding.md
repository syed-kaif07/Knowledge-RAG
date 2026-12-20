arXiv:1810.04805v2 [cs.CL] 24 May 2019

## BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding

**Jacob Devlin**   **Ming-Wei Chang**   **Kenton Lee**   **Kristina Toutanova**
Google AI Language
`{jacobdevlin,mingweichang,kentonl,kristout}@google.com`

#### Abstract

We introduce a new language representation model called **BERT**, which stands for **Bi**directional **E**ncoder **R**epresentations from **T**ransformers. Unlike recent language representation models (Peters et al., 2018a; Radford et al., 2018), BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. As a result, the pre-trained BERT model can be fine-tuned with just one additional output layer to create state-of-the-art models for a wide range of tasks, such as question answering and language inference, without substantial task-specific architecture modifications.

BERT is conceptually simple and empirically powerful. It obtains new state-of-the-art results on eleven natural language processing tasks, including pushing the GLUE score to 80.5% (7.7% point absolute improvement), MultiNLI accuracy to 86.7% (4.6% absolute improvement), SQuAD v1.1 question answering Test F1 to 93.2 (1.5 point absolute improvement) and SQuAD v2.0 Test F1 to 83.1 (5.1 point absolute improvement).

### 1 Introduction

Language model pre-training has been shown to be effective for improving many natural language processing tasks (Dai and Le, 2015; Peters et al., 2018a; Radford et al., 2018; Howard and Ruder, 2018). These include sentence-level tasks such as natural language inference (Bowman et al., 2015; Williams et al., 2018) and paraphrasing (Dolan and Brockett, 2005), which aim to predict the relationships between sentences by analyzing them holistically, as well as token-level tasks such as named entity recognition and question answering, where models are required to produce fine-grained output at the token level (Tjong Kim Sang and De Meulder, 2003; Rajpurkar et al., 2016).

There are two existing strategies for applying pre-trained language representations to downstream tasks: *feature-based* and *fine-tuning*. The feature-based approach, such as ELMo (Peters et al., 2018a), uses task-specific architectures that include the pre-trained representations as additional features. The fine-tuning approach, such as the Generative Pre-trained Transformer (OpenAI GPT) (Radford et al., 2018), introduces minimal task-specific parameters, and is trained on the downstream tasks by simply fine-tuning *all* pre-trained parameters. The two approaches share the same objective function during pre-training, where they use unidirectional language models to learn general language representations.

We argue that current techniques restrict the power of the pre-trained representations, especially for the fine-tuning approaches. The major limitation is that standard language models are unidirectional, and this limits the choice of architectures that can be used during pre-training. For example, in OpenAI GPT, the authors use a left-to-right architecture, where every token can only attend to previous tokens in the self-attention layers of the Transformer (Vaswani et al., 2017). Such restrictions are sub-optimal for sentence-level tasks, and could be very harmful when applying fine-tuning based approaches to token-level tasks such as question answering, where it is crucial to incorporate context from both directions.

In this paper, we improve the fine-tuning based approaches by proposing BERT: **B**idirectional **E**ncoder **R**epresentations from **T**ransformers. BERT alleviates the previously mentioned unidirectionality constraint by using a “masked language model” (MLM) pre-training objective, inspired by the Cloze task (Taylor, 1953). The masked language model randomly masks some of the tokens from the input, and the objective is to predict the original vocabulary id of the masked



word based only on its context. Unlike left-to-right language model pre-training, the MLM objective enables the representation to fuse the left and the right context, which allows us to pre-train a deep bidirectional Transformer. In addition to the masked language model, we also use a "next sentence prediction" task that jointly pre-trains text-pair representations. The contributions of our paper are as follows:

* We demonstrate the importance of bidirectional pre-training for language representations. Unlike Radford et al. (2018), which uses unidirectional language models for pre-training, BERT uses masked language models to enable pre-trained deep bidirectional representations. This is also in contrast to Peters et al. (2018a), which uses a shallow concatenation of independently trained left-to-right and right-to-left LMs.
* We show that pre-trained representations reduce the need for many heavily-engineered task-specific architectures. BERT is the first fine-tuning based representation model that achieves state-of-the-art performance on a large suite of sentence-level *and* token-level tasks, outperforming many task-specific architectures.
* BERT advances the state of the art for eleven NLP tasks. The code and pre-trained models are available at `https://github.com/google-research/bert`.

## 2 Related Work

There is a long history of pre-training general language representations, and we briefly review the most widely-used approaches in this section.

### 2.1 Unsupervised Feature-based Approaches

Learning widely applicable representations of words has been an active area of research for decades, including non-neural (Brown et al., 1992; Ando and Zhang, 2005; Blitzer et al., 2006) and neural (Mikolov et al., 2013; Pennington et al., 2014) methods. Pre-trained word embeddings are an integral part of modern NLP systems, offering significant improvements over embeddings learned from scratch (Turian et al., 2010). To pre-train word embedding vectors, left-to-right language modeling objectives have been used (Mnih and Hinton, 2009), as well as objectives to discriminate correct from incorrect words in left and right context (Mikolov et al., 2013).

These approaches have been generalized to coarser granularities, such as sentence embeddings (Kiros et al., 2015; Logeswaran and Lee, 2018) or paragraph embeddings (Le and Mikolov, 2014). To train sentence representations, prior work has used objectives to rank candidate next sentences (Jernite et al., 2017; Logeswaran and Lee, 2018), left-to-right generation of next sentence words given a representation of the previous sentence (Kiros et al., 2015), or denoising auto-encoder derived objectives (Hill et al., 2016).

ELMo and its predecessor (Peters et al., 2017, 2018a) generalize traditional word embedding research along a different dimension. They extract *context-sensitive* features from a left-to-right and a right-to-left language model. The contextual representation of each token is the concatenation of the left-to-right and right-to-left representations. When integrating contextual word embeddings with existing task-specific architectures, ELMo advances the state of the art for several major NLP benchmarks (Peters et al., 2018a) including question answering (Rajpurkar et al., 2016), sentiment analysis (Socher et al., 2013), and named entity recognition (Tjong Kim Sang and De Meulder, 2003). Melamud et al. (2016) proposed learning contextual representations through a task to predict a single word from both left and right context using LSTMs. Similar to ELMo, their model is feature-based and not deeply bidirectional. Fedus et al. (2018) shows that the cloze task can be used to improve the robustness of text generation models.

### 2.2 Unsupervised Fine-tuning Approaches

As with the feature-based approaches, the first works in this direction only pre-trained word embedding parameters from unlabeled text (Collobert and Weston, 2008).

More recently, sentence or document encoders which produce contextual token representations have been pre-trained from unlabeled text and fine-tuned for a supervised downstream task (Dai and Le, 2015; Howard and Ruder, 2018; Radford et al., 2018). The advantage of these approaches is that few parameters need to be learned from scratch. At least partly due to this advantage, OpenAI GPT (Radford et al., 2018) achieved previously state-of-the-art results on many sentence-level tasks from the GLUE benchmark (Wang et al., 2018a). Left-to-right language model-



```mermaid
flowchart LR
    subgraph PT ["Pre-training"]
        direction TB
        subgraph BERT_P ["BERT (pre-training)"]
            direction LR
            subgraph L1 ["Layer 1"]
                C1["C"]
                T1_1["T₁"]
                dots1["..."]
                TN1["TN"]
                SEP1["T_[SEP]"]
                T1p1["T₁′"]
                dots2["..."]
                TM1["Tₘ′"]
            end
            subgraph L2 ["Layer 2"]
                EC1["E_[CLS]"]
                E1_1["E₁"]
                dots3["..."]
                EN1["E_N"]
                ESEP1["E_[SEP]"]
                EI1p1["E₁′"]
                dots4["..."]
                EM1p1["Eₘ′"]
            end
            subgraph L3 ["Layer 3"]
                CLS3["[CLS]"]
                T1_2["Tok 1"]
                dots5["..."]
                TON2["Tok N"]
                SEP2["[SEP]"]
                T1_3["Tok 1"]
                dots6["..."]
                T0M2["TokM"]
            end
        end

        S1["Masked Sentence A"]
        S2["Masked Sentence B"]
        PA["Unlabeled Sentence A and B Pair"]
        PA -->|"input"| BERT_P
        BERT_P -->|"output"| NSP1["NSP"]
        BERT_P -->|"output"| ML1["Mask LM"]
        BERT_P -->|"output"| ML2["Mask LM"]
    end

    subgraph FT ["Fine-Tuning"]
        direction TB
        subgraph BERT_F ["BERT (fine-tuning)"]
            direction LR
            subgraph L1F ["Layer 1"]
                C2["C"]
                T1F["T₁"]
                dotsF1["..."]
                TNF["TN"]
                SEPNF["T_[SEP]"]
                T1pF["T₁′"]
                dotsF2["..."]
                TMF["Tₘ"]
            end
            subgraph L2F ["Layer 2"]
                EC2["E_[CLS]"]
                E1F["E₁"]
                dotsF3["..."]
                ENF["E_N"]
                ESEP2["E_[SEP]"]
                EI2F["E₁′"]
                dotsF4["..."]
                EM2F["Eₘ"]
            end
            subgraph L3F ["Layer 3"]
                CLSF["[CLS]"]
                T1F2["Tok 1"]
                dotsF5["..."]
                T0N2["Tok N"]
                SEP3["[SEP]"]
                T1F3["Tok 1"]
                dotsF6["..."]
                T0M2["TokM"]
            end
        end

        QA["Question Answer Pair"]
        PA2["Question"] -->|"input"| BERT_F
        PA2 -->|"input"| L3F
        BERT_F -->|"output"| SE1["Start/End Span"]
    end

    PT -->|"dotted arrows"| FT
```

**Pre-training**

- BERT layers: C, T₁ … T_N, T_[SEP], T₁′ … Tₘ′; E_[CLS], E₁ … E_N, E_[SEP], E₁′ … Eₘ′
- Input tokens: [CLS], Tok 1 … Tok N, [SEP], Tok 1 … TokM
- Masked Sentence A (Tok 1 … Tok N)
- Masked Sentence B (Tok 1 … TokM)
- Unlabeled Sentence A and B Pair

**Fine-Tuning**

- BERT layers: C, T₁ … T_N, T_[SEP], T₁′ … Tₘ; E_[CLS], E₁ … E_N, E_[SEP], E₁′ … Eₘ
- Question Answer Pair: Question (Tok 1 … Tok N) and Paragraph (Tok 1 … TokM)
- Output: Start/End Span

Figure 1: Overall pre-training and fine-tuning procedures for BERT. Apart from output layers, the same architectures are used in both pre-training and fine-tuning. The same pre-trained model parameters are used to initialize models for different down-stream tasks. During fine-tuning, all parameters are fine-tuned. `[CLS]` is a special symbol added in front of every input example, and `[SEP]` is a special separator token (e.g. separating questions/answers).

ing and auto-encoder objectives have been used for pre-training such models (Howard and Ruder, 2018; Radford et al., 2018; Dai and Le, 2015).

## 2.3 Transfer Learning from Supervised Data

There has also been work showing effective transfer from supervised tasks with large datasets, such as natural language inference (Conneau et al., 2017) and machine translation (McCann et al., 2017). Computer vision research has also demonstrated the importance of transfer learning from large pre-trained models, where an effective recipe is to fine-tune models pre-trained with ImageNet (Deng et al., 2009; Yosinski et al., 2014).

## 3 BERT

We introduce BERT and its detailed implementation in this section. There are two steps in our framework: *pre-training* and *fine-tuning*. During pre-training, the model is trained on unlabeled data over different pre-training tasks. For fine-tuning, the BERT model is first initialized with the pre-trained parameters, and all of the parameters are fine-tuned using labeled data from the downstream tasks. Each downstream task has separate fine-tuned models, even though they are initialized with the same pre-trained parameters. The question-answering example in Figure 1 will serve as a running example for this section.

A distinctive feature of BERT is its unified architecture across different tasks. There is minimal difference between the pre-trained architecture and the final downstream architecture.

**Model Architecture** BERT’s model architecture is a multi-layer bidirectional Transformer encoder based on the original implementation described in Vaswani et al. (2017) and released in the `tensor2tensor` library.<sup>1</sup> Because the use of Transformers has become common and our implementation is almost identical to the original, we will omit an exhaustive background description of the model architecture and refer readers to Vaswani et al. (2017) as well as excellent guides such as “The Annotated Transformer.”<sup>2</sup>

In this work, we denote the number of layers (i.e., Transformer blocks) as $L$, the hidden size as $H$, and the number of self-attention heads as $A$.<sup>3</sup> We primarily report results on two model sizes: **BERT<sub>BASE</sub>** (L=12, H=768, A=12, Total Parameters=110M) and **BERT<sub>LARGE</sub>** (L=24, H=1024, A=16, Total Parameters=340M).

BERT<sub>BASE</sub> was chosen to have the same model size as OpenAI GPT for comparison purposes. Critically, however, the BERT Transformer uses bidirectional self-attention, while the GPT Transformer uses constrained self-attention where every token can only attend to context to its left.<sup>4</sup>

<sup>1</sup>https://github.com/tensorflow/tensor2tensor

<sup>2</sup>http://nlp.seas.harvard.edu/2018/04/03/attention.html

<sup>3</sup>In all cases we set the feed-forward/filter size to be $4H$, i.e., 3072 for the $H = 768$ and 4096 for the $H = 1024$.

<sup>4</sup>We note that in the literature the bidirectional Trans-



**Input/Output Representations** To make BERT handle a variety of down-stream tasks, our input representation is able to unambiguously represent both a single sentence and a pair of sentences (e.g., $\langle$ Question, Answer $\rangle$) in one token sequence. Throughout this work, a "sentence" can be an arbitrary span of contiguous text, rather than an actual linguistic sentence. A "sequence" refers to the input token sequence to BERT, which may be a single sentence or two sentences packed together.

We use WordPiece embeddings (Wu et al., 2016) with a 30,000 token vocabulary. The first token of every sequence is always a special classification token (`[CLS]`). The final hidden state corresponding to this token is used as the aggregate sequence representation for classification tasks. Sentence pairs are packed together into a single sequence. We differentiate the sentences in two ways. First, we separate them with a special token (`[SEP]`). Second, we add a learned embedding to every token indicating whether it belongs to sentence A or sentence B. As shown in Figure 1, we denote input embedding as $E$, the final hidden vector of the special `[CLS]` token as $C \in R^H$, and the final hidden vector for the $i^{th}$ input token as $T_i \in R^H$.

For a given token, its input representation is constructed by summing the corresponding token, segment, and position embeddings. A visualization of this construction can be seen in Figure 2.

## 3.1 Pre-training BERT

Unlike Peters et al. (2018a) and Radford et al. (2018), we do not use traditional left-to-right or right-to-left language models to pre-train BERT. Instead, we pre-train BERT using two unsupervised tasks, described in this section. This step is presented in the left part of Figure 1.

**Task #1: Masked LM** Intuitively, it is reasonable to believe that a deep bidirectional model is strictly more powerful than either a left-to-right model or the shallow concatenation of a left-to-right and a right-to-left model. Unfortunately, standard conditional language models can only be trained left-to-right *or* right-to-left, since bidirectional conditioning would allow each word to indirectly "see itself", and the model could trivially predict the target word in a multi-layered context.

In order to train a deep bidirectional representation, we simply mask some percentage of the input tokens at random, and then predict those masked tokens. We refer to this procedure as a "masked LM" (MLM), although it is often referred to as a *Cloze* task in the literature (Taylor, 1953). In this case, the final hidden vectors corresponding to the mask tokens are fed into an output softmax over the vocabulary, as in a standard LM. In all of our experiments, we mask 15% of all WordPiece tokens in each sequence at random. In contrast to denoising auto-encoders (Vincent et al., 2008), we only predict the masked words rather than reconstructing the entire input.

Although this allows us to obtain a bidirectional pre-trained model, a downside is that we are creating a mismatch between pre-training and fine-tuning, since the `[MASK]` token does not appear during fine-tuning. To mitigate this, we do not always replace "masked" words with the actual `[MASK]` token. The training data generator chooses 15% of the token positions at random for prediction. If the $i$-th token is chosen, we replace the $i$-th token with (1) the `[MASK]` token 80% of the time (2) a random token 10% of the time (3) the unchanged $i$-th token 10% of the time. Then, $T_i$ will be used to predict the original token with cross entropy loss. We compare variations of this procedure in Appendix C.2.

**Task #2: Next Sentence Prediction (NSP)** Many important downstream tasks such as Question Answering (QA) and Natural Language Inference (NLI) are based on understanding the *relationship* between two sentences, which is not directly captured by language modeling. In order to train a model that understands sentence relationships, we pre-train for a binarized *next sentence prediction* task that can be trivially generated from any monolingual corpus. Specifically, when choosing the sentences A and B for each pre-training example, 50% of the time B is the actual next sentence that follows A (labeled as `IsNext`), and 50% of the time it is a random sentence from the corpus (labeled as `NotNext`). As we show in Figure 1, $C$ is used for next sentence prediction (NSP).<sup>5</sup> Despite its simplicity, we demonstrate in Section 5.1 that pre-training towards this task is very beneficial to both QA and NLI. <sup>6</sup>

<sup>5</sup>The final model achieves 97%-98% accuracy on NSP.

<sup>6</sup>The vector $C$ is not a meaningful sentence representation without fine-tuning, since it was trained with NSP.

former is often referred to as a "Transformer encoder" while the left-context-only version is referred to as a "Transformer decoder" since it can be used for text generation.



```mermaid
flowchart TB
    IN["Input: [CLS] my dog is cute [SEP] he likes play ##ing [SEP]"]
    T["Token Embeddings: E[CLS], E_my, E_dog, E_is, E_cute, E[SEP], E_he, E_likes, E_play, E_##ing, E[SEP]"]
    S["Segment Embeddings: E_A, E_A, E_A, E_A, E_A, E_A, E_B, E_B, E_B, E_B, E_B"]
    P["Position Embeddings: E_0, E_1, E_2, E_3, E_4, E_5, E_6, E_7, E_8, E_9, E_10"]
    IN --> T
    T --> S
    S --> P
    T -->|"+"| S
    S -->|"+"| P
    T -->|"+"| P
```

- Token Embeddings: E<sub>[CLS]</sub>, E<sub>my</sub>, E<sub>dog</sub>, E<sub>is</sub>, E<sub>cute</sub>, E<sub>[SEP]</sub>, E<sub>he</sub>, E<sub>likes</sub>, E<sub>play</sub>, E<sub>##ing</sub>, E<sub>[SEP]</sub>
- Segment Embeddings: E<sub>A</sub>, E<sub>A</sub>, E<sub>A</sub>, E<sub>A</sub>, E<sub>A</sub>, E<sub>A</sub>, E<sub>B</sub>, E<sub>B</sub>, E<sub>B</sub>, E<sub>B</sub>, E<sub>B</sub>
- Position Embeddings: E<sub>0</sub>, E<sub>1</sub>, E<sub>2</sub>, E<sub>3</sub>, E<sub>4</sub>, E<sub>5</sub>, E<sub>6</sub>, E<sub>7</sub>, E<sub>8</sub>, E<sub>9</sub>, E<sub>10</sub>

Figure 2: BERT input representation. The input embeddings are the sum of the token embeddings, the segmentation embeddings and the position embeddings.

The NSP task is closely related to representation-learning objectives used in Jernite et al. (2017) and Logeswaran and Lee (2018). However, in prior work, only sentence embeddings are transferred to down-stream tasks, where BERT transfers all parameters to initialize end-task model parameters.

**Pre-training data** The pre-training procedure largely follows the existing literature on language model pre-training. For the pre-training corpus we use the BooksCorpus (800M words) (Zhu et al., 2015) and English Wikipedia (2,500M words). For Wikipedia we extract only the text passages and ignore lists, tables, and headers. It is critical to use a document-level corpus rather than a shuffled sentence-level corpus such as the Billion Word Benchmark (Chelba et al., 2013) in order to extract long contiguous sequences.

### 3.2 Fine-tuning BERT

Fine-tuning is straightforward since the self-attention mechanism in the Transformer allows BERT to model many downstream tasks—whether they involve single text or text pairs—by swapping out the appropriate inputs and outputs. For applications involving text pairs, a common pattern is to independently encode text pairs before applying bidirectional cross attention, such as Parikh et al. (2016); Seo et al. (2017). BERT instead uses the self-attention mechanism to unify these two stages, as encoding a concatenated text pair with self-attention effectively includes *bidirectional* cross attention between two sentences.

For each task, we simply plug in the task-specific inputs and outputs into BERT and fine-tune all the parameters end-to-end. At the input, sentence A and sentence B from pre-training are analogous to (1) sentence pairs in paraphrasing, (2) hypothesis-premise pairs in entailment, (3) question-passage pairs in question answering, and (4) a degenerate text-$\emptyset$ pair in text classification or sequence tagging. At the output, the token representations are fed into an output layer for token-level tasks, such as sequence tagging or question answering, and the `[CLS]` representation is fed into an output layer for classification, such as entailment or sentiment analysis.

Compared to pre-training, fine-tuning is relatively inexpensive. All of the results in the paper can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model.<sup>7</sup> We describe the task-specific details in the corresponding subsections of Section 4. More details can be found in Appendix A.5.

## 4 Experiments

In this section, we present BERT fine-tuning results on 11 NLP tasks.

### 4.1 GLUE

The General Language Understanding Evaluation (GLUE) benchmark (Wang et al., 2018a) is a collection of diverse natural language understanding tasks. Detailed descriptions of GLUE datasets are included in Appendix B.1.

To fine-tune on GLUE, we represent the input sequence (for single sentence or sentence pairs) as described in Section 3, and use the final hidden vector $C \in R^H$ corresponding to the first input token (`[CLS]`) as the aggregate representation. The only new parameters introduced during fine-tuning are classification layer weights $W \in R^{K \times H}$, where $K$ is the number of labels. We compute a standard classification loss with $C$ and $W$, i.e., $\log(softmax(CW^T))$.

<sup>7</sup>For example, the BERT SQuAD model can be trained in around 30 minutes on a single Cloud TPU to achieve a Dev F1 score of 91.0%.

<sup>8</sup>See (10) in `https://gluebenchmark.com/faq`.





| System           | MNLI-(m/mm)   | QQP      | QNLI     | SST-2    | CoLA     | STS-B    | MRPC     | RTE      | Average  |
| ---------------- | ------------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- | -------- |
|                  | 392k          | 363k     | 108k     | 67k      | 8.5k     | 5.7k     | 3.5k     | 2.5k     | -        |
| Pre-OpenAI SOTA  | 80.6/80.1     | 66.1     | 82.3     | 93.2     | 35.0     | 81.0     | 86.0     | 61.7     | 74.0     |
| BiLSTM+ELMo+Attn | 76.4/76.1     | 64.8     | 79.8     | 90.4     | 36.0     | 73.3     | 84.9     | 56.8     | 71.0     |
| OpenAI GPT       | 82.1/81.4     | 70.3     | 87.4     | 91.3     | 45.4     | 80.0     | 82.3     | 56.0     | 75.1     |
| BERTBASE         | 84.6/83.4     | 71.2     | 90.5     | 93.5     | 52.1     | 85.8     | 88.9     | 66.4     | 79.6     |
| BERTLARGE        | **86.7/85.9** | **72.1** | **92.7** | **94.9** | **60.5** | **86.5** | **89.3** | **70.1** | **82.1** |


Table 1: GLUE Test results, scored by the evaluation server (https://gluebenchmark.com/leaderboard). The number below each task denotes the number of training examples. The “Average” column is slightly different than the official GLUE score, since we exclude the problematic WNLI set.<sup>8</sup> BERT and OpenAI GPT are single-model, single task. F1 scores are reported for QQP and MRPC, Spearman correlations are reported for STS-B, and accuracy scores are reported for the other tasks. We exclude entries that use BERT as one of their components.

We use a batch size of 32 and fine-tune for 3 epochs over the data for all GLUE tasks. For each task, we selected the best fine-tuning learning rate (among 5e-5, 4e-5, 3e-5, and 2e-5) on the Dev set. Additionally, for $BERT_{LARGE}$ we found that fine-tuning was sometimes unstable on small datasets, so we ran several random restarts and selected the best model on the Dev set. With random restarts, we use the same pre-trained checkpoint but perform different fine-tuning data shuffling and classifier layer initialization.<sup>9</sup>

Results are presented in Table 1. Both $BERT_{BASE}$ and $BERT_{LARGE}$ outperform all systems on all tasks by a substantial margin, obtaining 4.5% and 7.0% respective average accuracy improvement over the prior state of the art. Note that $BERT_{BASE}$ and OpenAI GPT are nearly identical in terms of model architecture apart from the attention masking. For the largest and most widely reported GLUE task, MNLI, BERT obtains a 4.6% absolute accuracy improvement. On the official GLUE leaderboard<sup>10</sup>, $BERT_{LARGE}$ obtains a score of 80.5, compared to OpenAI GPT, which obtains 72.8 as of the date of writing.

We find that $BERT_{LARGE}$ significantly outperforms $BERT_{BASE}$ across all tasks, especially those with very little training data. The effect of model size is explored more thoroughly in Section 5.2.

## 4.2 SQuAD v1.1

The Stanford Question Answering Dataset (SQuAD v1.1) is a collection of 100k crowdsourced question/answer pairs (Rajpurkar et al., 2016). Given a question and a passage from Wikipedia containing the answer, the task is to predict the answer text span in the passage.

As shown in Figure 1, in the question answering task, we represent the input question and passage as a single packed sequence, with the question using the A embedding and the passage using the B embedding. We only introduce a start vector $S \in R^H$ and an end vector $E \in R^H$ during fine-tuning. The probability of word $i$ being the start of the answer span is computed as a dot product between $T_i$ and $S$ followed by a softmax over all of the words in the paragraph: $P_i = \frac{e^{S \cdot T_i}}{\sum_j e^{S \cdot T_j}}$.

The analogous formula is used for the end of the answer span. The score of a candidate span from position $i$ to position $j$ is defined as $S \cdot T_i + E \cdot T_j$, and the maximum scoring span where $j \ge i$ is used as a prediction. The training objective is the sum of the log-likelihoods of the correct start and end positions. We fine-tune for 3 epochs with a learning rate of 5e-5 and a batch size of 32.

Table 2 shows top leaderboard entries as well as results from top published systems (Seo et al., 2017; Clark and Gardner, 2018; Peters et al., 2018a; Hu et al., 2018). The top results from the SQuAD leaderboard do not have up-to-date public system descriptions available,<sup>11</sup> and are allowed to use any public data when training their systems. We therefore use modest data augmentation in our system by first fine-tuning on TriviaQA (Joshi et al., 2017) befor fine-tuning on SQuAD.

Our best performing system outperforms the top leaderboard system by +1.5 F1 in ensembling and +1.3 F1 as a single system. In fact, our single BERT model outperforms the top ensemble system in terms of F1 score. Without TriviaQA fine-

----

<sup>9</sup>The GLUE data set distribution does not include the Test labels, and we only made a single GLUE evaluation server submission for each of $BERT_{BASE}$ and $BERT_{LARGE}$.

<sup>10</sup>https://gluebenchmark.com/leaderboard

<sup>11</sup>QANet is described in Yu et al. (2018), but the system has improved substantially after publication.





| System                                   | Dev<br/>EM | Dev<br/>F1 | Test<br/>EM | Test<br/>F1 |
| ---------------------------------------- | ---------- | ---------- | ----------- | ----------- |
| Top Leaderboard Systems (Dec 10th, 2018) |            |            |             |             |
| Human                                    | -          | -          | 82.3        | 91.2        |
| #1 Ensemble - nlnet                      | -          | -          | 86.0        | 91.7        |
| #2 Ensemble - QANet                      | -          | -          | 84.5        | 90.5        |
| Published                                |            |            |             |             |
| BiDAF+ELMo (Single)                      | -          | 85.6       | -           | 85.8        |
| R.M. Reader (Ensemble)                   | 81.2       | 87.9       | 82.3        | 88.5        |
| Ours                                     |            |            |             |             |
| BERTBASE (Single)                        | 80.8       | 88.5       | -           | -           |
| BERTLARGE (Single)                       | 84.1       | 90.9       | -           | -           |
| BERTLARGE (Ensemble)                     | 85.8       | 91.8       | -           | -           |
| BERTLARGE (Sgl.+TriviaQA)                | **84.2**   | **91.1**   | **85.1**    | **91.8**    |
| BERTLARGE (Ens.+TriviaQA)                | **86.2**   | **92.2**   | **87.4**    | **93.2**    |


Table 2: SQuAD 1.1 results. The BERT ensemble is 7x systems which use different pre-training checkpoints and fine-tuning seeds.

| System                                   | Dev<br/>EM | Dev<br/>F1 | Test<br/>EM | Test<br/>F1 |
| ---------------------------------------- | ---------- | ---------- | ----------- | ----------- |
| Top Leaderboard Systems (Dec 10th, 2018) |            |            |             |             |
| Human                                    | 86.3       | 89.0       | 86.9        | 89.5        |
| #1 Single - MIR-MRC (F-Net)              | -          | -          | 74.8        | 78.0        |
| #2 Single - nlnet                        | -          | -          | 74.2        | 77.1        |
| Published                                |            |            |             |             |
| unet (Ensemble)                          | -          | -          | 71.4        | 74.9        |
| SLQA+ (Single)                           | -          |            | 71.4        | 74.4        |
| Ours                                     |            |            |             |             |
| BERTLARGE (Single)                       | 78.7       | 81.9       | 80.0        | 83.1        |


Table 3: SQuAD 2.0 results. We exclude entries that use BERT as one of their components.

tuning data, we only lose 0.1-0.4 F1, still outperforming all existing systems by a wide margin.<sup>12</sup>

### 4.3 SQuAD v2.0

The SQuAD 2.0 task extends the SQuAD 1.1 problem definition by allowing for the possibility that no short answer exists in the provided paragraph, making the problem more realistic.

We use a simple approach to extend the SQuAD v1.1 BERT model for this task. We treat questions that do not have an answer as having an answer span with start and end at the `[CLS]` token. The probability space for the start and end answer span positions is extended to include the position of the `[CLS]` token. For prediction, we compare the score of the no-answer span: $s_{null} = S \cdot C + E \cdot C$ to the score of the best non-null span


<sup>12</sup>The TriviaQA data we used consists of paragraphs from TriviaQA-Wiki formed of the first 400 tokens in documents, that contain at least one of the provided possible answers.

| System                 | Dev      | Test     |
| ---------------------- | -------- | -------- |
| ESIM+GloVe             | 51.9     | 52.7     |
| ESIM+ELMo              | 59.1     | 59.2     |
| OpenAI GPT             | -        | 78.0     |
| BERTBASE               | 81.6     | -        |
| BERTLARGE              | **86.6** | **86.3** |
| Human (expert)†        | -        | 85.0     |
| Human (5 annotations)† | -        | 88.0     |


Table 4: SWAG Dev and Test accuracies. <sup>†</sup>Human performance is measured with 100 samples, as reported in the SWAG paper.

$s_{\hat{i},j} = \max_{j \ge i} S \cdot T_i + E \cdot T_j$. We predict a non-null answer when $s_{\hat{i},j} > s_{null} + \tau$, where the threshold $\tau$ is selected on the dev set to maximize F1. We did not use TriviaQA data for this model. We fine-tuned for 2 epochs with a learning rate of 5e-5 and a batch size of 48.

The results compared to prior leaderboard entries and top published work (Sun et al., 2018; Wang et al., 2018b) are shown in Table 3, excluding systems that use BERT as one of their components. We observe a +5.1 F1 improvement over the previous best system.

### 4.4 SWAG

The Situations With Adversarial Generations (SWAG) dataset contains 113k sentence-pair completion examples that evaluate grounded common-sense inference (Zellers et al., 2018). Given a sentence, the task is to choose the most plausible continuation among four choices.

When fine-tuning on the SWAG dataset, we construct four input sequences, each containing the concatenation of the given sentence (sentence A) and a possible continuation (sentence B). The only task-specific parameters introduced is a vector whose dot product with the `[CLS]` token representation $C$ denotes a score for each choice which is normalized with a softmax layer.

We fine-tune the model for 3 epochs with a learning rate of 2e-5 and a batch size of 16. Results are presented in Table 4. BERT LARGE outperforms the authors' baseline ESIM+ELMo system by +27.1% and OpenAI GPT by 8.3%.

## 5 Ablation Studies

In this section, we perform ablation experiments over a number of facets of BERT in order to better understand their relative importance. Additional





| Tasks        | Dev Set<br/>MNLI-m (Acc) | Dev Set<br/>QNLI (Acc) | Dev Set<br/>MRPC (Acc) | Dev Set<br/>SST-2 (Acc) | Dev Set<br/>SQuAD (F1) |
| ------------ | ------------------------ | ---------------------- | ---------------------- | ----------------------- | ---------------------- |
| BERTBASE     | 84.4                     | 88.4                   | 86.7                   | 92.7                    | 88.5                   |
| No NSP       | 83.9                     | 84.9                   | 86.5                   | 92.6                    | 87.9                   |
| LTR & No NSP | 82.1                     | 84.3                   | 77.5                   | 92.1                    | 77.8                   |
| + BiLSTM     | 82.1                     | 84.1                   | 75.7                   | 91.6                    | 84.9                   |


Table 5: Ablation over the pre-training tasks using the BERT<sub>BASE</sub> architecture. “No NSP” is trained without the next sentence prediction task. “LTR & No NSP” is trained as a left-to-right LM without the next sentence prediction, like OpenAI GPT. “+ BiLSTM” adds a randomly initialized BiLSTM on top of the “LTR + No NSP” model during fine-tuning.

ablation studies can be found in Appendix C.

## 5.1 Effect of Pre-training Tasks

We demonstrate the importance of the deep bidirectionality of BERT by evaluating two pre-training objectives using exactly the same pre-training data, fine-tuning scheme, and hyperparameters as BERT<sub>BASE</sub>:

**No NSP:** A bidirectional model which is trained using the “masked LM” (MLM) but without the “next sentence prediction” (NSP) task.

**LTR & No NSP:** A left-context-only model which is trained using a standard Left-to-Right (LTR) LM, rather than an MLM. The left-only constraint was also applied at fine-tuning, because removing it introduced a pre-train/fine-tune mismatch that degraded downstream performance. Additionally, this model was pre-trained without the NSP task. This is directly comparable to OpenAI GPT, but using our larger training dataset, our input representation, and our fine-tuning scheme.

We first examine the impact brought by the NSP task. In Table 5, we show that removing NSP hurts performance significantly on QNLI, MNLI, and SQuAD 1.1. Next, we evaluate the impact of training bidirectional representations by comparing “No NSP” to “LTR & No NSP”. The LTR model performs worse than the MLM model on all tasks, with large drops on MRPC and SQuAD.

For SQuAD it is intuitively clear that a LTR model will perform poorly at token predictions, since the token-level hidden states have no right-side context. In order to make a good faith attempt at strengthening the LTR system, we added a randomly initialized BiLSTM on top. This does significantly improve results on SQuAD, but the results are still far worse than those of the pre-trained bidirectional models. The BiLSTM hurts performance on the GLUE tasks.

We recognize that it would also be possible to train separate LTR and RTL models and represent each token as the concatenation of the two models, as ELMo does. However: (a) this is twice as expensive as a single bidirectional model; (b) this is non-intuitive for tasks like QA, since the RTL model would not be able to condition the answer on the question; (c) this it is strictly less powerful than a deep bidirectional model, since it can use both left and right context at every layer.

## 5.2 Effect of Model Size

In this section, we explore the effect of model size on fine-tuning task accuracy. We trained a number of BERT models with a differing number of layers, hidden units, and attention heads, while otherwise using the same hyperparameters and training procedure as described previously.

Results on selected GLUE tasks are shown in Table 6. In this table, we report the average Dev Set accuracy from 5 random restarts of fine-tuning. We can see that larger models lead to a strict accuracy improvement across all four datasets, even for MRPC which only has 3,600 labeled training examples, and is substantially different from the pre-training tasks. It is also perhaps surprising that we are able to achieve such significant improvements on top of models which are already quite large relative to the existing literature. For example, the largest Transformer explored in Vaswani et al. (2017) is (L=6, H=1024, A=16) with 100M parameters for the encoder, and the largest Transformer we have found in the literature is (L=64, H=512, A=2) with 235M parameters (Al-Rfou et al., 2018). By contrast, BERT<sub>BASE</sub> contains 110M parameters and BERT<sub>LARGE</sub> contains 340M parameters.

It has long been known that increasing the model size will lead to continual improvements on large-scale tasks such as machine translation and language modeling, which is demonstrated by the LM perplexity of held-out training data shown in Table 6. However, we believe that this is the first work to demonstrate convincingly that scaling to extreme model sizes also leads to large improvements on very small scale tasks, provided that the model has been sufficiently pre-trained. Peters et al. (2018b) presented



mixed results on the downstream task impact of increasing the pre-trained bi-LM size from two to four layers and Melamud et al. (2016) mentioned in passing that increasing hidden dimension size from 200 to 600 helped, but increasing further to 1,000 did not bring further improvements. Both of these prior works used a feature-based approach — we hypothesize that when the model is fine-tuned directly on the downstream tasks and uses only a very small number of randomly initialized additional parameters, the task-specific models can benefit from the larger, more expressive pre-trained representations even when downstream task data is very small.

## 5.3 Feature-based Approach with BERT

All of the BERT results presented so far have used the fine-tuning approach, where a simple classification layer is added to the pre-trained model, and all parameters are jointly fine-tuned on a downstream task. However, the feature-based approach, where fixed features are extracted from the pre-trained model, has certain advantages. First, not all tasks can be easily represented by a Transformer encoder architecture, and therefore require a task-specific model architecture to be added. Second, there are major computational benefits to pre-compute an expensive representation of the training data once and then run many experiments with cheaper models on top of this representation.

In this section, we compare the two approaches by applying BERT to the CoNLL-2003 Named Entity Recognition (NER) task (Tjong Kim Sang and De Meulder, 2003). In the input to BERT, we use a case-preserving WordPiece model, and we include the maximal document context provided by the data. Following standard practice, we formulate this as a tagging task but do not use a CRF

| Hyperparams<br/>#L | Hyperparams<br/>#H | Hyperparams<br/>#A | Hyperparams<br/>LM ( ppl) | Dev Set Accuracy<br/>MNLI-m | Dev Set Accuracy<br/>MRPC | Dev Set Accuracy<br/>SST-2 |
| ------------------ | ------------------ | ------------------ | ------------------------- | --------------------------- | ------------------------- | -------------------------- |
| 3                  | 768                | 12                 | 5.84                      | 77.9                        | 79.8                      | 88.4                       |
| 6                  | 768                | 3                  | 5.24                      | 80.6                        | 82.2                      | 90.7                       |
| 6                  | 768                | 12                 | 4.68                      | 81.9                        | 84.8                      | 91.3                       |
| 12                 | 768                | 12                 | 3.99                      | 84.4                        | 86.7                      | 92.9                       |
| 12                 | 1024               | 16                 | 3.54                      | 85.7                        | 86.9                      | 93.3                       |
| 24                 | 1024               | 16                 | 3.23                      | 86.6                        | 87.8                      | 93.7                       |


Table 6: Ablation over BERT model size. #L = the number of layers; #H = hidden size; #A = number of attention heads. “LM (ppl)” is the masked LM perplexity of held-out training data.

| System                            | Dev F1 | Test F1 |
| --------------------------------- | ------ | ------- |
| ELMo (Peters et al., 2018a)       | 95.7   | 92.2    |
| CVT (Clark et al., 2018)          | -      | 92.6    |
| CSE (Akbik et al., 2018)          | -      | 93.1    |
| Fine-tuning approach              |        |         |
| BERTLARGE                         | 96.6   | 92.8    |
| BERTBASE                          | 96.4   | 92.4    |
| Feature-based approach (BERTBASE) |        |         |
| Embeddings                        | 91.0   | -       |
| Second-to-Last Hidden             | 95.6   | -       |
| Last Hidden                       | 94.9   | -       |
| Weighted Sum Last Four Hidden     | 95.9   | -       |
| Concat Last Four Hidden           | 96.1   | -       |
| Weighted Sum All 12 Layers        | 95.5   | -       |


Table 7: CoNLL-2003 Named Entity Recognition results. Hyperparameters were selected using the Dev set. The reported Dev and Test scores are averaged over 5 random restarts using those hyperparameters.

layer in the output. We use the representation of the first sub-token as the input to the token-level classifier over the NER label set.

To ablate the fine-tuning approach, we apply the feature-based approach by extracting the activations from one or more layers *without* fine-tuning any parameters of BERT. These contextual embeddings are used as input to a randomly initialized two-layer 768-dimensional BiLSTM before the classification layer.

Results are presented in Table 7. BERT<sub>LARGE</sub> performs competitively with state-of-the-art methods. The best performing method concatenates the token representations from the top four hidden layers of the pre-trained Transformer, which is only 0.3 F1 behind fine-tuning the entire model. This demonstrates that BERT is effective for both fine-tuning and feature-based approaches.

## 6 Conclusion

Recent empirical improvements due to transfer learning with language models have demonstrated that rich, unsupervised pre-training is an integral part of many language understanding systems. In particular, these results enable even low-resource tasks to benefit from deep unidirectional architectures. Our major contribution is further generalizing these findings to deep *bidirectional* architectures, allowing the same pre-trained model to successfully tackle a broad set of NLP tasks.



## References

Alan Akbik, Duncan Blythe, and Roland Vollgraf. 2018. Contextual string embeddings for sequence labeling. In *Proceedings of the 27th International Conference on Computational Linguistics*, pages 1638–1649.

Rami Al-Rfou, Dokook Choe, Noah Constant, Mandy Guo, and Llion Jones. 2018. Character-level language modeling with deeper self-attention. *arXiv preprint arXiv:1808.04444*.

Rie Kubota Ando and Tong Zhang. 2005. A framework for learning predictive structures from multiple tasks and unlabeled data. *Journal of Machine Learning Research*, 6(Nov):1817–1853.

Luisa Bentivogli, Bernardo Magnini, Ido Dagan, Hoa Trang Dang, and Danilo Giampiccolo. 2009. The fifth PASCAL recognizing textual entailment challenge. In *TAC*. NIST.

John Blitzer, Ryan McDonald, and Fernando Pereira. 2006. Domain adaptation with structural correspondence learning. In *Proceedings of the 2006 conference on empirical methods in natural language processing*, pages 120–128. Association for Computational Linguistics.

Samuel R. Bowman, Gabor Angeli, Christopher Potts, and Christopher D. Manning. 2015. A large annotated corpus for learning natural language inference. In *EMNLP*. Association for Computational Linguistics.

Peter F Brown, Peter V Desouza, Robert L Mercer, Vincent J Della Pietra, and Jenifer C Lai. 1992. Class-based n-gram models of natural language. *Computational linguistics*, 18(4):467–479.

Daniel Cer, Mona Diab, Eneko Agirre, Inigo Lopez-Gazpio, and Lucia Specia. 2017. Semeval-2017 task 1: Semantic textual similarity multilingual and crosslingual focused evaluation. In *Proceedings of the 11th International Workshop on Semantic Evaluation (SemEval-2017)*, pages 1–14, Vancouver, Canada. Association for Computational Linguistics.

Ciprian Chelba, Tomas Mikolov, Mike Schuster, Qi Ge, Thorsten Brants, Phillipp Koehn, and Tony Robinson. 2013. One billion word benchmark for measuring progress in statistical language modeling. *arXiv preprint arXiv:1312.3005*.

Z. Chen, H. Zhang, X. Zhang, and L. Zhao. 2018. Quora question pairs.

Christopher Clark and Matt Gardner. 2018. Simple and effective multi-paragraph reading comprehension. In *ACL*.

Kevin Clark, Minh-Thang Luong, Christopher D Manning, and Quoc Le. 2018. Semi-supervised sequence modeling with cross-view training. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing*, pages 1914–1925.

Ronan Collobert and Jason Weston. 2008. A unified architecture for natural language processing: Deep neural networks with multitask learning. In *Proceedings of the 25th international conference on Machine learning*, pages 160–167. ACM.

Alexis Conneau, Douwe Kiela, Holger Schwenk, Loïc Barrault, and Antoine Bordes. 2017. Supervised learning of universal sentence representations from natural language inference data. In *Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing*, pages 670–680, Copenhagen, Denmark. Association for Computational Linguistics.

Andrew M Dai and Quoc V Le. 2015. Semi-supervised sequence learning. In *Advances in neural information processing systems*, pages 3079–3087.

J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei. 2009. ImageNet: A Large-Scale Hierarchical Image Database. In *CVPR09*.

William B Dolan and Chris Brockett. 2005. Automatically constructing a corpus of sentential paraphrases. In *Proceedings of the Third International Workshop on Paraphrasing (IWP2005)*.

William Fedus, Ian Goodfellow, and Andrew M Dai. 2018. Maskgan: Better text generation via filling in the_. *arXiv preprint arXiv:1801.07736*.

Dan Hendrycks and Kevin Gimpel. 2016. Bridging nonlinearities and stochastic regularizers with gaussian error linear units. *CoRR*, abs/1606.08415.

Felix Hill, Kyunghyun Cho, and Anna Korhonen. 2016. Learning distributed representations of sentences from unlabelled data. In *Proceedings of the 2016 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*. Association for Computational Linguistics.

Jeremy Howard and Sebastian Ruder. 2018. Universal language model fine-tuning for text classification. In *ACL*. Association for Computational Linguistics.

Minghao Hu, Yuxing Peng, Zhen Huang, Xipeng Qiu, Furu Wei, and Ming Zhou. 2018. Reinforced mnemonic reader for machine reading comprehension. In *IJCAI*.

Yacine Jernite, Samuel R. Bowman, and David Sontag. 2017. Discourse-based objectives for fast unsupervised sentence representation learning. *CoRR*, abs/1705.00557.



Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. 2017. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension. In *ACL*.

Ryan Kiros, Yukun Zhu, Ruslan R Salakhutdinov, Richard Zemel, Raquel Urtasun, Antonio Torralba, and Sanja Fidler. 2015. Skip-thought vectors. In *Advances in neural information processing systems*, pages 3294–3302.

Quoc Le and Tomas Mikolov. 2014. Distributed representations of sentences and documents. In *International Conference on Machine Learning*, pages 1188–1196.

Hector J Levesque, Ernest Davis, and Leora Morgenstern. 2011. The winograd schema challenge. In *Aaai spring symposium: Logical formalizations of commonsense reasoning*, volume 46, page 47.

Lajanugen Logeswaran and Honglak Lee. 2018. An efficient framework for learning sentence representations. In *International Conference on Learning Representations*.

Bryan McCann, James Bradbury, Caiming Xiong, and Richard Socher. 2017. Learned in translation: Contextualized word vectors. In *NIPS*.

Oren Melamud, Jacob Goldberger, and Ido Dagan. 2016. context2vec: Learning generic context embedding with bidirectional LSTM. In *CoNLL*.

Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg S Corrado, and Jeff Dean. 2013. Distributed representations of words and phrases and their compositionality. In *Advances in Neural Information Processing Systems 26*, pages 3111–3119. Curran Associates, Inc.

Andriy Mnih and Geoffrey E Hinton. 2009. A scalable hierarchical distributed language model. In D. Koller, D. Schuurmans, Y. Bengio, and L. Bottou, editors, *Advances in Neural Information Processing Systems 21*, pages 1081–1088. Curran Associates, Inc.

Ankur P Parikh, Oscar Täckström, Dipanjan Das, and Jakob Uszkoreit. 2016. A decomposable attention model for natural language inference. In *EMNLP*.

Jeffrey Pennington, Richard Socher, and Christopher D. Manning. 2014. Glove: Global vectors for word representation. In *Empirical Methods in Natural Language Processing (EMNLP)*, pages 1532–1543.

Matthew Peters, Waleed Ammar, Chandra Bhagavatula, and Russell Power. 2017. Semi-supervised sequence tagging with bidirectional language models. In *ACL*.

Matthew Peters, Mark Neumann, Mohit Iyyer, Matt Gardner, Christopher Clark, Kenton Lee, and Luke Zettlemoyer. 2018a. Deep contextualized word representations. In *NAACL*.

Matthew Peters, Mark Neumann, Luke Zettlemoyer, and Wen-tau Yih. 2018b. Dissecting contextual word embeddings: Architecture and representation. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing*, pages 1499–1509.

Alec Radford, Karthik Narasimhan, Tim Salimans, and Ilya Sutskever. 2018. Improving language understanding with unsupervised learning. Technical report, OpenAI.

Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. 2016. Squad: 100,000+ questions for machine comprehension of text. In *Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing*, pages 2383–2392.

Minjoon Seo, Aniruddha Kembhavi, Ali Farhadi, and Hannaneh Hajishirzi. 2017. Bidirectional attention flow for machine comprehension. In *ICLR*.

Richard Socher, Alex Perelygin, Jean Wu, Jason Chuang, Christopher D Manning, Andrew Ng, and Christopher Potts. 2013. Recursive deep models for semantic compositionality over a sentiment treebank. In *Proceedings of the 2013 conference on empirical methods in natural language processing*, pages 1631–1642.

Fu Sun, Linyang Li, Xipeng Qiu, and Yang Liu. 2018. U-net: Machine reading comprehension with unanswerable questions. *arXiv preprint arXiv:1810.06638*.

Wilson L Taylor. 1953. Cloze procedure: A new tool for measuring readability. *Journalism Bulletin*, 30(4):415–433.

Erik F Tjong Kim Sang and Fien De Meulder. 2003. Introduction to the conll-2003 shared task: Language-independent named entity recognition. In *CoNLL*.

Joseph Turian, Lev Ratinov, and Yoshua Bengio. 2010. Word representations: A simple and general method for semi-supervised learning. In *Proceedings of the 48th Annual Meeting of the Association for Computational Linguistics*, ACL '10, pages 384–394.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Lukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In *Advances in Neural Information Processing Systems*, pages 6000–6010.

Pascal Vincent, Hugo Larochelle, Yoshua Bengio, and Pierre-Antoine Manzagol. 2008. Extracting and composing robust features with denoising autoencoders. In *Proceedings of the 25th international conference on Machine learning*, pages 1096–1103. ACM.

Alex Wang, Amanpreet Singh, Julian Michael, Felix Hill, Omer Levy, and Samuel Bowman. 2018a. Glue: A multi-task benchmark and analysis platform



for natural language understanding. In *Proceedings of the 2018 EMNLP Workshop BlackboxNLP: Analyzing and Interpreting Neural Networks for NLP*, pages 353–355.

Wei Wang, Ming Yan, and Chen Wu. 2018b. Multi-granularity hierarchical attention fusion networks for reading comprehension and question answering. In *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. Association for Computational Linguistics.

Alex Warstadt, Amanpreet Singh, and Samuel R Bowman. 2018. Neural network acceptability judgments. *arXiv preprint arXiv:1805.12471*.

Adina Williams, Nikita Nangia, and Samuel R Bowman. 2018. A broad-coverage challenge corpus for sentence understanding through inference. In *NAACL*.

Yonghui Wu, Mike Schuster, Zhifeng Chen, Quoc V Le, Mohammad Norouzi, Wolfgang Macherey, Maxim Krikun, Yuan Cao, Qin Gao, Klaus Macherey, et al. 2016. Google’s neural machine translation system: Bridging the gap between human and machine translation. *arXiv preprint arXiv:1609.08144*.

Jason Yosinski, Jeff Clune, Yoshua Bengio, and Hod Lipson. 2014. How transferable are features in deep neural networks? In *Advances in neural information processing systems*, pages 3320–3328.

Adams Wei Yu, David Dohan, Minh-Thang Luong, Rui Zhao, Kai Chen, Mohammad Norouzi, and Quoc V Le. 2018. QANet: Combining local convolution with global self-attention for reading comprehension. In *ICLR*.

Rowan Zellers, Yonatan Bisk, Roy Schwartz, and Yejin Choi. 2018. Swag: A large-scale adversarial dataset for grounded commonsense inference. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)*.

Yukun Zhu, Ryan Kiros, Rich Zemel, Ruslan Salakhutdinov, Raquel Urtasun, Antonio Torralba, and Sanja Fidler. 2015. Aligning books and movies: Towards story-like visual explanations by watching movies and reading books. In *Proceedings of the IEEE international conference on computer vision*, pages 19–27.

## Appendix for “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding”

We organize the appendix into three sections:

* Additional implementation details for BERT are presented in Appendix A;
* Additional details for our experiments are presented in Appendix B; and
* Additional ablation studies are presented in Appendix C.

We present additional ablation studies for BERT including:

– Effect of Number of Training Steps; and
– Ablation for Different Masking Procedures.

## A Additional Details for BERT

### A.1 Illustration of the Pre-training Tasks

We provide examples of the pre-training tasks in the following.

**Masked LM and the Masking Procedure** Assuming the unlabeled sentence is `my dog is hairy`, and during the random masking procedure we chose the 4-th token (which corresponding to `hairy`), our masking procedure can be further illustrated by

* 80% of the time: Replace the word with the `[MASK]` token, e.g., `my dog is hairy` → `my dog is [MASK]`
* 10% of the time: Replace the word with a random word, e.g., `my dog is hairy` → `my dog is apple`
* 10% of the time: Keep the word unchanged, e.g., `my dog is hairy` → `my dog is hairy`. The purpose of this is to bias the representation towards the actual observed word.

The advantage of this procedure is that the Transformer encoder does not know which words it will be asked to predict or which have been replaced by random words, so it is forced to keep a distributional contextual representation of *every* input token. Additionally, because random replacement only occurs for 1.5% of all tokens (i.e., 10% of 15%), this does not seem to harm the model’s language understanding capability. In Section C.2, we evaluate the impact this procedure.

Compared to standard langauge model training, the masked LM only make predictions on 15% of tokens in each batch, which suggests that more pre-training steps may be required for the model



```mermaid
graph BT
    subgraph BERT ["BERT (Ours)"]
        direction BT
        E1["E₁"]
        E2["E₂"]
        EN["Eₙ"]
        
        T1["T₁"]
        T2["T₂"]
        TN["Tₙ"]
        
        subgraph BERT_Layers [" "]
            direction BT
            L1a["Trm"]
            L1b["Trm"]
            L1c["Trm"]
            L2a["Trm"]
            L2b["Trm"]
            L2c["Trm"]
            L3a["Trm"]
            L3b["Trm"]
            L3c["Trm"]
        end
        
        E1 --> L1a
        E1 --> L1b
        E1 --> L1c
        E2 --> L1a
        E2 --> L1b
        E2 --> L1c
        EN --> L1a
        EN --> L1b
        EN --> L1c
        
        L1a --> T1
        L1b --> T2
        L1c --> TN
        
        L1a --> L2a
        L1b --> L2a
        L1c --> L2b
        L2a --> L3a
        L2b --> L3a
        L2c --> L3b
        L3a --> L3c
        L2a --> L3c
        L2b --> L3b
    end

    subgraph OpenAI_GPT ["OpenAI GPT"]
        direction BT
        E1_2["E₁"]
        E2_2["E₂"]
        EN_2["Eₙ"]
        
        T1_2["T₁"]
        T2_2["T₂"]
        TN_2["Tₙ"]
        
        subgraph OpenAI_Layers [" "]
            direction BT
            L1a_2["Trm"]
            L1b_2["Trm"]
            L1c_2["Trm"]
            L2a_2["Trm"]
            L2b_2["Trm"]
            L2c_2["Trm"]
            L3a_2["Trm"]
            L3b_2["Trm"]
            L3c_2["Trm"]
        end
        
        E1_2 --> L1a_2
        E1_2 --> L1b_2
        E1_2 --> L1c_2
        E2_2 --> L1a_2
        E2_2 --> L1b_2
        E2_2 --> L1c_2
        EN_2 --> L1a_2
        EN_2 --> L1b_2
        EN_2 --> L1c_2
        L1a_2 --> T1_2
        L1b_2 --> T2_2
        L1c_2 --> TN_2
        
        L1a_2 --> L2a_2
        L1b_2 --> L2a_2
        L1c_2 --> L2b_2
        L2a_2 --> L3a_2
        L2b_2 --> L3a_2
        L2c_2 --> L3b_2
        L3a_2 --> L3c_2
        L2a_2 --> L3c_2
        L2b_2 --> L3b_2
    end

    subgraph ELMo ["ELMo"]
        direction BT
        E1_3["E₁"]
        E2_3["E₂"]
        EN_3["Eₙ"]
        
        subgraph ELMo_Layers [" "]
            direction BT
            L1a_3["Lstm"]
            L1b_3["Lstm"]
            L1c_3["Lstm"]
            L2a_3["Lstm"]
            L2b_3["Lstm"]
            L2c_3["Lstm"]
            L3a_3["Lstm"]
            L3b_3["Lstm"]
            L3c_3["Lstm"]
        end
        
        E1_3 --> L1a_3
        E1_3 --> L1b_3
        E1_3 --> L1c_3
        E2_3 --> L1a_3
        E2_3 --> L1b_3
        E2_3 --> L1c_3
        EN_3 --> L1a_3
        EN_3 --> L1b_3
        EN_3 --> L1c_3
        
        L1a_3 --> L1b_3
        L1b_3 --> L1c_3
        L1a_3 --> L2a_3
        L1b_3 --> L2a_3
        L1c_3 --> L2b_3
        L2a_3 --> L3a_3
        L2b_3 --> L3a_3
        L2c_3 --> L3b_3
        L3a_3 --> L3c_3
        L2a_3 --> L3c_3
        L2b_3 --> L3b_3
    end
```

Figure 3: Differences in pre-training model architectures. BERT uses a bidirectional Transformer. OpenAI GPT uses a left-to-right Transformer. ELMo uses the concatenation of independently trained left-to-right and right-to-left LSTMs to generate features for downstream tasks. Among the three, only BERT representations are jointly conditioned on both left and right context in all layers. In addition to the architecture differences, BERT and OpenAI GPT are fine-tuning approaches, while ELMo is a feature-based approach.

to converge. In Section C.1 we demonstrate that MLM does converge marginally slower than a left-to-right model (which predicts every token), but the empirical improvements of the MLM model far outweigh the increased training cost.

**Next Sentence Prediction** The next sentence prediction task can be illustrated in the following examples.

```text
Input  = [CLS] the man went to [MASK] store [SEP]
          he bought a gallon [MASK] milk [SEP]
Label  = IsNext
```

```text
Input  = [CLS] the man [MASK] to the store [SEP]
          penguin [MASK] are flight ##less birds [SEP]
Label  = NotNext
```

## A.2 Pre-training Procedure

To generate each training input sequence, we sample two spans of text from the corpus, which we refer to as “sentences” even though they are typically much longer than single sentences (but can be shorter also). The first sentence receives the A embedding and the second receives the B embedding. 50% of the time B is the actual next sentence that follows A and 50% of the time it is a random sentence, which is done for the “next sentence prediction” task. They are sampled such that the combined length is $\le 512$ tokens. The LM masking is applied after WordPiece tokenization with a uniform masking rate of 15%, and no special consideration given to partial word pieces.

We train with batch size of 256 sequences (256 sequences $\times$ 512 tokens = 128,000 tokens/batch) for 1,000,000 steps, which is approximately 40 epochs over the 3.3 billion word corpus. We use Adam with learning rate of 1e-4, $\beta_1 = 0.9$, $\beta_2 = 0.999$, L2 weight decay of 0.01, learning rate warmup over the first 10,000 steps, and linear decay of the learning rate. We use a dropout probability of 0.1 on all layers. We use a `gelu` activation (Hendrycks and Gimpel, 2016) rather than the standard `relu`, following OpenAI GPT. The training loss is the sum of the mean masked LM likelihood and the mean next sentence prediction likelihood.

Training of $BERT_{BASE}$ was performed on 4 Cloud TPUs in Pod configuration (16 TPU chips total).<sup>13</sup> Training of $BERT_{LARGE}$ was performed on 16 Cloud TPUs (64 TPU chips total). Each pre-training took 4 days to complete.

Longer sequences are disproportionately expensive because attention is quadratic to the sequence length. To speed up pretraing in our experiments, we pre-train the model with sequence length of 128 for 90% of the steps. Then, we train the rest 10% of the steps of sequence of 512 to learn the positional embeddings.

## A.3 Fine-tuning Procedure

For fine-tuning, most model hyperparameters are the same as in pre-training, with the exception of the batch size, learning rate, and number of training epochs. The dropout probability was always kept at 0.1. The optimal hyperparameter values are task-specific, but we found the following range of possible values to work well across all tasks:

- **Batch size:** 16, 32

<sup>13</sup>https://cloudplatform.googleblog.com/2018/06/Cloud-TPU-now-offers-preemptible-pricing-and-global-availability.html



* **Learning rate (Adam):** 5e-5, 3e-5, 2e-5
* **Number of epochs:** 2, 3, 4

We also observed that large data sets (e.g., 100k+ labeled training examples) were far less sensitive to hyperparameter choice than small data sets. Fine-tuning is typically very fast, so it is reasonable to simply run an exhaustive search over the above parameters and choose the model that performs best on the development set.

### A.4 Comparison of BERT, ELMo ,and OpenAI GPT

Here we studies the differences in recent popular representation learning models including ELMo, OpenAI GPT and BERT. The comparisons between the model architectures are shown visually in Figure 3. Note that in addition to the architecture differences, BERT and OpenAI GPT are fine-tuning approaches, while ELMo is a feature-based approach.

The most comparable existing pre-training method to BERT is OpenAI GPT, which trains a left-to-right Transformer LM on a large text corpus. In fact, many of the design decisions in BERT were intentionally made to make it as close to GPT as possible so that the two methods could be minimally compared. The core argument of this work is that the bi-directionality and the two pre-training tasks presented in Section 3.1 account for the majority of the empirical improvements, but we do note that there are several other differences between how BERT and GPT were trained:

* GPT is trained on the BooksCorpus (800M words); BERT is trained on the BooksCorpus (800M words) and Wikipedia (2,500M words).
* GPT uses a sentence separator (`[SEP]`) and classifier token (`[CLS]`) which are only introduced at fine-tuning time; BERT learns `[SEP]`, `[CLS]` and sentence A/B embeddings during pre-training.
* GPT was trained for 1M steps with a batch size of 32,000 words; BERT was trained for 1M steps with a batch size of 128,000 words.
* GPT used the same learning rate of 5e-5 for all fine-tuning experiments; BERT chooses a task-specific fine-tuning learning rate which performs the best on the development set.

To isolate the effect of these differences, we perform ablation experiments in Section 5.1 which demonstrate that the majority of the improvements are in fact coming from the two pre-training tasks and the bidirectionality they enable.

### A.5 Illustrations of Fine-tuning on Different Tasks

The illustration of fine-tuning BERT on different tasks can be seen in Figure 4. Our task-specific models are formed by incorporating BERT with one additional output layer, so a minimal number of parameters need to be learned from scratch. Among the tasks, (a) and (b) are sequence-level tasks while (c) and (d) are token-level tasks. In the figure, $E$ represents the input embedding, $T_i$ represents the contextual representation of token $i$, `[CLS]` is the special symbol for classification output, and `[SEP]` is the special symbol to separate non-consecutive token sequences.

## B Detailed Experimental Setup

### B.1 Detailed Descriptions for the GLUE Benchmark Experiments.

Our GLUE results in Table1 are obtained from `https://gluebenchmark.com/leaderboard` and `https://blog.openai.com/language-unsupervised`. The GLUE benchmark includes the following datasets, the descriptions of which were originally summarized in Wang et al. (2018a):

**MNLI** Multi-Genre Natural Language Inference is a large-scale, crowdsourced entailment classification task (Williams et al., 2018). Given a pair of sentences, the goal is to predict whether the second sentence is an *entailment*, *contradiction*, or *neutral* with respect to the first one.

**QQP** Quora Question Pairs is a binary classification task where the goal is to determine if two questions asked on Quora are semantically equivalent (Chen et al., 2018).

**QNLI** Question Natural Language Inference is a version of the Stanford Question Answering Dataset (Rajpurkar et al., 2016) which has been converted to a binary classification task (Wang et al., 2018a). The positive examples are (question, sentence) pairs which do contain the correct answer, and the negative examples are (question, sentence) from the same paragraph which do not contain the answer.



```mermaid
graph BT
    subgraph "(a) Sentence Pair Classification Tasks: MNLI, QQP, QNLI, STS-B, MRPC, RTE, SWAG"
        direction BT
        S1_Toks["[CLS] Tok 1 ... Tok N [SEP] Tok 1 ... Tok M"]
        S1_Toks -->|"(a) Sentence 1"| BERT
        S1_Toks -->|"(a) Sentence 2"| BERT
        
        subgraph BERT_Internal ["BERT"]
            direction TB
            C["C"] --- T1["T₁"] --- Dots1["..."] --- TN["Tₙ"] --- TSep["T[SEP]"] --- T1p["T₁′"] --- Dots2["..."] --- TMp["Tₘ′"]
            ECLS["E[CLS]"] --- E1["E₁"] --- Dots3["..."] --- EN["Eₙ"] --- ESep["E[SEP]"] --- E1p["E₁′"] --- Dots4["..."] --- EMp["Eₘ′"]
        end
        
        BERT_Internal -->|"(a) Class Label"| CLS_Label["Class Label"]
    end

    style BERT fill:#e1f5fe,stroke:#01579b
    style BERT_Internal fill:none,stroke:none
    style C fill:#d5e8d4,stroke:#82b366
    style T1 fill:#d5e8d4,stroke:#82b366
    style T_N fill:#d5e8d4,stroke:#82b366
    style T_SEP fill:#d5e8d4,stroke:#82b366
    style T1p fill:#d5e8d4,stroke:#82b366
    style T_Mp fill:#d5e8d4,stroke:#82b366
    style E_CLS fill:#fff9c4,stroke:#fbc02d
    style E_1 fill:#fff9c4,stroke:#fbc02d
    style E_N fill:#fff9c4,stroke:#fbc02d
    style E_SEP fill:#fff9c4,stroke:#fbc02d
    style E_1p fill:#fff9c4,stroke:#fbc02d
    style E_Mp fill:#fff9c4,stroke:#fbc02d
    style S1_Toks fill:#f8cecc,stroke:#b85450
```

```mermaid
graph BT
    subgraph "(b) Single Sentence Classification Tasks: SST-2, CoLA"
        direction BT
        S1_Toks["[CLS] Tok 1 Tok 2 ... Tok N"]
        S1_Toks -->|"(b) Single Sentence"| BERT
        subgraph BERT_Internal ["BERT"]
            direction TB
            C["C"] --- T1["T₁"] --- T2["T₂"] --- Dots1["..."] --- TN["Tₙ"]
            ECLS["E[CLS]"] --- E1["E₁"] --- E2["E₂"] --- Dots2["..."] --- EN["Eₙ"]
        end
        BERT_Internal -->|"(b) Class Label"| CLS_Label["Class Label"]
    end

    style BERT fill:#e1f5fe,stroke:#01579b
    style BERT_Internal fill:none,stroke:none
    style C fill:#d5e8d4,stroke:#82b366
    style T1 fill:#d5e8d4,stroke:#82b366
    style T2 fill:#d5e8d4,stroke:#82b366
    style TN fill:#d5e8d4,stroke:#82b366
    style E_CLS fill:#fff9c4,stroke:#fbc02d
    style E_1 fill:#fff9c4,stroke:#fbc02d
    style E_2 fill:#fff9c4,stroke:#fbc02d
    style E_N fill:#fff9c4,stroke:#fbc02d
    style S1_Toks fill:#f8cecc,stroke:#b85450
```

```mermaid
graph BT
    subgraph "(c) Question Answering Tasks: SQuAD v1.1"
        direction BT
        Q_Toks["[CLS] Tok 1 ... Tok N [SEP] Tok 1 ... Tok M"]
        Q_Toks -->|"(c) Question"| BERT
        subgraph BERT_Internal ["BERT"]
            direction TB
            C["C"] --- T1["T₁"] --- Dots1["..."] --- TN["Tₙ"] --- TSep["T[SEP]"] --- T1p["T₁′"] --- Dots2["..."] --- TMp["Tₘ′"]
            ECLS["E[CLS]"] --- E1["E₁"] --- E2["E₂"] --- Dots3["..."] --- EN["Eₙ"] --- ESEP["E[SEP]"] --- E1p["E₁′"] --- Dots4["..."] --- EMp["Eₘ′"]
        end
        BERT_Internal -->|"(c) Start/End Span"| Span1["Start/End Span"]
    end

    style BERT fill:#e1f5fe,stroke:#01579b
    style BERT_Internal fill:none,stroke:none
    style C fill:#d5e8d4,stroke:#82b366
    style T1 fill:#d5e8d4,stroke:#82b366
    style T_N fill:#d5e8d4,stroke:#82b366
    style T_SEP fill:#d5e8d4,stroke:#82b366
    style T1p fill:#d5e8d4,stroke:#82b366
    style E_CLS fill:#fff9c4,stroke:#fbc02d
    style E_1 fill:#fff9c4,stroke:#fbc02d
    style E_N fill:#fff9c4,stroke:#fbc02d
    style E_SEP fill:#fff9c4,stroke:#fbc02d
    style E1p fill:#fff9c4,stroke:#fbc02d
    style E_Mp fill:#fff9c4,stroke:#fbc02d
    style Q_Toks fill:#f8cecc,stroke:#b85450
```

```mermaid
graph BT
    subgraph "(d) Single Sentence Tagging Tasks: CoNLL-2003 NER"
        direction BT
        S1_Toks["[CLS] Tok 1 Tok 2 ... Tok N"]
        S1_Toks -->|"(d) Single Sentence"| BERT
        subgraph BERT_Internal ["BERT"]
            direction TB
            C["C"] --- T1["T₁"] --- T2["T₂"] --- Dots1["..."] --- TN["Tₙ"]
            ECLS["E[CLS]"] --- E1["E₁"] --- E2["E₂"] --- Dots2["..."] --- EN["Eₙ"]
        end
        BERT_Internal -->|"(d) O B-PER O"| Tag1["O"]
        BERT_Internal -->|"(d) B-PER"| Tag2["B-PER"]
        BERT_Internal -->|"(d) ..."| Dots3["..."]
        BERT_Internal -->|"(d) O"| Tag3["O"]
    end

    style BERT fill:#e1f5fe,stroke:#01579b
    style BERT_Internal fill:none,stroke:none
    style C fill:#d5e8d4,stroke:#82b366
    style T1 fill:#d5e8d4,stroke:#82b366
    style T2 fill:#d5e8d4,stroke:#82b366
    style TN fill:#d5e8d4,stroke:#82b366
    style E_CLS fill:#fff9c4,stroke:#fbc02d
    style E_1 fill:#fff9c4,stroke:#fbc02d
    style E_2 fill:#fff9c4,stroke:#fbc02d
    style E_N fill:#fff9c4,stroke:#fbc02d
    style S1_Toks fill:#f8cecc,stroke:#b85450
```

Figure 4: Illustrations of Fine-tuning BERT on Different Tasks.

**SST-2** The Stanford Sentiment Treebank is a binary single-sentence classification task consisting of sentences extracted from movie reviews with human annotations of their sentiment (Socher et al., 2013).

**CoLA** The Corpus of Linguistic Acceptability is a binary single-sentence classification task, where the goal is to predict whether an English sentence is linguistically "acceptable" or not (Warstadt et al., 2018).

**STS-B** The Semantic Textual Similarity Benchmark is a collection of sentence pairs drawn from news headlines and other sources (Cer et al., 2017). They were annotated with a score from 1 to 5 denoting how similar the two sentences are in terms of semantic meaning.

**MRPC** Microsoft Research Paraphrase Corpus consists of sentence pairs automatically extracted from online news sources, with human annotations for whether the sentences in the pair are semantically equivalent (Dolan and Brockett, 2005).

**RTE** Recognizing Textual Entailment is a binary entailment task similar to MNLI, but with much less training data (Bentivogli et al., 2009).<sup>14</sup>

**WNLI** Winograd NLI is a small natural language inference dataset (Levesque et al., 2011). The GLUE webpage notes that there are issues with the construction of this dataset,<sup>15</sup> and every trained system that's been submitted to GLUE has performed worse than the 65.1 baseline accuracy of predicting the majority class. We therefore exclude this set to be fair to OpenAI GPT. For our GLUE submission, we always predicted the ma-

<sup>14</sup>Note that we only report single-task fine-tuning results in this paper. A multitask fine-tuning approach could potentially push the performance even further. For example, we did observe substantial improvements on RTE from multi-task training with MNLI.

<sup>15</sup>`https://gluebenchmark.com/faq`



jority class.

## C Additional Ablation Studies

### C.1 Effect of Number of Training Steps

Figure 5 presents MNLI Dev accuracy after fine-tuning from a checkpoint that has been pre-trained for $k$ steps. This allows us to answer the following questions:

1. Question: Does BERT really need such a large amount of pre-training (128,000 words/batch * 1,000,000 steps) to achieve high fine-tuning accuracy?
   Answer: Yes, BERT<sub>BASE</sub> achieves almost 1.0% additional accuracy on MNLI when trained on 1M steps compared to 500k steps.

2. Question: Does MLM pre-training converge slower than LTR pre-training, since only 15% of words are predicted in each batch rather than every word?
   Answer: The MLM model does converge slightly slower than the LTR model. However, in terms of absolute accuracy the MLM model begins to outperform the LTR model almost immediately.

### C.2 Ablation for Different Masking Procedures

In Section 3.1, we mention that BERT uses a mixed strategy for masking the target tokens when pre-training with the masked language model (MLM) objective. The following is an ablation study to evaluate the effect of different masking strategies.

| Pre-training Steps (Thousands) | BERTBASE (Masked LM) — MNLI Dev Accuracy | BERTBASE (Left-to-Right) — MNLI Dev Accuracy |
| ------------------------------ | ---------------------------------------- | -------------------------------------------- |
| 100                            | 78.5                                     | 79.7                                         |
| 150                            | 80.7                                     | 80.3                                         |
| 200                            | 82.2                                     | 81.0                                         |
| 400                            | 83.2                                     | 81.7                                         |
| 600                            | 84.0                                     | 81.9                                         |
| 800                            | 84.4                                     | 82.1                                         |
| 1,000                          | 84.5                                     | 82.2                                         |


Figure 5: Ablation over number of training steps. This shows the MNLI accuracy after fine-tuning, starting from model parameters that have been pre-trained for $k$ steps. The x-axis is the value of $k$.

Note that the purpose of the masking strategies is to reduce the mismatch between pre-training and fine-tuning, as the `[MASK]` symbol never appears during the fine-tuning stage. We report the Dev results for both MNLI and NER. For NER, we report both fine-tuning and feature-based approaches, as we expect the mismatch will be amplified for the feature-based approach as the model will not have the chance to adjust the representations.

| Masking Rates<br/>MASK | Masking Rates<br/>SAME | Masking Rates<br/>RND | Dev Set Results<br/>MNLI Fine-tune | Dev Set Results<br/>NER Fine-tune | Dev Set Results<br/>NER Feature-based |
| ---------------------- | ---------------------- | --------------------- | ---------------------------------- | --------------------------------- | ------------------------------------- |
| 80%                    | 10%                    | 10%                   | 84.2                               | 95.4                              | 94.9                                  |
| 100%                   | 0%                     | 0%                    | 84.3                               | 94.9                              | 94.0                                  |
| 80%                    | 0%                     | 20%                   | 84.1                               | 95.2                              | 94.6                                  |
| 80%                    | 20%                    | 0%                    | 84.4                               | 95.2                              | 94.7                                  |
| 0%                     | 20%                    | 80%                   | 83.7                               | 94.8                              | 94.6                                  |
| 0%                     | 0%                     | 100%                  | 83.6                               | 94.9                              | 94.6                                  |


Table 8: Ablation over different masking strategies.

The results are presented in Table 8. In the table, MASK means that we replace the target token with the `[MASK]` symbol for MLM; SAME means that we keep the target token as is; RND means that we replace the target token with another random token.

The numbers in the left part of the table represent the probabilities of the specific strategies used during MLM pre-training (BERT uses 80%, 10%, 10%). The right part of the paper represents the Dev set results. For the feature-based approach, we concatenate the last 4 layers of BERT as the features, which was shown to be the best approach in Section 5.3.

From the table it can be seen that fine-tuning is surprisingly robust to different masking strategies. However, as expected, using only the MASK strategy was problematic when applying the feature-based approach to NER. Interestingly, using only the RND strategy performs much worse than our strategy as well.