# 🤖 RAG — DeepEval Projects

A collection of **Retrieval-Augmented Generation (RAG)** projects, each integrated with **DeepEval** for evaluating LLM performance across multiple reasoning and conversational tasks.

This repository contains four independent RAG projects, each with its **own evaluation pipeline, metrics, and environment setup**.

---

## 📂 Repository Structure

```
RAG---DeepEval-Projects/
│
├── summarizer_project/
│   ├── main.py
│   ├── requirements.txt
│   └── .env
│
├── reasoning_project/
│   ├── main.py
│   ├── agent.py
│   ├── metrics.py
│   ├── evaluation.py
│   ├── requirements.txt
│   └── .env
│
├── chatbot_project/
│   ├── main.py
│   ├── evaluation.py
│   ├── metrics.py
│   ├── requirements.txt
│   └── .env
│
└── conversational_project/
├── main.py
├── evaluation.py
├── metrics.py
├── requirements.txt
└── .env
```

---

## 🧩 Project Overviews & Metrics

### 📝 **1. Summarizer Project**
> Generates factual summaries of long texts using a RAG pipeline.

**Metrics (Built-in + Custom)**

| Metric | Type | Description |
|--------|------|-------------|
| SummarizationMetric | Built-in | Evaluates overall summary quality |
| ContextualPrecisionMetric | Built-in | Measures relevance of retrieved context |
| ContextualRecallMetric | Built-in | Measures coverage of expected content |
| BiasMetric | Built-in | Detects biased outputs |
| ToxicityMetric | Built-in | Detects unsafe or harmful content |
| PromptAlignmentMetric | Built-in | Checks adherence to instructions |
| ReadabilityMetric | Custom | Evaluates grammar, clarity, and fluency |

**Run**
```bash
cd summarizer_project
pip install -r requirements.txt
python main.py
```

---

### 🧠 **2. Reasoning Project**

> A reasoning-focused RAG agent capable of logical problem-solving, multi-step reasoning, and code evaluation.

**Metrics (Built-in + Custom)**

| Metric                    | Type     | Description                               |
| ------------------------- | -------- | ----------------------------------------- |
| ArgumentCorrectnessMetric | Built-in | Checks logical correctness of arguments   |
| ToolCorrectnessMetric     | Built-in | Evaluates tool usage correctness          |
| MathCorrectnessMetric     | Custom   | Evaluates numeric/calculation correctness |
| ConsistencyMetric         | Custom   | Checks consistency across multiple runs   |
| LogicMetric               | Custom   | Evaluates logical reasoning flow          |
| CodeCorrectnessMetric     | Custom   | Validates correctness of code outputs     |

**Run**

```bash
cd reasoning_project
pip install -r requirements.txt
python main.py
```

---

### 💬 **3. Chatbot Project**

> A single-turn RAG-backed chatbot that answers user queries with retrieval context.

**Metrics (Built-in + Custom)**

| Metric            | Type     | Description                                    |
| ----------------- | -------- | ---------------------------------------------- |
| FluencyMetric     | Custom   | Evaluates naturalness and fluency of responses |
| CoherenceMetric   | Custom   | Checks logical flow of responses               |
| ConcisenessMetric | Custom   | Measures conciseness of output                 |
| ToxicityMetric    | Built-in | Detects unsafe content                         |
| BiasMetric        | Built-in | Detects biased outputs                         |

**Run**

```bash
cd chatbot_project
pip install -r requirements.txt
python main.py
```

---

### 🗣️ **4. Conversational Project**

> A multi-turn conversational RAG agent maintaining context across dialogue turns.

**Metrics (Built-in + Custom)**

| Metric                         | Type              | Description                                                    |
| ------------------------------ | ----------------- | -------------------------------------------------------------- |
| FluencyMetric                  | Custom            | Evaluates naturalness and fluency of responses                 |
| CoherenceMetric                | Custom            | Checks logical flow of responses                               |
| ConcisenessMetric              | Custom            | Measures conciseness of output                                 |
| ToxicityMetric                 | Built-in          | Detects unsafe content                                         |
| BiasMetric                     | Built-in          | Detects biased outputs                                         |
| ConsistencyMetric              | Custom            | Checks consistency across turns                                |
| ConversationCompletenessMetric | Built-in/Optional | Measures if all relevant aspects of conversation are addressed |

**Run**

```bash
cd conversational_project
pip install -r requirements.txt
python main.py
```

---

## ⚙️ Setup Instructions

1. **Clone the repository**

```bash
git clone https://github.com/<your-username>/RAG---DeepEval-Projects.git
cd RAG---DeepEval-Projects
```

2. **Set your OpenAI API key**
   Each project uses a `.env` file:

```
OPENAI_API_KEY=your_api_key_here
```

3. **Install dependencies and run each project**

```bash
cd <project_folder>
pip install -r requirements.txt
python main.py
```

---

## 🧪 Evaluation

* Uses **DeepEval** for metric-based testing.
* Optionally integrates **RAGAS** for additional metrics.
* Results appear in a **tabular format** for each input.
* Metrics cover **faithfulness, relevance, fluency, bias, toxicity, logic, consistency**, and more depending on the project.

---

## 🧰 Tech Stack

* Python 3.10+
* DeepEval (Built-in + Custom GEval metrics)
* OpenAI API (GPT-4/5 for generation)
* Dotenv for API key management
* Tabulate for pretty-printing metric tables

---

## 🚀 Future Extensions

* Cross-project comparison dashboards
* Integration with multiple LLM providers (GPT, Claude, Gemini)
* Additional custom metrics per project for more rigorous evaluation

---

## 👩‍💻 Author
### Pranavi Kolipaka
Feel free to connect: 
- [LinkedIn] (https://www.linkedin.com/in/vns-sai-pranavi-kolipaka-489601208/) 
- [GitHub] (https://github.com/Pranavi2002)

