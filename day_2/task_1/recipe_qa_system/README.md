# 🍳 Recipe QA System

A comprehensive **Retrieval-Augmented Generation (RAG)** system designed to answer cooking-related questions by semantically matching user queries with relevant recipe information and providing intelligent responses about ingredients, preparation steps, cooking techniques, and substitutions.

## 📋 Problem Statement / Summary

The Recipe QA System addresses the challenge of providing accurate, contextual cooking assistance by implementing a complete end-to-end RAG pipeline. The system processes structured recipe datasets (CSV/JSON format) and enables users to query about:

- **Specific recipes** and their preparation methods
- **Ingredient substitutions** (vegan, vegetarian, allergy-friendly alternatives)
- **Cooking techniques** and best practices
- **Preparation steps** with detailed instructions
- **Culinary knowledge** and food science principles

### Key Features

- **Semantic Search**: Uses sentence transformers to match user questions with relevant recipe chunks
- **Intelligent Chunking**: Processes recipes by meal type and cooking techniques
- **Vector Storage**: Efficient storage and retrieval using ChromaDB
- **Conversational Memory**: Maintains context across multiple interactions
- **Comprehensive Responses**: Provides detailed answers with recipe references and step numbers
- **Substitution Suggestions**: Offers multiple alternatives for ingredients with specific measurements

## 🛠️ Tools/Libraries Used

### Core Framework

- **LangChain**: Agentic AI framework for orchestrating the RAG workflow
- **Streamlit**: Web interface for user interaction

### Data Processing & Embeddings

- **Sentence Transformers**: `all-MiniLM-L6-v2` model for generating embeddings
- **Pandas**: Data manipulation and preprocessing
- **ChromaDB**: Vector database for storing and retrieving embeddings

### Large Language Models

- **ZAI API**: GLM-4.5-Flash model for generating comprehensive responses
- **ConversationalRetrievalChain**: LangChain component for RAG implementation

### Data Storage & Management

- **SQLite**: Local database storage (via ChromaDB)
- **CSV/JSON**: Input data formats for recipe datasets

### Development & Environment

- **Python 3.11+**: Core programming language
- **Virtual Environment**: Isolated dependency management
- **Git**: Version control with proper `.gitignore` configuration

## 🚀 Installation & Setup

### Prerequisites

- Python 3.11 or higher
- Git
- ZAI API key (free tier available)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd recipe_qa_system
```

### Step 2: Set Up Virtual Environment

```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the root directory:

```env
ZAI_API_KEY=your_zai_api_key_here
```

### Step 5: Prepare Data

Place your recipe dataset (CSV format) in the `data/` directory. The system supports datasets with columns like:

- RecipeName/TranslatedRecipeName
- Ingredients/TranslatedIngredients
- Instructions/TranslatedInstructions
- Cuisine/Course

### Step 6: Run Data Preprocessing

```bash
python data/preprocess.py
```

### Step 7: Launch the Application

```bash
streamlit run app.py
```

## 📁 Project Structure

```
recipe_qa_system/
├── agents/                 # RAG system components
│   ├── recipe_agent.py    # Main agent with conversational memory
│   └── vector_store.py    # Vector database management
├── data/                  # Data processing and storage
│   ├── preprocess.py      # Data chunking and preprocessing
│   ├── load_data.py       # Data loading utilities
│   └── *.csv             # Recipe datasets
├── utils/                 # Utility functions
│   └── llm_setup.py      # LLM configuration
├── chroma_db/            # Vector database storage
├── app.py                # Streamlit web interface
├── config.py             # Configuration management
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore rules
└── README.md            # Project documentation
```
