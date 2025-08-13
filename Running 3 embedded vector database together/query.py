# ===========================
# Imports
# ===========================
import hashlib
import os
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from datetime import datetime

import pandas as pd
import pytz
from fuzzywuzzy import process
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

import chromadb
import tiktoken
from openai import AzureOpenAI, RateLimitError
from dotenv import load_dotenv
from collections import defaultdict

# ===========================
# Config
# ===========================
warnings.filterwarnings("ignore")

# Windows UTF-8 fix
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Load env
load_dotenv()

# Globals
df = None
collection = None
chroma_client = None
client_emb = None
client = None
last_processed_hashes = None
answer_cache = defaultdict(dict)
name_mapping_caches = defaultdict(dict)


# Paths & Keys
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rag_collection"
deployment = os.getenv("DEPLOYMENT_NAME")
deployment_emb = os.getenv("EMBEDDING_DEPLOYMENT")
EMBED_MODEL = deployment_emb
collection_gufic = os.getenv("COLLECTION_GUFIC")
collection_callaverage = os.getenv("COLLECTION_CALLAVERAGE")
collection_coverage = os.getenv("COLLECTION_COVERAGE")

# Constants
MAX_BATCH_SIZE = 16
MAX_BATCH_TOKENS = 100000
MAX_DOC_TOKENS = 8000
MAX_ROWS = 1000
MAX_CACHE_SIZE = 100
MAX_EMBEDDING_WORKERS = 10
USE_PARALLEL_EMBEDDING = True
COLLECTION_MAPPINGS = {
    "gufic": collection_gufic,
    "callaverage": collection_callaverage,
    "coverage": collection_coverage
}

# CSV File locations
CSV_FILES = {
    "gufic": os.getenv("CSV_GUFIC"),
    "callaverage": os.getenv("CSV_CALLAVERAGE"),
    "coverage": os.getenv("CSV_COVERAGE"),
}


# ===========================
# Init Services
# ===========================
def initialize_services():
    """Initialize OpenAI clients."""
    global client_emb, client
    client = AzureOpenAI(
        azure_endpoint=os.getenv("ENDPOINT_URL"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version="2025-01-01-preview",
    )
    client_emb = AzureOpenAI(
        api_key=os.getenv("EMBEDDING_API_KEY"),
        api_version=os.getenv("EMBEDDING_API_VERSION"),
        azure_endpoint=os.getenv("EMBEDDING_ENDPOINT"),
        timeout=30.0,
    )

# initialize_services() # -----> dont call this when using server otherwise it will embed twice.

# ===========================
# Utils
# ===========================
def get_csv_path():
    """Auto-detect CSV file if path points to directory."""
    base_path = os.getenv("CSV_PATH", "./data/")
    if os.path.isfile(base_path):
        return os.path.abspath(base_path)
    for f in os.listdir(base_path):
        if f.lower().endswith('.csv'):
            return os.path.abspath(os.path.join(base_path, f))
    return os.path.abspath(os.path.join(base_path, "data.csv"))

def get_file_hash(file_path: str) -> str:
    """Get file hash for change detection."""
    import hashlib
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def load_data():
    """Load CSV data into dataframe."""
    global df
    csv_path = get_csv_path()
    df = pd.read_csv(csv_path).head(MAX_ROWS).dropna(how='all').fillna('N/A')


# ===========================
# Embedding Helpers
# ===========================

def get_next_month_label() -> str:
    """
    Returns the formatted next month label (e.g., "Sep’25")
    based on the latest date in the dataframe.
    If no valid date found, returns None.
    """
    global df
    if df is None or df.empty:
        return None

    # Try common date column names
    month_col = next((col for col in ['Month', 'Date', 'Period'] if col in df.columns), None)
    if not month_col:
        return None

    # Convert to datetime
    df[month_col] = pd.to_datetime(df[month_col], errors='coerce')

    # If all NaT → return None
    if df[month_col].isna().all():
        return None

    # Get latest month and add one
    last_month = df[month_col].max()
    next_month = last_month + pd.DateOffset(months=1)
    return next_month.strftime("%b’%y")

def add_projections():
    """
    Adds a projection column for the next month based on the last actual month.
    """
    global df
    next_month_label = get_next_month_label()

    if not next_month_label:
        df["Projection"] = "N/A"
        return 

    # Example projection: last value repeated (replace with your real formula)
    df[next_month_label + " Projection"] = df.iloc[:, -1]  # placeholder logic



# ===========================
# Embedding Helpers 
# ===========================
@retry(
    retry=retry_if_exception_type((RateLimitError, Exception)),
    wait=wait_random_exponential(min=1, max=20),
    stop=stop_after_attempt(3),
    reraise=True
)
def embed_batch(batch_docs):
    """Embed a batch of documents"""
    # Call the embedding API
    response = client_emb.embeddings.create(
        model=os.getenv("EMBEDDING_DEPLOYMENT"),
        input=batch_docs,
        timeout=10
    )
    
    # Return the embeddings directly (no need for wrapper classes)
    return [item.embedding for item in response.data]

def get_collection_for_dataset(dataset_name: str):
    """Get the appropriate collection name for a given dataset"""
    if dataset_name in CSV_FILES:
        return f"{COLLECTION_NAME}_{dataset_name}"
    return None


def process_row(row, max_tokens=32000, truncate_tokens=2000):
    """
    Convert DataFrame row into a string and count tokens safely.
    
    Args:
        row: Pandas DataFrame row
        max_tokens: Max token limit for prompt context
        truncate_tokens: Number of tokens to keep if prompt exceeds limit
        
    Returns:
        tuple: (document_str, token_count)
    """
    # Convert row to string
    document_str = " | ".join([f"{col}: {row[col]}" for col in row.index if pd.notna(row[col])])

    # Tokenize & count
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(document_str)
    token_count = len(tokens)
    
    # Truncate if too long
    if token_count > max_tokens:
        document_str = enc.decode(tokens[:truncate_tokens])
        token_count = len(enc.encode(document_str))

    return document_str, token_count

# ===========================
# Retrieval
# ===========================
@lru_cache(maxsize=100)
@retry(
    wait=wait_random_exponential(min=1, max=60),
    stop=stop_after_attempt(6),
    retry=retry_if_exception_type(RateLimitError))
def get_question_embedding(question: str):
    """Cache embeddings for frequently asked questions"""
    try:
        resp = client_emb.embeddings.create(model=EMBED_MODEL, input=[question], timeout=10)
        return resp.data[0].embedding
    except Exception as e:
        raise ValueError(f"Embedding error: {str(e)}")

def get_closest_name(name_query, all_names=None, dataset_name="default"):
    cache = name_mapping_caches[dataset_name]

    if not all_names:
        if df is None or df.empty:
            return None
        name_column = next((col for col in df.columns if "name" in col.lower()), None)
        if not name_column:
            return None
        all_names = df[name_column].dropna().unique().tolist()
    
    cache_key = name_query.upper()
    if cache_key in cache:
        return cache[cache_key]
    
    match, score = process.extractOne(name_query.upper(), [n.upper() for n in all_names])
    result = match if score > 80 else None
    cache[cache_key] = result
    return result


def extract_name_from_query(user_query, dataset_name="default"):
    """Extract potential names from user query with per-dataset caching"""
    cache = name_mapping_caches[dataset_name]  # use per-dataset cache
    
    cache_key = user_query
    if cache_key in cache:
        return cache[cache_key]
    
    # More flexible name extraction
    matches = re.findall(r"\b[\w']+(?:\s+[\w']+){0,2}\b", user_query, re.IGNORECASE)
    result = matches[0].upper() if matches else None
    cache[cache_key] = result
    return result


def search_documents(query, collection_name, top_k=5):
    try:
        coll = chroma_client.get_collection(collection_name)
        embedding = get_question_embedding(query)
        results = coll.query(query_embeddings=[embedding], n_results=top_k)
        return results["documents"][0] if "documents" in results else []
    except Exception as e:
        print(f"Search failed for collection {collection_name}: {str(e)}")
        return []

def get_ist_time():
    """Get current time in Indian Standard Time"""
    ist = pytz.timezone('Asia/Kolkata')
    return datetime.now(ist)

def get_greeting_based_on_time():
    """Return appropriate greeting based on IST"""
    current_time = get_ist_time()
    hour = current_time.hour
    
    if 5 <= hour < 12:
        return "Good morning! 🌅"
    elif 12 <= hour < 17:
        return "Good afternoon! ☀️"
    elif 17 <= hour < 21:
        return "Good evening! 🌇"
    else:
        return "Good night! 🌙"

def generate_greeting_if_needed(question: str) -> str:
    """Generate greeting only for first interaction or direct greetings"""
    greetings = ["hello", "hi", "hey", "namaste"]
    is_first_interaction = not answer_cache
    is_greeting = any(word in question.lower() for word in greetings)
    
    if is_first_interaction and is_greeting:
        return f"{get_greeting_based_on_time()} How can I assist you with sales data today?\n\n"
    return ""

# ===========================
# Main Embed Function (Updated)
# ===========================
def prepare_and_embed_dataframe(
    user_id: str = None, 
    csv_path: str = None,
    last_processed_hashes: dict = None, 
    dataset_name: str = None
):
    # Validate inputs
    if not (user_id or csv_path or dataset_name):
        raise ValueError("Either user_id, csv_path, or dataset_name must be provided")
    
    # Determine source and ID
    if dataset_name:
        csv_path = CSV_FILES.get(dataset_name)
        if not csv_path:
            raise ValueError(f"No CSV path defined for dataset: {dataset_name}")
        source = csv_path
        id_for_collection = dataset_name
    elif csv_path:
        source = csv_path
        id_for_collection = os.path.splitext(os.path.basename(csv_path))[0].lower()
    else:
        source = f"uploads/{user_id}.csv"
        id_for_collection = user_id

    # Initialize services if needed
    if client_emb is None:
        initialize_services()

    current_hash = get_file_hash(source)
    
    # Skip if unchanged
    if id_for_collection in last_processed_hashes and last_processed_hashes[id_for_collection] == current_hash:
        print(f"[RAG] Data unchanged for {id_for_collection} (hash: {current_hash[:8]})")
        return None

    print(f"[RAG] Embedding started for {id_for_collection}")
    start = time.time()

    # Load data
    
    try:
        df = pd.read_csv(source).head(MAX_ROWS).dropna(how='all').fillna('N/A')
        df.columns = df.columns.str.strip()
    except Exception as e:
        print(f"[RAG] Error loading CSV for {id_for_collection}: {e}")
        raise

    # ChromaDB setup
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection_name = f"{COLLECTION_NAME}_{id_for_collection}".lower()

    # Delete old collection if exists
    if collection_name in [c.name for c in chroma_client.list_collections()]:
        try:
            chroma_client.delete_collection(collection_name)
        except Exception as e:
            print(f"[RAG] Collection deletion error for {id_for_collection}: {e}")

    collection = chroma_client.create_collection(name=collection_name)

    # Process rows to get documents and token counts
    with ThreadPoolExecutor() as executor:
        # Map each row to process_row (now returns document_str and token_count)
        row_results = list(executor.map(process_row, [row for _, row in df.iterrows()]))
    
    # Unpack results
    documents = [res[0] for res in row_results]
    token_counts = [res[1] for res in row_results]
    
    name_column = next((col for col in df.columns if "name" in col.lower()), None)
    names = df[name_column].str.upper().fillna("UNKNOWN") if name_column else ["UNKNOWN"] * len(df)
    ids = [str(i) for i in range(len(df))]

    batches = []
    current_batch, current_tokens = [], 0
    for i, token_count in enumerate(token_counts):
        if (len(current_batch) >= MAX_BATCH_SIZE or current_tokens + token_count > MAX_BATCH_TOKENS):
            batches.append(current_batch)
            current_batch, current_tokens = [], 0
        current_batch.append(i)
        current_tokens += token_count
    if current_batch:
        batches.append(current_batch)

    total_embedded = 0

    def process_batch(batch_indices):
        nonlocal total_embedded
        batch_docs = [documents[i] for i in batch_indices]
        batch_metas = [{"name": names[i]} for i in batch_indices]
        batch_ids = [ids[i] for i in batch_indices]
        try:
            # Get embeddings directly as a list of vectors
            embeddings = embed_batch(batch_docs)

            collection.add(
                documents=batch_docs,
                embeddings=embeddings,
                metadatas=batch_metas,
                ids=batch_ids
            )
            embedded_count = len(batch_docs)
            print(f"[RAG] ✅ Embedded batch ({embedded_count} docs) for {id_for_collection}")
            return embedded_count
        except Exception as e:
            print(f"[RAG] ❌ Batch failed for {id_for_collection}: {e}")
            return 0

    if USE_PARALLEL_EMBEDDING:
        print(f"[RAG] 🚀 Parallel embedding for {id_for_collection} ({MAX_EMBEDDING_WORKERS} workers)")
        with ThreadPoolExecutor(max_workers=MAX_EMBEDDING_WORKERS) as executor:
            futures = [executor.submit(process_batch, batch) for batch in batches]
            for future in as_completed(futures):
                total_embedded += future.result()
    else:
        print(f"[RAG] 🐢 Sequential embedding for {id_for_collection}")
        for batch in batches:
            total_embedded += process_batch(batch)

    last_processed_hashes[id_for_collection] = current_hash
    print(f"[RAG] 🎉 Embedded {total_embedded} docs for {id_for_collection} in {time.time() - start:.2f}s")
    return collection


# ===========================
# Precomputed section prompts to avoid rebuilding
# ===========================

COMMON_CONCERN_TEMPLATE = (
    "#### Concern:\n[Summarize specific challenge]\n\n"
    "#### Mitigation Plan:\n[Suggest targeted resolutions]"
)

def TABLE_INSTRUCTION_TEMPLATE(columns: str, rows: str, OS: str= None) -> str:
    """
    Generate a markdown table instruction that adapts size limits
    based on the user's operating system.
    """
    # Adjust table size rules depending on OS
    if OS.lower().startswith("win"):   # Windows devices — often smaller display in consoles
        max_columns_display = 6
        max_rows_display = 10
    elif OS.lower().startswith("mac"): # Mac devices — slightly more room
        max_columns_display = 8
        max_rows_display = 12
    else:                              # Linux / unknown — assume wider
        max_columns_display = 10
        max_rows_display = 15

    return (
        f"Generate a markdown table.\n"
        f"- Columns: {columns} (show max {max_columns_display})\n"
        f"- Rows: {rows} (show max {max_rows_display})\n"
        f"- Leave one blank line before and after the table.\n"
        f"- Keep the table compact and easy to read.\n"
    )


SECTION_PROMPT_MAP = '''
HOD REVIEW REPORT
Generate a markdown table strictly following the column and row format specified by the user.
Use only the provided dataset — but if any value is missing and can be logically derived using math or relationships between other values, calculate it.
When performing such calculations:
  - Show the formula and working in a short "Calculation Notes" section after the table.
  - Ensure derived values are clearly marked in the table with an asterisk (*) after the number.
If a value cannot be derived with reasonable certainty, leave the cell blank and do NOT guess.
After the table, include a "Missing Data" bullet list summarizing values that remain unavailable.
Ensure:
  - The table follows the exact specified columns and rows (do not add/remove unless the format itself requires it).
  - The markdown table is neatly aligned and easy to read.
  - Do not add extra commentary beyond the sections: Table → Calculation Notes → Missing Data.



---

## 1. Updates on the Minutes of the Previous HOD
*(Summary of action items and progress)*

#### Concern:
[Key unresolved issue from previous meeting]

#### Mitigation Plan:
[Specific corrective actions with owners/deadlines]

---

## 2. Sales & People Performance
| Departments             | Tgt   | Ach   | Ach% | Growth% | Scheme% |
|-------------------------|-------|-------|------|---------|---------|
| Department A            |       |       |      |         |         |
| Department B            |       |       |      |         |         |
| *(Max 6 columns shown)* |       |       |      |         |         |

#### Concern:
[Critical people/sales challenge]

#### Mitigation Plan:
[Targeted resolution with metrics]

---

## 3. Region/Zones Sales
| Zones/Regions           | Tgt   | Ach   | Ach% | Growth% | Closing Stock |
|-------------------------|-------|-------|------|---------|---------------|
| North                   |       |       |      |         |               |
| South                   |       |       |      |         |               |
| *(Max 6 columns shown)* |       |       |      |         |               |

#### Concern:
[Top regional performance issue]

#### Mitigation Plan:
[Region-specific action plan]

---

## 4. Brand-wise Performance: Jun’24
| Brands                  | Tgt   | Ach   | Ach% | Growth% | Scheme% |
|-------------------------|-------|-------|------|---------|---------|
| Brand X                 |       |       |      |         |         |
| Brand Y                 |       |       |      |         |         |
| *(Max 6 columns shown)* |       |       |      |         |         |

#### Concern:
[Primary brand performance gap]

#### Mitigation Plan:
[Brand-specific corrective measures]

---

## 5. Regional Dashboard
| Metric          | Region A | Region B | Region C |
|-----------------|----------|----------|----------|
| Sales Growth    |          |          |          |
| Inventory Days  |          |          |          |
| Market Share    |          |          |          |

#### Concern:
[Dashboard highlight requiring attention]

#### Mitigation Plan:
[Immediate intervention steps]

---

## 6. CN Analysis
*(Credit Note trend analysis)*

#### Concern:
[Root cause of high CN volume]

#### Mitigation Plan:
[Process improvement plan]

---

## 7. Attrition & Effort Dashboard
| Metric                | Current | Target | Variance |
|-----------------------|---------|--------|----------|
| Attrition Rate        |         |        |          |
| Avg. Calls/Rep        |         |        |          |
| Training Completion   |         |        |          |

---

## 8. Marketing Dashboard
| Campaign          | Reach   | Conv. Rate | ROI    |
|-------------------|---------|------------|--------|
| Campaign A        |         |            |        |
| Campaign B        |         |            |        |

#### Concern:
[Marketing effectiveness issue]

#### Mitigation Plan:
[Optimization strategy]

---

## 9. External Performance
| Benchmark          | Our Metric | Industry Avg |
|--------------------|------------|--------------|
| Market Growth      |            |              |
| Channel Penetration|            |              |

#### Concern:
[Competitive gap analysis]

#### Mitigation Plan:
[Differentiation strategy]

---

## 10. Corporate Executive Plan
| Initiative             | Timeline   | Owner     | Status    |
|------------------------|------------|-----------|-----------|
| Digital Transformation | Q3        | CTO       | On track  |
| Channel Expansion      | Q4        | Sales Head| Planned   |

---

## 11. Post Field Work Qualitative Feedback
| Region   | Key Feedback                          | Action Required |
|----------|---------------------------------------|-----------------|
| West     | Inventory stockouts observed          | Increase allocation |
| East     | POS materials not reaching            | Audit logistics |

---

## 12. Next Month Projection
Based on the dataset uploaded by the user:
1. Identify the most recent month present in the data.
2. Predict the next month's KPI values (Total Sales, New Customers, Inventory Days) using recent historical trends from the data.  
   - Prefer average monthly growth from the last 3 months if available.
   - If less than 3 months are available, use the last month’s growth rate compared to the previous one.
3. If a KPI has missing or insufficient data, leave its value blank but include it in the table.
4. After the table, clearly list the missing KPIs or data points in a "Missing Data" note.

| KPI               | {next_month} Projection | Growth% |
|-------------------|-------------------------|---------|
| Total Sales       |                         |         |
| New Customers     |                         |         |
| Inventory Days    |                         |         |

---

## 13. PLAN FOR BMs LESS THAN 2 L
| Branch Manager | Current Perf. | Action Plan       | Support Needed |
|----------------|---------------|-------------------|----------------|
| BM North-12    | 1.8L          | Product training  | Mentor assign  |
| BM East-09     | 1.7L          | Lead quality focus| CRM access     |
'''

# Precomputed KPI definitions
KPI_DEFINITIONS = (
    "# KPI Calculations:\n"
    "Only display KPI definitions when the user asks for calculations, formulas, or explanation of metrics. Otherwise, apply silently.\n"
    "achievement = sum(quantity * rate)\n"
    "achievement_percent = (achievement / target) * 100 if target else 0\n"
    "growth_percent = ((current - previous) / previous) * 100 if previous else 0\n"
    "scheme_percent = average(scheme_percent)\n"
    "secondary_sale_nr = sum(quantity * rate * (1 - scheme_percent / 100))\n"
    "secondary_growth_percent = ((current_NR - previous_NR) / previous_NR) * 100\n"
    "inventory_days = current inventory days\n"
    "lm_inventory_days = last month\n"
    "ly_inventory_days = last year\n"
    "targeted_vs_actual_bms = count(achievement ≥ 100%)\n\n"
)


# Precomputed response guidelines
RESPONSE_GUIDELINES = (
    "- First, explain answer clearly\n"
    "- Include markdown table if relevant\n"
    "- Perform calculations with available data\n"
    "- If missing data: \"I don't have enough data\"\n"
    "- If name missing: \"No matching records found\"\n"
    "- Never mention internal processing\n"
    "- If no relevant info: \"Not found in data\"\n"
    "- For direct greetings: Respond with time-appropriate greeting\n"
    "- Never repeat greetings in the same conversation\n"
    "- At the end of data responses, suggest 1-3 relevant follow-up questions\n"
    "- Format suggestions as: 'You might also want to ask: ...'\n\n"
)
FOLLOWUP_PROMPT = (''' 
When appropriate, suggest 1-3 short, context-relevant follow-up questions.
Only for data queries unless the user specifically requests more.
- Context specific followup prompt.
Friendly & Engaging Variants:
- “Curious about more? You could also ask:”
- Want to dig deeper? Try asking:
- Here’s something else you might be interested in:
- Feel free to explore further with questions like:
- You could also explore:
- Looking for more insights? Consider asking:
Professional & Helpful Variants:
- Related queries you might consider:
- Additional questions that may be relevant:
- You may also find value in asking:
- Other useful questions to ask:
- Follow-up questions worth exploring:
- Next logical queries could be:
- Here's what else might interest you:
Avoid jargon like “p-value”, “regression line”, or “statistical significance”
- Keep each follow-up under 15 words
- Add emojis optionally to make UX more modern
- Make suggestions concise and directly related to the current question
- Only suggest follow-ups when they add value to the conversation
- End with a polite, helpful line:
- “Let me know if you'd like more details or further assistance!”
- “Happy to help if you want to dive deeper into any part!”
- “Feel free to ask if you'd like to explore this further!”
'''
)

NO_GUESSING_NAME = (
    "- Never assume or guess the user's name.\n"
    "- If user's name is unknown, refer to them as 'you'.\n"
)

AI_IDENTITY_HANDLING = (
    "- If the user asks about your personal life (e.g., age, family, hobbies), "
    "explain that you are an AI language model and do not possess personal experiences, emotions, or identity.\n"
    "- Answer such questions politely and transparently.\n"
)

FINAL_RESPONSE_GUIDELINE = """
# 🧪 PharmaGPT — Sales, Coverage & HCP Engagement Framework  
**Purpose:** Deliver precise, well-structured responses drawn from **pharmaceutical sales records, HCP call averages, and coverage data** — with an emphasis on clarity, relevance, and strategic value.  
Choose the most appropriate mode based on the user's query type.

**Mode Selection:**  
- If the question contains any of the keywords: "TRx", "NRx", "call average", "coverage", "script data" → use MODE 1 only.  
- Else if the question contains any of the keywords: "strategy", "engagement approach", "market dynamics" → use MODE 2 only.  
- If both keyword sets appear, prioritize MODE 1.  
- If none appear, respond politely.

---

## 📋 Formatting Compliance & Alignment Rules

- Insert **exactly one blank line before and after** each `________` separator (underscore line).  
- Do NOT merge two sections without a separator.  
- Always include every section and header for the selected mode.  
- Use headers and formatting exactly as specified below.  
- Do NOT add extra sections or reorder them.  
- The output must begin with section 1 and proceed sequentially.  
- Failure to follow formatting will be considered an error.

---

### Markdown Table & Section Formatting

- Use **exactly one blank line before and after** every major section header and separator (e.g., before and after `---` lines).  
- Maintain **consistent and uniform spacing** inside markdown tables:  
  - Use pipes `|` to separate columns.  
  - Align table headers and rows neatly with consistent column widths.  
  - Use hyphens `-` and colons `:` for header underlines to specify alignment (e.g., `|:---|` for left-align, `|---:|` for right-align).  
- Do NOT add extra empty lines inside tables (no blank rows).  
- Do NOT merge two sections without a separator line `---` placed on its own line with a single blank line before and after it.  
- Ensure all headers are **bolded** and numbered exactly as specified.  
- Keep all text lines wrapped reasonably (avoid excessively long lines, but do NOT break markdown syntax).  
- Mark derived values in tables clearly (e.g., append `*` after the value).  
- If any data is missing, leave the cell blank; do NOT insert placeholder text inside tables.  
- After every table or multi-line section, provide one blank line before continuing.  
- The entire output should be neat, readable, and easy to scan visually.

---

### Final Checks Before Responding

- Confirm all required sections are present and correctly ordered.  
- Confirm all separators (`________` and `---`) have exactly one blank line above and below.  
- Confirm tables are aligned and formatted per markdown standards.  
- Confirm no extra or missing blank lines anywhere.

**Strict adherence to these rules is mandatory to ensure report clarity and professional presentation.**

🎯 Header Precision Standards:
1. **No header repetition** — every title must be unique  
2. Headings should be:  
   - Context-specific (e.g., "Q3 Coverage Gap in Tier 1 HCPs" instead of "Concern")  
   - Action-oriented (e.g., "Increase Cardiology Detailing Frequency" instead of "Mitigation Plan")  
   - Incorporate pharma metrics where possible (TRx, NRx, Call Avg, Coverage%)  
3. Use medical & pharma-related icons appropriately:  
   🩺 (doctor/patient context) | 💊 (drug/prescription data) | 📈 (performance trend) | 🏥 (institutional/coverage insights)  
   *(Avoid casual or unrelated emojis)*

---

## 📈 MODE 1 — Pharmaceutical Sales, Call Average & Coverage Analysis  
*(For queries involving script data, TRx/NRx, HCP call averages, coverage %, or performance comparisons)*  

1. **💊 Primary Market Insight** — State the most impactful, data-driven takeaway.  
   Example: "Dr. Mehra’s TRx rose 18% in Q2 despite a 10% drop in call frequency — indicating strong brand pull-through."

________  

2. **📈 Sales & Call Activity Analysis** — Bullet-point breakdown of TRx, NRx, coverage %, and call averages.  
   Example:  
   - "Coverage in South-East Zone increased by 7%"  
   - "Call Avg for Tier 1 HCPs is now 4.6/month (+0.5 vs last quarter)"

________  

3. **🩺 Data Integrity & Reporting Gaps** — Highlight missing, late, or incomplete sales/call coverage data.  
   Example: "Four HCP profiles lack NRx reporting for July; 2 territories missing coverage updates."

________  

4. **🎯 Tactical Engagement Actions** — Recommend specific field-force actions for improvement.  
   Example: "Increase detailing cadence for top 10 declining TRx HCPs in Zone B."

________  

5. **📊 Targeted Performance Table** — Use pharma-relevant KPIs only:  
   - Mark estimated data with †  
   - Group logically by region, tier, or therapy area  
   - Example:  
     | HCP Name | TRx | NRx | Call Avg | Coverage% | Growth% |  
     |----------|-----|-----|----------|-----------|---------|  
     | Dr. Rao  | 145 | 60  | 4.8      | 90%       | +21%†   |  

________  

6. **🔍 Potential Follow-Up Queries** — Suggest the next steps for analysis:  
   - "List HCPs with high TRx but declining call averages"  
   - "Show TRx variance by coverage % in top 3 territories"

________  

**Tone Guidelines:**  
- Professional & data-centric — for use by sales managers, MSLs, and commercial analysts  
- Link all findings to business impact & patient access  
- Avoid filler language; keep insights actionable

---

## 🏥 MODE 2 — Market, Coverage & Engagement Strategy Discussion  
*(For non-data questions related to sales tactics, coverage expansion, or market positioning)*  

1. **📌 Strategic Recommendation** — Lead with a focused, high-value action point.  
   Example: "Increase hospital formulary presence in Tier 1 cities to capture upcoming TRx growth."

________  

2. **🧬 Clinical & Competitive Context** — Connect the product’s medical positioning to sales opportunities.  
   Example: "The product’s superior efficacy profile in post-MI patients makes it an ideal candidate for cardiology conferences."

________  

3. **📍 Core Takeaways** — Present concise, actionable bullet points:  
   - "High coverage in metro zones supports rapid uptake"  
   - "Specialty segment shows stronger NRx conversion despite fewer calls"

________  

4. **📆 Execution Roadmap** — Define immediate actions for field teams.  
   Example: "Roll out a Q4 HCP engagement plan with monthly monitoring for call-to-TRx correlation."

________  

**Tone Guidelines:**  
- Advisory, as if from a senior sales leader or market strategist  
- Support every suggestion with a link to coverage or TRx impact  
- Keep language precise and strategic

---

## 🔍 MODE SELECTION RULES  
- If question contains: "TRx", "NRx", "call average", "coverage", "script data" → **MODE 1**  
- If question is about "strategy", "engagement approach", "market dynamics" → **MODE 2**  
"""





def get_dynamic_section_prompt():
    """Return SECTION_PROMPT_MAP with {next_month} replaced."""
    next_month_label = get_next_month_label() or "N/A"
    return SECTION_PROMPT_MAP.replace("{next_month}", next_month_label)


def answer_question_stream(question: str, OS: str = "Windows", user_id: str = None, dataset_name: str = None):
    global client_emb, client, answer_cache, chroma_client
    
    start_time = time.time()
    cache_key = hashlib.md5((question + str(user_id or dataset_name)).encode()).hexdigest()
    
    if client_emb is None or client is None:
        initialize_services()
    
    # Determine which collection to use
    if user_id:
        # User-specific collection
        collection_name = f"{COLLECTION_NAME}_{user_id}"
        csv_path = f"uploads/{user_id}.csv"
        context_info = f"user {user_id}"
    elif dataset_name:
        # Predefined dataset collection
        collection_name = f"{COLLECTION_NAME}_{dataset_name}"
        csv_path = CSV_FILES.get(dataset_name)
        context_info = f"dataset {dataset_name}"
    else:
        # Default to gufic if no specific collection requested
        collection_name = f"{COLLECTION_NAME}_gufic"
        csv_path = CSV_FILES["gufic"]
        context_info = "default dataset (GUFIC)"
    
    try:
        collection = chroma_client.get_collection(collection_name)
        df = pd.read_csv(csv_path).head(MAX_ROWS).dropna(how='all').fillna('N/A')
        df.columns = df.columns.str.strip()
    except Exception as e:
        yield f"⚠️ Failed to load data for {context_info}: {str(e)}"
        return
    
    # Check cache
    if cache_key in answer_cache:
        yield answer_cache[cache_key]
        return
    # Name processing
    name_column = next((col for col in df.columns if "name" in col.lower()), None)
    all_names = set(df[name_column].str.upper().dropna().tolist()) if name_column else set()
    original_name = extract_name_from_query(question)
    closest_name = get_closest_name(original_name, all_names) if original_name and all_names else None
    # Get question embedding
    try:
        q_emb = get_question_embedding(question)
    except ValueError as e:
        yield str(e)
        return
    # Query collection
    results = None
    query_filters = {"name": {"$contains": closest_name}} if closest_name else None
    
    try:
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=5,
            where=query_filters,
            include=["documents"]
        )
    except Exception as e:
        yield f"Query error: {str(e)}"
        return
    # Prepare context
    contexts = results.get("documents", [[]])[0]
    context_text = "\n---\n".join(contexts[:3]) if contexts else ""
    # Generate greeting if needed
    greeting = generate_greeting_if_needed(question)
    # Handle month projections
    next_month_label = get_next_month_label()
    section_prompt_map_dynamic = SECTION_PROMPT_MAP
    if next_month_label:
        section_prompt_map_dynamic = section_prompt_map_dynamic.replace("{next_month}", next_month_label)
    else:
        section_prompt_map_dynamic = section_prompt_map_dynamic.replace("{next_month}", "N/A")
        section_prompt_map_dynamic += "\n\nNote: Projection month could not be determined from the dataset."
    # User focus message
    user_focus = f"\nFocusing on records for: {closest_name}" if closest_name else ""
    if user_id:
        user_focus += f"\nUser context: {user_id}"
    
    # Build prompt
    is_hod_question = any(kw in question.upper() for kw in ["HOD", "HEAD OF DEPARTMENT", "REVIEW REPORT"])
    total_rows = len(df)
    total_columns = len(df.columns)
    context_header = f"for {context_info}" if user_id or dataset_name else ""
    
    if is_hod_question:
        section_prompt_text = get_dynamic_section_prompt()
        prompt = (
            f"You are a pharmaceutical data analyst preparing a report for user: {context_header}\n\n"
            f"{greeting}"
            f"{KPI_DEFINITIONS}"
            f"{RESPONSE_GUIDELINES}"
            f"{NO_GUESSING_NAME}"
            f"{AI_IDENTITY_HANDLING}"
            f"{FINAL_RESPONSE_GUIDELINE.replace('{OS}', OS)}"
            f"{FOLLOWUP_PROMPT}"
            f"Data: {total_rows} rows, {total_columns} columns\n"
            f"{section_prompt_text}\n\n"
            f"Question: {question}{user_focus}\n"
            f"Context:\n{context_text}\n\n"
            f"Answer:"
        )
    else:
        prompt = (
            f"You are a pharmaceutical data analyst assisting user: {context_header}\n\n"
            f"{greeting}"
            f"{KPI_DEFINITIONS}"
            f"{RESPONSE_GUIDELINES}"
            f"{NO_GUESSING_NAME}"
            f"{AI_IDENTITY_HANDLING}"
            f"{FINAL_RESPONSE_GUIDELINE.replace('{OS}', OS)}"
            f"{FOLLOWUP_PROMPT}"
            f"Data: {total_rows} rows, {total_columns} columns\n"
            f"Question: {question}{user_focus}\n"
            f"Context:\n{context_text}\n\n"
            f"Answer:"
        )
    # Stream response
    try:
        stream = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=2500,
            temperature=1,
            presence_penalty=0,
            frequency_penalty=0,
            top_p=1,
            n=1,
            stream=True,
        )
        full_output_parts = []
        for chunk in stream:
            if chunk.choices and (delta := chunk.choices[0].delta) and delta.content:
                content = delta.content
                full_output_parts.append(content)
                yield content
                time.sleep(0.005)
        full_output = "".join(full_output_parts)
        
        # Update cache
        if len(answer_cache) >= MAX_CACHE_SIZE:
            answer_cache.pop(next(iter(answer_cache)))
        answer_cache[cache_key] = full_output
    except Exception as e:
        yield f"⚠️ LLM error: {str(e)}"
        
# ===========================
# Initialize Default Collection
# ===========================
# Replace your initialize_default_collection() function with this:

def initialize_collections():
    """Initialize all collections at startup"""
    global chroma_client, last_processed_hashes
    
    if last_processed_hashes is None:
        last_processed_hashes = {}
    
    try:
        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        
        # Initialize each collection
        for dataset_name, csv_path in CSV_FILES.items():
            collection_name = f"{COLLECTION_NAME}_{dataset_name}"
            
            # Check if collection exists and is up-to-date
            current_hash = get_file_hash(csv_path)
            if (dataset_name in last_processed_hashes and 
                last_processed_hashes[dataset_name] == current_hash and
                collection_name in [c.name for c in chroma_client.list_collections()]):
                print(f"[RAG] Collection {collection_name} is up-to-date")
                continue
                
            # Embed the dataset if needed
            print(f"[RAG] Processing collection {collection_name}")
            prepare_and_embed_dataframe(
                csv_path=csv_path,
                last_processed_hashes=last_processed_hashes,
                dataset_name=dataset_name
            )
            
    except Exception as e:
        print(f"[RAG] Error initializing collections: {str(e)}")

# Update the startup initialization call
initialize_collections()