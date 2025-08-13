import os
import re
import json
import logging
import asyncio
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from sse_starlette.sse import EventSourceResponse, ServerSentEvent
from starlette.concurrency import iterate_in_threadpool
import chromadb
from collections import defaultdict
from query import prepare_and_embed_dataframe, answer_question_stream, initialize_services

# Setup logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize ChromaDB client globally
chroma_client = chromadb.PersistentClient(path="chroma_db")

# CSV File locations
CSV_FILES = {
    "gufic": os.getenv("CSV_GUFIC"),
    "callaverage": os.getenv("CSV_CALLAVERAGE"),
    "coverage": os.getenv("CSV_COVERAGE"),
}

# Embedding status and hashes per dataset
embedding_status_fixed = defaultdict(bool)
last_processed_hashes = {}  # shared across runs

# Constants
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "rag_collection"
collection_gufic = os.getenv("COLLECTION_GUFIC")
collection_callaverage = os.getenv("COLLECTION_CALLAVERAGE")
collection_coverage = os.getenv("COLLECTION_COVERAGE")
DATASET_MAPPINGS = {
    "gufic": os.getenv("COLLECTION_GUFIC"),
    "callaverage": os.getenv("COLLECTION_CALLAVERAGE"),
    "coverage": os.getenv("COLLECTION_COVERAGE"),
}

# Create FastAPI app
VALID_DATASETS = list(DATASET_MAPPINGS.keys())
app = FastAPI(title="Multi-Session RAG API Server")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_COLLECTION_NAME = "rag_collection"  # Single source of truth

def initialize_default_collection():
    try:
        if DEFAULT_COLLECTION_NAME not in [c.name for c in chroma_client.list_collections()]:
            chroma_client.create_collection(name=DEFAULT_COLLECTION_NAME)
            logging.info(f"✅ Created collection: {DEFAULT_COLLECTION_NAME}")
        else:
            logging.info(f"ℹ️ Collection already exists: {DEFAULT_COLLECTION_NAME}")
    except Exception as e:
        logging.error(f"❌ Error initializing collection: {e}")

# Root endpoint
@app.get("/")
async def root():
    return JSONResponse({
        "message": "Multi-Session RAG API Server",
        "endpoints": {
            "embed_datasets": ["/embed-gufic", "/embed-callaverage", "/embed-coverage"],
            "check_status": "/embedding-status-fixed?dataset_name={name}",
            "ask_question": "/ask?question=...&user_id=...&os=Windows"
        }
    })

# Favicon handler
@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return PlainTextResponse("", status_code=204)

@app.on_event("startup")
async def startup_event():
    """Initialize services and create required directories"""
    initialize_services()
    os.makedirs("uploads", exist_ok=True)
    os.makedirs(CHROMA_PATH, exist_ok=True)
    
    # Initialize all collections at startup
    for dataset in ["gufic", "callaverage", "coverage"]:
        csv_path = CSV_FILES[dataset]
        try:
            prepare_and_embed_dataframe(
                csv_path=csv_path,
                last_processed_hashes=last_processed_hashes,
                dataset_name=dataset
            )
            logger.info(f"✅ Embedded {dataset} dataset")
        except Exception as e:
            logger.error(f"Failed to embed {dataset}: {str(e)}")

def run_embedding_fixed(name: str, csv_path: str):
    try:
        logger.info(f"🔄 Embedding started for fixed dataset '{name}'...")
        prepare_and_embed_dataframe(
            csv_path=csv_path,
            last_processed_hashes=last_processed_hashes,
            dataset_name=name  # Pass explicitly
        )
        logger.info(f"✅ Embedding completed for fixed dataset '{name}'.")
    except Exception as e:
        import traceback
        logger.error(f"Embedding error for fixed dataset '{name}': {e}")
        traceback.print_exc()
    finally:
        embedding_status_fixed[name] = False

@app.post("/embed-gufic")
async def embed_gufic(background_tasks: BackgroundTasks):
    csv_path = CSV_FILES["gufic"]
    if embedding_status_fixed["gufic"]:
        return {"status": "Embedding already in progress for 'gufic'"}
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="Gufic CSV file not found")

    embedding_status_fixed["gufic"] = True
    background_tasks.add_task(run_embedding_fixed, "gufic", csv_path)
    return {"status": "Embedding started for 'gufic'"}

@app.post("/embed-callaverage")
async def embed_callaverage(background_tasks: BackgroundTasks):
    csv_path = CSV_FILES["callaverage"]
    if embedding_status_fixed["callaverage"]:
        return {"status": "Embedding already in progress for 'callaverage'"}
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="CallAverage CSV file not found")

    embedding_status_fixed["callaverage"] = True
    background_tasks.add_task(run_embedding_fixed, "callaverage", csv_path)
    return {"status": "Embedding started for 'callaverage'"}

@app.post("/embed-coverage")
async def embed_coverage(background_tasks: BackgroundTasks):
    csv_path = CSV_FILES["coverage"]
    if embedding_status_fixed["coverage"]:
        return {"status": "Embedding already in progress for 'coverage'"}
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="Coverage CSV file not found")

    embedding_status_fixed["coverage"] = True
    background_tasks.add_task(run_embedding_fixed, "coverage", csv_path)
    return {"status": "Embedding started for 'coverage'"}

@app.get("/embedding-status-fixed")
def embedding_status_fixed_check(dataset_name: str = Query(..., description="One of gufic, callaverage, coverage")):
    dataset_name = dataset_name.lower()
    if dataset_name not in CSV_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid dataset_name. Must be one of {list(CSV_FILES.keys())}"
        )
    return {
        "dataset_name": dataset_name,
        "embedding_in_progress": embedding_status_fixed.get(dataset_name, False),
        "last_processed_hash": last_processed_hashes.get(dataset_name),
    }

# @app.get("/ask")
# async def ask_question_stream(
#     question: str,
#     user_id: str = Query(..., description="Unique user/session ID"),
#     os: str = "Windows"
# ):
#     """
#     Stream answers to questions using Server-Sent Events (SSE),
#     with responses scoped to the user's specific data collection.
#     """
#     if not question:
#         raise HTTPException(status_code=400, detail="Question cannot be empty")
    
#     if not re.match(r"^[a-zA-Z0-9_-]{3,50}$", user_id):
#         raise HTTPException(status_code=400, detail="Invalid user ID format")

#     # Sanitize OS input
#     os = os.strip().capitalize()

#     async def event_generator():
#         try:
#             # Verify user collection exists
#             collection_name = f"{COLLECTION_NAME}_{user_id}"
#             try:
#                 collection = chroma_client.get_collection(collection_name)
#             except Exception as e:
#                 yield ServerSentEvent(
#                     data=json.dumps({"error": f"No embeddings found for user {user_id}"}),
#                     event="error"
#                 )
#                 return

#             # Stream responses
#             sync_gen = answer_question_stream(question, os, user_id)
#             async_gen = iterate_in_threadpool(sync_gen)

#             async for chunk in async_gen:
#                 yield ServerSentEvent(
#                     data=json.dumps({
#                         "content": chunk,
#                         "user_id": user_id
#                     }),
#                     event="message"
#                 )
#                 await asyncio.sleep(0)  # flush immediately

#             # Final end event
#             yield ServerSentEvent(
#                 data=json.dumps({
#                     "message": "Stream completed",
#                     "user_id": user_id
#                 }),
#                 event="close"
#             )
#             await asyncio.sleep(0.05)

#         except Exception as e:
#             logger.error(f"Streaming error for user {user_id}: {str(e)}", exc_info=True)
#             yield ServerSentEvent(
#                 data=json.dumps({
#                     "error": str(e),
#                     "user_id": user_id
#                 }),
#                 event="error"
#             )
#             await asyncio.sleep(0.05)

#     return EventSourceResponse(
#         event_generator(),
#         ping=10,
#         headers={
#             "Content-Type": "text/event-stream; charset=utf-8",
#             "Cache-Control": "no-cache, no-transform",
#             "Connection": "keep-alive",
#             "X-User-ID": user_id
#         }
#     )

# Add this new endpoint for general questions (no user_id required)

@app.get("/ask-dataset")
async def ask_dataset_question_stream(
    question: str,
    dataset_name: str = Query(..., description="One of gufic, callaverage, coverage"),
    os: str = "Windows",
):
    """
    Stream answers to questions using Server-Sent Events (SSE),
    using pre-embedded dataset collections without requiring user info.
    """
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    dataset_name = dataset_name.lower()

    # Validate against mapping from .env
    if dataset_name not in DATASET_MAPPINGS:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid dataset_name. Must be one of {list(DATASET_MAPPINGS.keys())}"
        )

    collection_name = f"rag_collection_{dataset_name}"   # from .env
    csv_path = CSV_FILES.get(dataset_name)

    # Sanitize OS input
    os = os.strip().capitalize()

    async def event_generator():
        try:
            # Ensure collection exists
            try:
                chroma_client.get_collection(collection_name)
            except Exception:
                logger.info(f"Collection '{collection_name}' not found. Embedding dataset...")
                prepare_and_embed_dataframe(
                    csv_path=csv_path,
                    last_processed_hashes=last_processed_hashes
                )

            # Stream responses using answer_question_stream
            def dataset_answer_stream():
                for chunk in answer_question_stream(
                    question=question,
                    OS=os,
                    user_id=None,
                    dataset_name= dataset_name  # use actual name here
                ):
                    yield chunk

            sync_gen = dataset_answer_stream()
            async_gen = iterate_in_threadpool(sync_gen)

            async for chunk in async_gen:
                yield ServerSentEvent(
                    data=json.dumps({
                        "content": chunk,
                        "dataset": dataset_name
                    }),
                    event="message"
                )
                await asyncio.sleep(0.01)  # flush immediately

            # Final end event
            yield ServerSentEvent(
                data=json.dumps({
                    "message": "Stream completed",
                    "dataset": dataset_name
                }),
                event="close"
            )

        except Exception as e:
            logger.error(f"Streaming error for dataset {dataset_name}: {str(e)}", exc_info=True)
            yield ServerSentEvent(
                data=json.dumps({
                    "error": str(e),
                    "dataset": dataset_name
                }),
                event="error"
            )

    return EventSourceResponse(
        event_generator(),
        ping=10,
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Dataset-Name": dataset_name
        }
    )

@app.get("/ask")
async def ask_dataset_question_stream(
    question: str,
    dataset_name: str = Query("gufic"),
    os: str = "Windows",
):
    """
    Stream answers to questions using Server-Sent Events (SSE),
    using pre-embedded dataset collections without requiring user info.
    """
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    dataset_name = dataset_name.lower()

    # Validate against mapping from .env
    if dataset_name not in DATASET_MAPPINGS:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid dataset_name. Must be one of {list(DATASET_MAPPINGS.keys())}"
        )

    collection_name = f"rag_collection_{dataset_name}"   # from .env
    csv_path = CSV_FILES.get(dataset_name)

    # Sanitize OS input
    os = os.strip().capitalize()

    async def event_generator():
        try:
            # Ensure collection exists
            try:
                chroma_client.get_collection(collection_name)
            except Exception:
                logger.info(f"Collection '{collection_name}' not found. Embedding dataset...")
                prepare_and_embed_dataframe(
                    csv_path=csv_path,
                    last_processed_hashes=last_processed_hashes
                )

            # Stream responses using answer_question_stream
            def dataset_answer_stream():
                for chunk in answer_question_stream(
                    question=question,
                    OS=os,
                    user_id=None,
                    dataset_name= dataset_name  # use actual name here
                ):
                    yield chunk

            sync_gen = dataset_answer_stream()
            async_gen = iterate_in_threadpool(sync_gen)

            async for chunk in async_gen:
                yield ServerSentEvent(
                    data=json.dumps({
                        "content": chunk,
                        "dataset": dataset_name
                    }),
                    event="message"
                )
                await asyncio.sleep(0.005)  # flush immediately

            # Final end event
            yield ServerSentEvent(
                data=json.dumps({
                    "message": "Stream completed",
                    "dataset": dataset_name
                }),
                event="close"
            )

        except Exception as e:
            logger.error(f"Streaming error for dataset {dataset_name}: {str(e)}", exc_info=True)
            yield ServerSentEvent(
                data=json.dumps({
                    "error": str(e),
                    "dataset": dataset_name
                }),
                event="error"
            )

    return EventSourceResponse(
        event_generator(),
        ping=10,
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Dataset-Name": dataset_name
        }
    )
