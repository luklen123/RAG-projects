import os
import asyncio
from typing import Optional 
from fastapi import FastAPI, Request, HTTPException, Header, Depends
from fastapi.responses import JSONResponse
import httpx
import time
from cachetools import TTLCache
from pydantic import BaseModel
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from rag.config import settings

if settings.openai_key is None or settings.api_key is None:
    raise SystemExit("OPENAI_KEY and API_KEY must be set to run the proxy (see .env.example).")

load_dotenv()

#DEV MODE
DEV_MODE = os.getenv("DEV_MODE")

OLLAMA_URL = os.getenv("OLLAMA_URL")
OPENAI_URL = os.getenv("OPENAI_URL")
OPENAI_KEY = os.getenv("OPENAI_KEY")
API_APIKEY = os.getenv("API_APIKEY")

# LIMITS
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT"))
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT"))
OPENAI_TIMEOUT = int(os.getenv("OPENAI_TIMEOUT"))

RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN"))

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await client.aclose()

client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT)
app = FastAPI(title="Proxy Ollama/OpenAI", lifespan=lifespan)


response_cache = TTLCache(maxsize=1024, ttl=60)
rate_buckets = {} # {api_key: [tokens_left, last_refill_ts]}

class GenerateRequest(BaseModel):
    prompt: str
    local: Optional[bool] = True
    model: Optional[str] = None
    openai_model: Optional[str] = None
    temperature: Optional[float] = 0.5
    top_p: Optional[float] = 0.9

def check_api_key(x_api_key: Optional[str]= Header(None)) -> bool:
    if API_APIKEY and not DEV_MODE:
        if not x_api_key or x_api_key != API_APIKEY:
            raise HTTPException(status_code=401, detail="Unauthorized access")
    return True

def allow_rate(api_key: str) -> bool:
    now = time.time()
    bucket = rate_buckets.get(api_key)
    if bucket is None:
        rate_buckets[api_key] = [RATE_LIMIT_PER_MIN, now]
        return True
    tokens, last = bucket
    elapsed_time = now - last
    refill = int(elapsed_time * (RATE_LIMIT_PER_MIN / 60.0))
    if refill > 0:
        tokens = min(RATE_LIMIT_PER_MIN, tokens + refill)
        rate_buckets[api_key][0] = tokens
        rate_buckets[api_key][1] = now
    if tokens <= 0:
        return False
    rate_buckets[api_key][0] = tokens - 1
    return True

async def call_ollama(payload: dict, timeout: float = OLLAMA_TIMEOUT) -> Optional[dict]:
    try: 
        resp = await client.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        # for LOCAL use 
        print("ERROR: (function) ollama_call:", repr(e))
        return None


async def call_openai(payload: dict, timeout: float = OPENAI_TIMEOUT) -> Optional[dict]:
    if not OPENAI_KEY:
        return None
    headers = {"Authorization": f"Bearer {OPENAI_KEY}", "Content-Type": "application/json"}
    try:
        resp = await client.post(OPENAI_URL, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        # for LOCAL use
        print("ERROR: (function) openai_call:", repr(e))
        return None
    
# ------------------------------- ENDPOINTS -------------------------------

@app.post("/api/generate")
async def generate(req: GenerateRequest, api_key: str = Depends(check_api_key)):
    key = api_key or "anon"
    if not allow_rate(api_key):
        raise HTTPException(status_code=429, detail="Too many requests")
    
    cache_key = f"gen:{req.prompt}:{req.local}:{req.model}:{req.openai_model}:{req.temperature}:{req.top_p}"
    if cache_key in response_cache:
        return JSONResponse(response_cache[cache_key])
    
    base_msg = [{"role": "user", "content": req.prompt}]

    ollama_payload = {
        #"model": req.model or "gpt-oss:20b",
        "model": req.model or "gemma3:1b",
        "prompt": req.prompt,
        "temperature": req.temperature,
        "stream": False
    }

    openai_payload = {
        "model": req.openai_model or "gpt-4o-mini",
        "messages": base_msg,
        "temperature": req.temperature,
        "top_p": req.top_p
    }

    result = None
    if req.local:
        result = await call_ollama(ollama_payload)
        if result:
            response_cache[cache_key] = result
            return JSONResponse(result)
        
    # primary choice was OpenAI or if Ollama is not available
    result = await call_openai(openai_payload)
    if result:
        response_cache[cache_key] = result
        return JSONResponse(result)
    
    # if OpenAI is not available we try Ollama
    if not req.local:
        result = await call_ollama(ollama_payload)
        if result:
            response_cache[cache_key] = result
            return JSONResponse(result)
    
    # nothing worked 
    raise HTTPException(status_code=502, detail="Cann't connect to any LLM")

@app.get("/healthz")
async def health():
    ok = {"status": "ok"}
    try:
        r = await client.get(f"{OLLAMA_URL}/api/ps", timeout=1.0)
        ok["ollama"] = r.status_code == 200
    except Exception:
        ok["ollama"] = False
    
    ok["openai_configured"] = bool(OPENAI_KEY)
    return ok
    
        
    



