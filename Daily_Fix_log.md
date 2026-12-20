# System Stability and Engineering Log

Daily log to record issues observed, root causes identified, fixes applied, and lessons learned while hardening this RAG system.

Currently : As i'm using free NVIDIA models, usually model gets removed on a regular basis from their server's. so working on different dimension embedding models/generation models makes a bit vary in the results. (currently used 2048 dim model)

Database : Currently the vectors are stored in the MongoDB Vector Search. (can be changed, facing retrieval latency!) 

Evals: Currently built offline evals, context is measured/evaluated on faithfulness, answer relevancy, context utilization. (will move to online evals soon.)

-------------------------------------

17-Nov-2026 - "update embedding model from nvidia/llama-nemotron-embed-vl-1b-v2 to nemotron-3.5-embed-1b"

1. Issue
used to get streamlit long error message's when api/server error occurs from NVIDIA

2. Fixed  
handled the error by showing showing short message with clean and minimal UI.
It is fixed on both 400/500 error's

3. Result
clean, readable and understandable error for user.

file added -> error_handler.py

-------------------------------------

18-Nov-2026 - "hybrid search backsoff to BM25 with RRF, no failure 503/429 errors"(service unavailable and too many requests errors)

1. Issue
Usually if service is unavailable from any API provider or too many requests happened then the model would use to stop the generation.

2. Fixed
No stopping of generation if API fails from any api server.

3. Result
Will attempt to retreive and generate 3 times if fails 3 times then model will use local BM25 keyword search instead of crashing.

4. Drawbacks 
Less context or varied generation results. (observed)

modified : retrieval.py, generation.py, error_handler.py

-----------------------------------------

22-Nov-2026 - 'Nvidia API failure fallbacks to Groq API in only 1 failure'

1. Issue 
Nvidia's API fails are common so made a fallback to groq that system don't fail.

2. Fixed 
failure Fallback issue

3. Result
No dependency on NVIDIA 

4. Drawback 
Failure of Groq might happen so if Groq fails system will automatically fallback to BM25 search.

modified : generation.py, config.py

27-NOV-2026 - 'Migrated UI from Streamlit to HTML,CSS,Javascript and FastApi'

29-NOV-2026 - Guardrails & Jailbreaks implementation 

1. tested negative queries 2/5 got broke the system prompt and gave the response.

2. implemented a guardrails architecture to filter the query before retrieval stage, after cohere reranking if score is below cohere ranks then it will stop generation, then after generation filter.

query > filter > tier-1 if negative/jailbreak attempt > abort the query > 
if not pass > generate response > if below threshold abort the response if not pass > filter final response that is to check for any leakage if not generate a response.

3-tier guardrail system.

----------------------------------------------------------

13-DEC-2026

added set-5 queries, to evaluate human conversational queries. 

---------------------------------------------------------

20-DEC-2026

1. Add 10 research papers, add tested SET-6 queries.
2. change embedding model `nvidia/nemotron-3.5-embed-1b` to `perplexity/pplx-embed-v1-4b`

