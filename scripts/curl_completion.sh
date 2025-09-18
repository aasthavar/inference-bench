# !/bin/bash


curl http://localhost:8000/v1/completions \
    -H "Authorization: Bearer token-abc123" \
    -H "Content-Type: application/json" \
    -d '{
            "model": "default",
            "prompt": "Tell me a fun fact about space",
            "max_tokens": 50
        }'| jq

# curl http://localhost:8000/v1/chat/completions \
#   -H "Content-Type: application/json" \
#   -H "Authorization: Bearer token-abc123" \
#   -d '{
#         "model": "default",
#         "messages": [
#           {"role": "user", "content": "Tell me a fun fact about space"}
#         ],
#         "max_tokens": 50
#       }' | jq