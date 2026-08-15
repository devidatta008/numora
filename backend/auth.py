import os
import jwt
import httpx
from fastapi import Request, HTTPException, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import logging
from jwt.algorithms import RSAAlgorithm

logger = logging.getLogger("numora.auth")

security = HTTPBearer()

# We can cache the JWKS in memory
_jwks_cache = None

def get_jwks_url():
    # Attempt to derive the JWKS URL from the publishable key or environment
    frontend_api = os.environ.get("CLERK_FRONTEND_API", "merry-parrot-25.clerk.accounts.dev")
    return f"https://{frontend_api}/.well-known/jwks.json"

def fetch_jwks():
    global _jwks_cache
    if _jwks_cache is not None:
        return _jwks_cache
    
    url = get_jwks_url()
    try:
        response = httpx.get(url, timeout=10.0)
        response.raise_for_status()
        _jwks_cache = response.json()
        return _jwks_cache
    except Exception as e:
        logger.error(f"Failed to fetch JWKS from Clerk: {e}")
        raise HTTPException(status_code=500, detail="Authentication configuration error.")

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    token = credentials.credentials
    jwks = fetch_jwks()
    
    try:
        unverified_header = jwt.get_unverified_header(token)
    except jwt.DecodeError:
        raise HTTPException(status_code=401, detail="Invalid token header.")
    
    rsa_key = {}
    for key in jwks.get("keys", []):
        if key["kid"] == unverified_header.get("kid"):
            rsa_key = {
                "kty": key["kty"],
                "kid": key["kid"],
                "use": key["use"],
                "n": key["n"],
                "e": key["e"]
            }
            break
            
    if not rsa_key:
        raise HTTPException(status_code=401, detail="Unable to find appropriate key.")
    
    try:
        public_key = RSAAlgorithm.from_jwk(rsa_key)
        
        # Verify the token
        payload = jwt.decode(
            token,
            public_key,
            algorithms=["RS256"],
            options={"verify_aud": False}
        )
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired.")
    except jwt.InvalidTokenError as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {e}")
    except Exception as e:
        logger.error(f"Error decoding token: {e}")
        raise HTTPException(status_code=401, detail="Error decoding token.")
