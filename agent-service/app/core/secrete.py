# app/core/security.py
from pwdlib import PasswordHash

password_hash = PasswordHash.recommended()   # 当前推荐 Argon2

def hash_password(plain: str) -> str:
    return password_hash.hash(plain)

def verify_password(plain: str, hashed: str) -> bool:
    return password_hash.verify(plain, hashed)