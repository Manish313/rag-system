import time
import hashlib

def retry(func, retries=3):
    for i in range(retries):
        try:
            return func()
        except Exception:
            time.sleep(2 ** i)
    raise Exception("Failed after retries")

def hash_text(text):
    return hashlib.md5(text.encode()).hexdigest()